/*
 * gpu.c - Qwen CUDA kernels + forward (see gpu.h)
 *
 * Driver / NVRTC / context live in gpu_runtime.c. Qwen kernels live in
 * kernels/qwen_kernels.cu and are compiled at runtime via NVRTC.
 */

#include "qwen/gpu.h"
#include "gpu_runtime.h"
#include "profile.h"
#include "quant.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- Qwen module state ---------------- */

static cp_gpu_module_t s_mod;
static cp_gpu_fn_t s_matvec;       /* naive; kept for gpu_matvec / gputest */
static cp_gpu_fn_t s_matvec2;      /* naive dual; retained in module */
static cp_gpu_fn_t s_gemv_warp_qkv; /* warp fused q/k/v + bias */
static cp_gpu_fn_t s_gemv;         /* tiled GEMV (kept; BF16 forward uses warp) */
static cp_gpu_fn_t s_gemv2;        /* tiled dual */
static cp_gpu_fn_t s_gemv_warp;    /* warp single GEMV */
static cp_gpu_fn_t s_gemv_warp2;   /* warp dual GEMV (gate+up); quant path */
static cp_gpu_fn_t s_gemv_warp2_swiglu; /* BF16: gate+up GEMV + SwiGLU */
static cp_gpu_fn_t s_gemv_i8, s_gemv_i8_2, s_gemv_i4, s_gemv_i4_2;
static cp_gpu_fn_t s_k_embed, s_k_bias, s_k_rms, s_k_rope, s_k_ascore,
                   s_k_asoft, s_k_av, s_k_swiglu, s_k_add;
static int s_qwen_ready;

/* defined later; shutdown releases resident forward state first */
void gpu_forward_free(void);

/* Kernels: kernels/qwen_kernels.cu (loaded in load_qwen_kernels). */

static int load_qwen_kernels(void) {
    if (cp_gpu_rt_compile_kernel("qwen_kernels.cu", &s_mod) != 0)
        return -1;

    static const struct {
        const char *name;
        cp_gpu_fn_t *fn;
    } k_syms[] = {
        {"matvec_bf16", &s_matvec},
        {"matvec_bf16_2", &s_matvec2},
        {"gemv_bf16_tiled", &s_gemv},
        {"gemv_bf16_tiled2", &s_gemv2},
        {"gemv_bf16_warp", &s_gemv_warp},
        {"gemv_bf16_warp2", &s_gemv_warp2},
        {"gemv_bf16_warp2_swiglu", &s_gemv_warp2_swiglu},
        {"gemv_bf16_warp_qkv", &s_gemv_warp_qkv},
        {"gemv_i8_tiled", &s_gemv_i8},
        {"gemv_i8_tiled2", &s_gemv_i8_2},
        {"gemv_i4_tiled", &s_gemv_i4},
        {"gemv_i4_tiled2", &s_gemv_i4_2},
        {"embed_row", &s_k_embed},
        {"add_bf16_bias", &s_k_bias},
        {"rmsnorm", &s_k_rms},
        {"rope", &s_k_rope},
        {"attn_scores", &s_k_ascore},
        {"attn_softmax", &s_k_asoft},
        {"attn_av", &s_k_av},
        {"swiglu", &s_k_swiglu},
        {"add_inplace", &s_k_add},
    };
    for (size_t i = 0; i < sizeof k_syms / sizeof k_syms[0]; i++) {
        if (cp_gpu_rt_get_function(s_mod, k_syms[i].name, k_syms[i].fn) != 0)
            return -1;
    }
    return 0;
}

/* ---------------- public API ---------------- */

int gpu_init(void) {
    if (s_qwen_ready) return 0;
    if (cp_gpu_rt_init() != 0) return -1;
    fprintf(stdout, "gpu: compiling Qwen kernels...\n");
    fflush(stdout);
    if (load_qwen_kernels() != 0) {
        fprintf(stdout, "gpu: Qwen kernel load failed\n");
        fflush(stdout);
        gpu_shutdown();
        return -1;
    }
    fprintf(stdout, "gpu: Qwen kernels ready\n");
    fflush(stdout);
    s_qwen_ready = 1;
    return 0;
}

void gpu_shutdown(void) {
    gpu_forward_free();
    if (s_mod) {
        cp_gpu_rt_module_unload(s_mod);
        s_mod = NULL;
    }
    s_matvec = s_matvec2 = s_gemv = s_gemv2 = NULL;
    s_gemv_warp = s_gemv_warp2 = s_gemv_warp2_swiglu = s_gemv_warp_qkv = NULL;
    s_gemv_i8 = s_gemv_i8_2 = s_gemv_i4 = s_gemv_i4_2 = NULL;
    s_k_embed = s_k_bias = s_k_rms = s_k_rope = NULL;
    s_k_ascore = s_k_asoft = s_k_av = s_k_swiglu = s_k_add = NULL;
    s_qwen_ready = 0;
    cp_gpu_rt_shutdown();
}

int gpu_ready(void) {
    return s_qwen_ready && cp_gpu_rt_ready();
}

int gpu_matvec(float *y, const uint16_t *W, const float *x,
               size_t rows, size_t cols) {
    if (!gpu_ready()) {
        fprintf(stderr, "gpu: not initialized (call gpu_init first)\n");
        return -1;
    }
    if (rows == 0 || cols == 0 || rows > INT_MAX || cols > INT_MAX) {
        fprintf(stderr, "gpu: bad matvec dims %zu x %zu\n", rows, cols);
        return -1;
    }

    cp_dptr_t dW = 0, dx = 0, dy = 0;
    int rc = -1;
    if (cp_gpu_rt_alloc(&dW, rows * cols * sizeof(uint16_t)) != 0 ||
        cp_gpu_rt_alloc(&dx, cols * sizeof(float)) != 0 ||
        cp_gpu_rt_alloc(&dy, rows * sizeof(float)) != 0)
        goto out;
    if (cp_gpu_rt_upload(dW, W, rows * cols * sizeof(uint16_t)) != 0 ||
        cp_gpu_rt_upload(dx, x, cols * sizeof(float)) != 0)
        goto out;

    int r = (int)rows, c = (int)cols;
    void *args[] = {&dy, &dW, &dx, &r, &c};
    unsigned int block = 256;
    unsigned int grid = (unsigned int)((rows + block - 1) / block);
    if (cp_gpu_rt_launch(s_matvec, grid, block, args) != 0) goto out;
    if (cp_gpu_rt_sync() != 0) goto out;
    if (cp_gpu_rt_download(y, dy, rows * sizeof(float)) != 0) goto out;
    rc = 0;

out:
    cp_gpu_rt_free(dW);
    cp_gpu_rt_free(dx);
    cp_gpu_rt_free(dy);
    return rc;
}

/* ==================================================================== */
/* full decoder forward on the GPU                                      */
/*                                                                      */
/* Weights are uploaded once and stay resident; every layer's k/v and   */
/* all intermediate tensors live on the device. Per token only the id   */
/* goes in and the logits row comes back. The layer structure mirrors   */
/* forward.c exactly (same op order, same summation order per kernel), */
/* so CPU vs GPU greedy runs stay in parity.                           */
/* ==================================================================== */

typedef struct {
    cp_dptr_t q_w, q_b, k_w, k_b, v_w, v_b, o_w, in_ln, post_ln, gate, up,
              down;
    /* per-row scales when quant != none; else 0 */
    cp_dptr_t q_s, k_s, v_s, o_s, gate_s, up_s, down_s;
} glay_t;

typedef struct {
    /* device-resident weights */
    cp_dptr_t embed;    /* [V,H] BF16 for token lookup */
    cp_dptr_t lm_w;     /* quantized lm_head (or 0 => use embed BF16) */
    cp_dptr_t lm_s;     /* lm_head scales */
    cp_dptr_t final_ln; /* [H] */
    glay_t *lay;        /* [n_layers] */
    /* fp32 scratch */
    cp_dptr_t h, xn, q, attn, proj; /* [H] */
    cp_dptr_t kv_k, kv_v;           /* [kv_dim] */
    cp_dptr_t gbuf, ubuf, abuf;     /* [I] */
    cp_dptr_t logits;               /* [V] */
    cp_dptr_t score;                /* [n_heads * kv_cap] */
    /* kv caches: [n_layers] each, [kv_cap * kv_dim] floats */
    cp_dptr_t *kc, *vc;
    size_t kv_cap;
    /* config copies */
    uint32_t n_layers, n_heads, kv_heads, head_dim, H, I, V;
    size_t kv_dim;
    float eps, theta;
    cp_quant_t quant;
    float *hlogits; /* host-side [V] */
} gfwd_t;

static gfwd_t *g_fwd;

#define GRD(n) ((unsigned int)(((size_t)(n) + 255) / 256))
#define RMS_BLOCK 256u
#define GEMV_WARP_BLOCK 256u
#define GEMV_WARPS_PER_BLOCK (GEMV_WARP_BLOCK / 32u)
#define GRD_WARPS(rows) \
    ((unsigned int)(((size_t)(rows) + GEMV_WARPS_PER_BLOCK - 1) / \
                    GEMV_WARPS_PER_BLOCK))

static int kl(cp_gpu_fn_t f, unsigned grid, unsigned block, void **args) {
    return cp_gpu_rt_launch(f, grid, block, args);
}

static int kl_rms(void **args) {
    /* rmsnorm kernel assumes blockDim.x == 256 (static sm[256]). */
    return cp_gpu_rt_launch(s_k_rms, 1, RMS_BLOCK, args);
}

/* verbose: sync so stage ms reflect device work */
static double pv_begin(void) {
    if (!cp_profile_on()) return 0.0;
    (void)cp_gpu_rt_sync();
    return cp_profile_now_ms();
}

static void pv_top(const char *name, double t0) {
    if (!cp_profile_on()) return;
    (void)cp_gpu_rt_sync();
    cp_profile_add(name, cp_profile_now_ms() - t0);
}

static void pv_layer(int L, const char *name, double t0) {
    if (!cp_profile_on()) return;
    (void)cp_gpu_rt_sync();
    cp_profile_layer_add(L, name, cp_profile_now_ms() - t0);
}

static int dev_upload(cp_dptr_t *d, const void *src, size_t bytes) {
    return cp_gpu_rt_upload_new(d, src, bytes);
}

static int dalloc(cp_dptr_t *d, size_t floats) {
    return cp_gpu_rt_alloc(d, floats * sizeof(float));
}

static void dfree(cp_dptr_t *d) {
    cp_gpu_rt_free(*d);
    *d = 0;
}

/* Quantize BF16 host matrix and upload packed weights + per-row scales. */
static int upload_quant_mat(cp_quant_t q, const uint16_t *W, size_t rows,
                            size_t cols, cp_dptr_t *dW, cp_dptr_t *dS) {
    size_t nbytes = cp_quant_packed_bytes(q, rows, cols);
    void *hq = malloc(nbytes);
    float *hs = malloc(rows * sizeof *hs);
    if (!hq || !hs) {
        free(hq);
        free(hs);
        return -1;
    }
    if (cp_quant_from_bf16(q, W, rows, cols, hq, hs) != 0) {
        free(hq);
        free(hs);
        return -1;
    }
    int rc = 0;
    if (dev_upload(dW, hq, nbytes) != 0 ||
        dev_upload(dS, hs, rows * sizeof(float)) != 0)
        rc = -1;
    free(hq);
    free(hs);
    return rc;
}

static cp_gpu_fn_t gemv_fn(cp_quant_t q) {
    if (q == CP_QUANT_INT8) return s_gemv_i8;
    if (q == CP_QUANT_INT4) return s_gemv_i4;
    return s_gemv_warp;
}

static cp_gpu_fn_t gemv2_fn(cp_quant_t q) {
    if (q == CP_QUANT_INT8) return s_gemv_i8_2;
    if (q == CP_QUANT_INT4) return s_gemv_i4_2;
    return s_gemv_warp2;
}

static unsigned gemv_grid(cp_quant_t q, size_t rows) {
    if (q == CP_QUANT_NONE) return GRD_WARPS(rows);
    return GRD(rows);
}

static unsigned gemv_block(cp_quant_t q) {
    if (q == CP_QUANT_NONE) return GEMV_WARP_BLOCK;
    return 256u;
}

static void gfwd_release(gfwd_t *g) {
    if (!g) return;
    dfree(&g->embed);
    dfree(&g->lm_w);
    dfree(&g->lm_s);
    dfree(&g->final_ln);
    if (g->lay) {
        for (uint32_t L = 0; L < g->n_layers; L++) {
            dfree(&g->lay[L].q_w); dfree(&g->lay[L].q_b);
            dfree(&g->lay[L].k_w); dfree(&g->lay[L].k_b);
            dfree(&g->lay[L].v_w); dfree(&g->lay[L].v_b);
            dfree(&g->lay[L].o_w); dfree(&g->lay[L].in_ln);
            dfree(&g->lay[L].post_ln); dfree(&g->lay[L].gate);
            dfree(&g->lay[L].up); dfree(&g->lay[L].down);
            dfree(&g->lay[L].q_s); dfree(&g->lay[L].k_s);
            dfree(&g->lay[L].v_s); dfree(&g->lay[L].o_s);
            dfree(&g->lay[L].gate_s); dfree(&g->lay[L].up_s);
            dfree(&g->lay[L].down_s);
        }
        free(g->lay);
    }
    dfree(&g->h); dfree(&g->xn); dfree(&g->q); dfree(&g->attn);
    dfree(&g->proj); dfree(&g->kv_k); dfree(&g->kv_v);
    dfree(&g->gbuf); dfree(&g->ubuf); dfree(&g->abuf);
    dfree(&g->logits); dfree(&g->score);
    if (g->kc) {
        for (uint32_t L = 0; L < g->n_layers; L++) dfree(&g->kc[L]);
        free(g->kc);
    }
    if (g->vc) {
        for (uint32_t L = 0; L < g->n_layers; L++) dfree(&g->vc[L]);
        free(g->vc);
    }
    free(g->hlogits);
    free(g);
}

/* double every layer's cache (contents preserved); score is transient */
static int gfwd_kv_grow(gfwd_t *g) {
    size_t ncap = g->kv_cap * 2;
    size_t bytes = ncap * g->kv_dim * sizeof(float);
    for (uint32_t L = 0; L < g->n_layers; L++) {
        cp_dptr_t nk = 0, nv = 0;
        if (cp_gpu_rt_alloc(&nk, bytes) != 0 ||
            cp_gpu_rt_alloc(&nv, bytes) != 0) {
            cp_gpu_rt_free(nk);
            cp_gpu_rt_free(nv);
            fprintf(stderr, "gpu: kv grow to %zu failed\n", ncap);
            return -1;
        }
        if (g->kc[L]) {
            cp_gpu_rt_copy_d2d(nk, g->kc[L],
                               g->kv_cap * g->kv_dim * sizeof(float));
            cp_gpu_rt_copy_d2d(nv, g->vc[L],
                               g->kv_cap * g->kv_dim * sizeof(float));
            cp_gpu_rt_free(g->kc[L]);
            cp_gpu_rt_free(g->vc[L]);
        }
        g->kc[L] = nk;
        g->vc[L] = nv;
    }
    cp_dptr_t ns = 0;
    if (cp_gpu_rt_alloc(&ns, (size_t)g->n_heads * ncap * sizeof(float)) != 0) {
        fprintf(stderr, "gpu: score grow failed\n");
        return -1;
    }
    dfree(&g->score);
    g->score = ns;
    g->kv_cap = ncap;
    return 0;
}

int gpu_forward_init(const cp_config_t *cfg, const cp_weights_t *w,
                     cp_quant_t quant) {
    if (!gpu_ready() && gpu_init() != 0) return -1;
    if (g_fwd) return 0;
    if (!cfg || !w || !w->layers || cfg->num_hidden_layers == 0) return -1;
    if (cfg->arch != CP_ARCH_DECODER_ONLY) {
        fprintf(stderr,
                "gpu: forward not implemented for strategy '%s' "
                "(model_type='%s')\n",
                cp_arch_name(cfg->arch), cfg->model_type);
        return -1;
    }

    gfwd_t *g = calloc(1, sizeof *g);
    if (!g) return -1;
    g->n_layers = cfg->num_hidden_layers;
    g->n_heads  = cfg->num_attention_heads;
    g->kv_heads = cfg->num_key_value_heads;
    g->head_dim = cfg->head_dim;
    g->H = cfg->hidden_size;
    g->I = cfg->intermediate_size;
    g->V = cfg->vocab_size;
    g->kv_dim = (size_t)g->kv_heads * g->head_dim;
    g->eps = (float)cfg->rms_norm_eps;
    g->theta = (float)cfg->rope_theta;
    g->kv_cap = 64;
    g->quant = quant;

    g->lay = calloc(g->n_layers, sizeof *g->lay);
    g->kc = calloc(g->n_layers, sizeof *g->kc);
    g->vc = calloc(g->n_layers, sizeof *g->vc);
    g->hlogits = malloc((size_t)g->V * sizeof *g->hlogits);
    if (!g->lay || !g->kc || !g->vc || !g->hlogits) goto fail;

    if (dev_upload(&g->embed, w->embed_tokens->data, w->embed_tokens->nbytes) != 0)
        goto fail;
    if (dev_upload(&g->final_ln, w->final_norm->data, w->final_norm->nbytes) != 0)
        goto fail;

    const size_t H = g->H, I = g->I, V = g->V, kvd = g->kv_dim;
    const st_tensor_t *lm_src =
            (w->lm_head && w->lm_head->data) ? w->lm_head : w->embed_tokens;

    if (quant == CP_QUANT_NONE) {
        for (uint32_t L = 0; L < g->n_layers; L++) {
            const cp_layer_w_t *lw = &w->layers[L];
            glay_t *gl = &g->lay[L];
            if (dev_upload(&gl->q_w, lw->q_w->data, lw->q_w->nbytes) != 0 ||
                dev_upload(&gl->q_b, lw->q_b->data, lw->q_b->nbytes) != 0 ||
                dev_upload(&gl->k_w, lw->k_w->data, lw->k_w->nbytes) != 0 ||
                dev_upload(&gl->k_b, lw->k_b->data, lw->k_b->nbytes) != 0 ||
                dev_upload(&gl->v_w, lw->v_w->data, lw->v_w->nbytes) != 0 ||
                dev_upload(&gl->v_b, lw->v_b->data, lw->v_b->nbytes) != 0 ||
                dev_upload(&gl->o_w, lw->o_w->data, lw->o_w->nbytes) != 0 ||
                dev_upload(&gl->in_ln, lw->input_ln->data,
                           lw->input_ln->nbytes) != 0 ||
                dev_upload(&gl->post_ln, lw->post_ln->data,
                           lw->post_ln->nbytes) != 0 ||
                dev_upload(&gl->gate, lw->gate_w->data, lw->gate_w->nbytes) !=
                        0 ||
                dev_upload(&gl->up, lw->up_w->data, lw->up_w->nbytes) != 0 ||
                dev_upload(&gl->down, lw->down_w->data, lw->down_w->nbytes) !=
                        0)
                goto fail;
        }
    } else {
        printf("gpu: quantizing matmul weights to %s (per-row)...\n",
               cp_quant_name(quant));
        fflush(stdout);
        for (uint32_t L = 0; L < g->n_layers; L++) {
            const cp_layer_w_t *lw = &w->layers[L];
            glay_t *gl = &g->lay[L];
            if (upload_quant_mat(quant, (const uint16_t *)lw->q_w->data, H, H,
                                 &gl->q_w, &gl->q_s) != 0 ||
                upload_quant_mat(quant, (const uint16_t *)lw->k_w->data, kvd, H,
                                 &gl->k_w, &gl->k_s) != 0 ||
                upload_quant_mat(quant, (const uint16_t *)lw->v_w->data, kvd, H,
                                 &gl->v_w, &gl->v_s) != 0 ||
                upload_quant_mat(quant, (const uint16_t *)lw->o_w->data, H, H,
                                 &gl->o_w, &gl->o_s) != 0 ||
                upload_quant_mat(quant, (const uint16_t *)lw->gate_w->data, I,
                                 H, &gl->gate, &gl->gate_s) != 0 ||
                upload_quant_mat(quant, (const uint16_t *)lw->up_w->data, I, H,
                                 &gl->up, &gl->up_s) != 0 ||
                upload_quant_mat(quant, (const uint16_t *)lw->down_w->data, H,
                                 I, &gl->down, &gl->down_s) != 0 ||
                dev_upload(&gl->q_b, lw->q_b->data, lw->q_b->nbytes) != 0 ||
                dev_upload(&gl->k_b, lw->k_b->data, lw->k_b->nbytes) != 0 ||
                dev_upload(&gl->v_b, lw->v_b->data, lw->v_b->nbytes) != 0 ||
                dev_upload(&gl->in_ln, lw->input_ln->data,
                           lw->input_ln->nbytes) != 0 ||
                dev_upload(&gl->post_ln, lw->post_ln->data,
                           lw->post_ln->nbytes) != 0)
                goto fail;
        }
        if (upload_quant_mat(quant, (const uint16_t *)lm_src->data, V, H,
                             &g->lm_w, &g->lm_s) != 0)
            goto fail;
        printf("gpu: quant=%s ready\n", cp_quant_name(quant));
        fflush(stdout);
    }
    if (dalloc(&g->h, g->H) != 0 || dalloc(&g->xn, g->H) != 0 ||
        dalloc(&g->q, g->H) != 0 || dalloc(&g->attn, g->H) != 0 ||
        dalloc(&g->proj, g->H) != 0 || dalloc(&g->kv_k, g->kv_dim) != 0 ||
        dalloc(&g->kv_v, g->kv_dim) != 0 ||
        dalloc(&g->gbuf, g->I) != 0 || dalloc(&g->ubuf, g->I) != 0 ||
        dalloc(&g->abuf, g->I) != 0 || dalloc(&g->logits, g->V) != 0 ||
        dalloc(&g->score, (size_t)g->n_heads * g->kv_cap) != 0)
        goto fail;
    for (uint32_t L = 0; L < g->n_layers; L++) {
        if (dalloc(&g->kc[L], g->kv_cap * g->kv_dim) != 0) goto fail;
        if (dalloc(&g->vc[L], g->kv_cap * g->kv_dim) != 0) goto fail;
    }
    g_fwd = g;
    return 0;

fail:
    fprintf(stderr, "gpu: forward init failed\n");
    gfwd_release(g);
    return -1;
}

void gpu_forward_free(void) {
    gfwd_release(g_fwd);
    g_fwd = NULL;
}

void gpu_forward_reset(void) {
    /* The cache write slot is derived from `pos` on every step, and
     * attention only reads slots <= pos, so stale contents never leak
     * into a new sequence. Nothing to clear; capacity and weights stay. */
}

const float *gpu_forward_step(uint32_t tok, size_t pos) {
    gfwd_t *g = g_fwd;
    if (!g || !gpu_ready()) return NULL;
    if (pos + 1 > g->kv_cap && gfwd_kv_grow(g) != 0) return NULL;

    int Hi = (int)g->H, Ii = (int)g->I, Vi = (int)g->V;
    int nh_i = (int)g->n_heads, nkv_i = (int)g->kv_heads, hd_i = (int)g->head_dim;
    int pos_i = (int)pos, tok_i = (int)tok;
    float scale = 1.0f / sqrtf((float)g->head_dim);
    int rows, cols;
    double t;

    cp_profile_step_begin(pos, tok, "gpu", (int)g->n_layers);

    t = pv_begin();
    {   /* h = embed[tok] */
        void *a[] = { &g->h, &g->embed, &tok_i, &Hi };
        if (kl(s_k_embed, GRD(g->H), 256, a) != 0) goto fail;
    }
    pv_top("embed", t);

    for (uint32_t L = 0; L < g->n_layers; L++) {
        glay_t *lw = &g->lay[L];
        int Li = (int)L;

        t = pv_begin();
        {   /* xn = rmsnorm(h, in_ln) */
            void *a[] = { &g->xn, &g->h, &lw->in_ln, &Hi, &g->eps };
            if (kl_rms(a) != 0) goto fail;
        }
        pv_layer(Li, "attn_rms", t);

        t = pv_begin();
        {
            int kvd = (int)g->kv_dim;
            cols = Hi;
            if (g->quant == CP_QUANT_NONE) {
                void *a[] = {
                    &g->q, &lw->q_w, &lw->q_b,
                    &g->kv_k, &lw->k_w, &lw->k_b,
                    &g->kv_v, &lw->v_w, &lw->v_b,
                    &g->xn, &Hi, &kvd, &cols,
                };
                size_t qkv_rows = (size_t)(Hi > kvd ? Hi : kvd);
                if (kl(s_gemv_warp_qkv, GRD_WARPS(qkv_rows), GEMV_WARP_BLOCK,
                       a) != 0)
                    goto fail;
            } else {
                cp_gpu_fn_t gv = gemv_fn(g->quant);
                rows = Hi;
                void *aq[] = { &g->q, &lw->q_w, &lw->q_s, &g->xn, &rows,
                               &cols };
                if (kl(gv, GRD(Hi), 256, aq) != 0) goto fail;
                void *bq[] = { &g->q, &lw->q_b, &Hi };
                if (kl(s_k_bias, GRD(Hi), 256, bq) != 0) goto fail;
                rows = kvd;
                void *ak[] = { &g->kv_k, &lw->k_w, &lw->k_s, &g->xn, &rows,
                               &cols };
                if (kl(gv, GRD(g->kv_dim), 256, ak) != 0) goto fail;
                void *bk[] = { &g->kv_k, &lw->k_b, &kvd };
                if (kl(s_k_bias, GRD(g->kv_dim), 256, bk) != 0) goto fail;
                void *av[] = { &g->kv_v, &lw->v_w, &lw->v_s, &g->xn, &rows,
                               &cols };
                if (kl(gv, GRD(g->kv_dim), 256, av) != 0) goto fail;
                void *bv[] = { &g->kv_v, &lw->v_b, &kvd };
                if (kl(s_k_bias, GRD(g->kv_dim), 256, bv) != 0) goto fail;
            }
        }
        pv_layer(Li, "qkv", t);

        t = pv_begin();
        {   /* rope on q (all heads) and k (kv heads only) */
            void *a[] = { &g->q, &nh_i, &hd_i, &pos_i, &g->theta };
            if (kl(s_k_rope, GRD((size_t)g->n_heads * (g->head_dim / 2)), 256, a) != 0)
                goto fail;
            void *b[] = { &g->kv_k, &nkv_i, &hd_i, &pos_i, &g->theta };
            if (kl(s_k_rope, GRD((size_t)g->kv_heads * (g->head_dim / 2)), 256, b) != 0)
                goto fail;
        }
        pv_layer(Li, "rope", t);

        t = pv_begin();
        {   /* cache push (DtoD at the token's slot) */
            cp_dptr_t dk =
                    g->kc[L] + (cp_dptr_t)(pos * g->kv_dim * sizeof(float));
            cp_dptr_t dv =
                    g->vc[L] + (cp_dptr_t)(pos * g->kv_dim * sizeof(float));
            if (cp_gpu_rt_copy_d2d(dk, g->kv_k, g->kv_dim * sizeof(float)) !=
                        0 ||
                cp_gpu_rt_copy_d2d(dv, g->kv_v, g->kv_dim * sizeof(float)) !=
                        0) {
                fprintf(stderr, "gpu: kv push failed\n");
                goto fail;
            }
        }
        pv_layer(Li, "kv_push", t);

        t = pv_begin();
        {   /* attention: scores -> softmax (in place) -> weighted v */
            size_t n = (size_t)g->n_heads * (pos + 1);
            void *a[] = { &g->score, &g->q, &g->kc[L],
                          &nh_i, &nkv_i, &hd_i, &pos_i, &scale };
            if (kl(s_k_ascore, GRD(n), 256, a) != 0) goto fail;
            void *b[] = { &g->score, &nh_i, &pos_i };
            if (kl(s_k_asoft, 1, (unsigned)g->n_heads, b) != 0) goto fail;
            void *c[] = { &g->attn, &g->score, &g->vc[L],
                          &nh_i, &nkv_i, &hd_i, &pos_i };
            if (kl(s_k_av, GRD((size_t)g->n_heads * g->head_dim), 256, c) != 0)
                goto fail;
        }
        pv_layer(Li, "attn", t);

        t = pv_begin();
        {   /* h += gemv(o_w, attn) — BF16 warp / quant tiled */
            rows = Hi; cols = Hi;
            if (g->quant == CP_QUANT_NONE) {
                void *a[] = { &g->proj, &lw->o_w, &g->attn, &rows, &cols };
                if (kl(s_gemv_warp, GRD_WARPS(Hi), GEMV_WARP_BLOCK, a) != 0)
                    goto fail;
            } else {
                void *a[] = { &g->proj, &lw->o_w, &lw->o_s, &g->attn, &rows,
                              &cols };
                if (kl(gemv_fn(g->quant), gemv_grid(g->quant, Hi),
                       gemv_block(g->quant), a) != 0)
                    goto fail;
            }
            void *b[] = { &g->h, &g->proj, &Hi };
            if (kl(s_k_add, GRD(Hi), 256, b) != 0) goto fail;
        }
        pv_layer(Li, "o_proj", t);

        t = pv_begin();
        {   /* xn = rmsnorm(h, post_ln) */
            void *a[] = { &g->xn, &g->h, &lw->post_ln, &Hi, &g->eps };
            if (kl_rms(a) != 0) goto fail;
        }
        pv_layer(Li, "mlp_rms", t);

        t = pv_begin();
        {
            rows = Ii; cols = Hi;
            if (g->quant == CP_QUANT_NONE) {
                /* fused: abuf = silu(gate @ xn) * (up @ xn) */
                void *a[] = { &g->abuf, &lw->gate, &lw->up, &g->xn, &rows,
                              &cols };
                if (kl(s_gemv_warp2_swiglu, GRD_WARPS(Ii), GEMV_WARP_BLOCK,
                       a) != 0)
                    goto fail;
            } else {
                void *a[] = { &g->gbuf, &lw->gate, &lw->gate_s, &g->ubuf,
                              &lw->up, &lw->up_s, &g->xn, &rows, &cols };
                if (kl(gemv2_fn(g->quant), gemv_grid(g->quant, Ii),
                       gemv_block(g->quant), a) != 0)
                    goto fail;
                void *c[] = { &g->abuf, &g->gbuf, &g->ubuf, &Ii };
                if (kl(s_k_swiglu, GRD(Ii), 256, c) != 0) goto fail;
            }
        }
        pv_layer(Li, "gate_up", t);

        t = pv_begin();
        {
            rows = Hi; cols = Ii;
            if (g->quant == CP_QUANT_NONE) {
                void *d[] = { &g->proj, &lw->down, &g->abuf, &rows, &cols };
                if (kl(s_gemv_warp, GRD_WARPS(Hi), GEMV_WARP_BLOCK, d) != 0)
                    goto fail;
            } else {
                void *d[] = { &g->proj, &lw->down, &lw->down_s, &g->abuf,
                              &rows, &cols };
                if (kl(gemv_fn(g->quant), gemv_grid(g->quant, Hi),
                       gemv_block(g->quant), d) != 0)
                    goto fail;
            }
            void *e[] = { &g->h, &g->proj, &Hi };
            if (kl(s_k_add, GRD(Hi), 256, e) != 0) goto fail;
        }
        pv_layer(Li, "down", t);
    }

    t = pv_begin();
    {
        void *a[] = { &g->xn, &g->h, &g->final_ln, &Hi, &g->eps };
        if (kl_rms(a) != 0) goto fail;
    }
    pv_top("final_rms", t);

    t = pv_begin();
    {
        rows = Vi; cols = Hi;
        if (g->quant == CP_QUANT_NONE) {
            void *b[] = { &g->logits, &g->embed, &g->xn, &rows, &cols };
            if (kl(s_gemv_warp, GRD_WARPS(Vi), GEMV_WARP_BLOCK, b) != 0)
                goto fail;
        } else {
            void *b[] = { &g->logits, &g->lm_w, &g->lm_s, &g->xn, &rows,
                          &cols };
            if (kl(gemv_fn(g->quant), gemv_grid(g->quant, Vi),
                   gemv_block(g->quant), b) != 0)
                goto fail;
        }
    }
    pv_top("lm_head", t);

    t = pv_begin();
    if (cp_gpu_rt_download(g->hlogits, g->logits,
                           (size_t)g->V * sizeof(float)) != 0) {
        fprintf(stderr, "gpu: logits download failed\n");
        goto fail;
    }
    pv_top("logits_d2h", t);

    cp_profile_step_end();
    return g->hlogits;

fail:
    cp_profile_step_end();
    return NULL;
}
