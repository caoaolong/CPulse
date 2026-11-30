/*
 * t5/generate.c - T5 generate (see t5/generate.h)
 */

#include "t5/generate.h"
#include "t5/decoder.h"
#include "t5/encoder.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

struct cp_t5_session {
    const cp_t5_config_t  *cfg;
    const cp_t5_weights_t *w;
    cp_t5_encoder_t       *enc;
    cp_t5_decoder_t       *dec;
    size_t                 max_src;
    size_t                 max_tgt;
};

int cp_t5_session_init(cp_t5_session_t **out, const cp_t5_config_t *cfg,
                       const cp_t5_weights_t *w, size_t max_src,
                       size_t max_tgt) {
    if (!out || !cfg || !w) return -1;
    *out = NULL;
    if (max_src == 0) max_src = 512;
    if (max_tgt == 0) max_tgt = 512;

    cp_t5_session_t *s = calloc(1, sizeof *s);
    if (!s) {
        fprintf(stderr, "cp_t5_session: out of memory\n");
        return -1;
    }
    s->cfg = cfg;
    s->w = w;
    s->max_src = max_src;
    s->max_tgt = max_tgt;

    if (cp_t5_encoder_init(&s->enc, cfg, w, max_src) != 0) {
        free(s);
        return -1;
    }
    if (cp_t5_decoder_init(&s->dec, cfg, w, max_src, max_tgt) != 0) {
        cp_t5_encoder_free(s->enc);
        free(s);
        return -1;
    }
    *out = s;
    return 0;
}

void cp_t5_session_free(cp_t5_session_t *s) {
    if (!s) return;
    cp_t5_decoder_free(s->dec);
    cp_t5_encoder_free(s->enc);
    free(s);
}

int cp_t5_generate(cp_t5_session_t *s, const uint32_t *src, size_t src_n,
                   uint32_t *out_ids, size_t out_cap, int max_new,
                   const cp_sample_cfg_t *sample,
                   cp_t5_gen_token_fn on_token, void *userdata) {
    if (!s || !s->enc || !s->dec || !s->cfg || !src || src_n == 0) return -1;
    if (src_n > s->max_src) {
        fprintf(stderr, "cp_t5_generate: src_n=%zu exceeds max_src=%zu\n",
                src_n, s->max_src);
        return -1;
    }
    if (max_new < 0) max_new = 0;
    if ((size_t)max_new > s->max_tgt) max_new = (int)s->max_tgt;

    double t0 = now_ms();
    const float *mem = cp_t5_encoder_run(s->enc, src, src_n);
    if (!mem) {
        fprintf(stderr, "cp_t5_generate: encoder failed\n");
        return -1;
    }
    if (cp_t5_decoder_set_memory(s->dec, mem, src_n) != 0) {
        fprintf(stderr, "cp_t5_generate: set_memory failed\n");
        return -1;
    }
    double prefill_ms = now_ms() - t0;
    /* stdout: VS Code cppdbg Debug Console often drops stderr */
    printf("gen: prefill tokens=%zu ms=%.2f\n", src_n, prefill_ms);
    fflush(stdout);

    const cp_t5_config_t *cfg = s->cfg;
    cp_sampler_t *smp = NULL;
    if (cp_sampler_init(&smp, cfg->vocab_size, sample) != 0) {
        fprintf(stderr, "cp_t5_generate: sampler init failed\n");
        return -1;
    }

    uint32_t tok = cfg->decoder_start_token_id;
    int n_gen = 0;
    /* token#1 ms = encoder + first decode step (TTFT); later = one step */
    double t_token = t0;
    double decode_sum_ms = 0.0;
    int decode_n = 0;

    for (int g = 0; g < max_new; g++) {
        size_t pos = (size_t)g;
        const float *logits = cp_t5_decoder_step(s->dec, tok, pos);
        if (!logits) {
            fprintf(stderr, "cp_t5_generate: decode failed at pos %zu\n", pos);
            cp_sampler_free(smp);
            return -1;
        }
        uint32_t next = cp_sampler_next(smp, logits, cfg->vocab_size);

        double token_ms = now_ms() - t_token;
        printf("gen: token#%d id=%u ms=%.2f\n", n_gen + 1, next, token_ms);
        fflush(stdout);
        if (n_gen > 0) {
            decode_sum_ms += token_ms;
            decode_n++;
        }

        if (out_ids && (size_t)n_gen < out_cap)
            out_ids[n_gen] = next;
        n_gen++;

        if (next == cfg->eos_token_id)
            break;

        if (on_token) on_token(next, pos, userdata);
        tok = next;
        t_token = now_ms();
    }

    double total_ms = now_ms() - t0;
    if (decode_n > 0) {
        printf("gen: done n_gen=%d decode_avg_ms=%.2f total_ms=%.2f\n",
               n_gen, decode_sum_ms / (double)decode_n, total_ms);
    } else {
        printf("gen: done n_gen=%d decode_avg_ms=n/a total_ms=%.2f\n",
               n_gen, total_ms);
    }
    fflush(stdout);

    cp_sampler_free(smp);
    return n_gen;
}
