/*
 * generate.c - generation session (see generate.h)
 *
 * Prefill walks the prompt through cp_forward_step; decode repeatedly
 * samples the latest logits until a stop id or max_new.
 */

#include "qwen/generate.h"
#include "qwen/forward.h"
#include "profile.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Qwen chat end marker; kept as a hard stop alongside cfg->eos_token_id. */
#define CP_IM_END_ID 151645u

struct cp_session {
    const cp_config_t  *cfg;
    cp_forward_t       *fw;
};

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

static int is_stop_id(const cp_config_t *cfg, uint32_t id) {
    return id == cfg->eos_token_id || id == CP_IM_END_ID;
}

int cp_session_init(cp_session_t **out, const cp_config_t *cfg,
                    const cp_weights_t *w, int use_gpu, cp_quant_t quant) {
    if (!out || !cfg || !w) return -1;
    *out = NULL;

    cp_session_t *s = calloc(1, sizeof *s);
    if (!s) {
        fprintf(stderr, "cp_session: out of memory\n");
        return -1;
    }
    s->cfg = cfg;
    if (cp_forward_init(&s->fw, cfg, w, use_gpu, quant) != 0) {
        free(s);
        return -1;
    }
    *out = s;
    return 0;
}

int cp_session_on_gpu(const cp_session_t *s) {
    return s && s->fw ? cp_forward_on_gpu(s->fw) : 0;
}

void cp_session_reset(cp_session_t *s) {
    if (!s) return;
    cp_forward_reset(s->fw);
}

void cp_session_free(cp_session_t *s) {
    if (!s) return;
    cp_forward_free(s->fw);
    free(s);
}

int cp_generate(cp_session_t *s,
                const uint32_t *prompt, size_t prompt_n,
                uint32_t *out_ids, size_t out_cap,
                int max_new, const cp_sample_cfg_t *sample,
                cp_gen_token_fn on_token, void *userdata) {
    if (!s || !s->fw || !s->cfg || !prompt || prompt_n == 0) return -1;
    if (max_new < 0) max_new = 0;

    const cp_config_t *cfg = s->cfg;
    const float *logits = NULL;

    cp_sampler_t *smp = NULL;
    if (cp_sampler_init(&smp, cfg->vocab_size, sample) != 0) {
        fprintf(stderr, "cp_generate: sampler init failed\n");
        return -1;
    }

    if (cp_profile_run_begin() != 0) {
        cp_sampler_free(smp);
        return -1;
    }

    int n_gen = -1;
    double t0 = now_ms();
    for (size_t i = 0; i < prompt_n; i++) {
        logits = cp_forward_step(s->fw, prompt[i], i);
        if (!logits) {
            fprintf(stderr, "cp_generate: prefill failed at pos %zu\n", i);
            goto done;
        }
    }
    double prefill_ms = now_ms() - t0;
    /* stdout: VS Code cppdbg Debug Console often drops stderr */
    printf("gen: prefill tokens=%zu ms=%.2f\n", prompt_n, prefill_ms);
    fflush(stdout);

    n_gen = 0;
    size_t pos = prompt_n;
    uint32_t next = cp_sampler_next(smp, logits, cfg->vocab_size);

    /* token#1 ms = prefill + first sample (TTFT); later = decode step + sample */
    double t_token = t0;
    double decode_sum_ms = 0.0;
    int decode_n = 0;

    for (int g = 0; g < max_new; g++) {
        if (is_stop_id(cfg, next)) break;

        double token_ms = now_ms() - t_token;
        printf("gen: token#%d id=%u ms=%.2f\n", n_gen + 1, next, token_ms);
        fflush(stdout);
        if (n_gen > 0) {
            decode_sum_ms += token_ms;
            decode_n++;
        }

        if (out_ids && (size_t)n_gen < out_cap) {
            out_ids[n_gen] = next;
        }
        if (on_token) on_token(next, pos, userdata);
        n_gen++;

        t_token = now_ms();
        logits = cp_forward_step(s->fw, next, pos++);
        if (!logits) break;
        next = cp_sampler_next(smp, logits, cfg->vocab_size);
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

done:
    cp_profile_run_end();
    cp_sampler_free(smp);
    return n_gen;
}
