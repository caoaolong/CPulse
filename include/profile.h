/*
 * profile.h - optional per-token / per-stage timing (JSONL)
 *
 * Enabled via --verbose / --verbose=path. GPU path syncs around stages
 * so timestamps reflect device work; this slows generation slightly.
 */

#ifndef PROFILE_H
#define PROFILE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Open append JSONL at path. path NULL/"" disables. Returns 0 on success. */
int  cp_profile_open(const char *path);
void cp_profile_close(void);
int  cp_profile_on(void);

double cp_profile_now_ms(void);

/* Begin one forward step; n_layers sizes the per-layer stage table. */
void cp_profile_step_begin(size_t pos, uint32_t tok, const char *device,
                           int n_layers);

/* Non-layer stages: embed / final_rms / lm_head / logits_d2h / ... */
void cp_profile_add(const char *stage, double ms);

/* Per-layer stage (attn_rms, qkv, rope, ...). */
void cp_profile_layer_add(int layer, const char *stage, double ms);

/* Flush one JSONL line and reset the current step. */
void cp_profile_step_end(void);

#ifdef __cplusplus
}
#endif

#endif /* PROFILE_H */
