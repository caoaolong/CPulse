/*
 * profile.h - optional per-token / per-stage timing (JSONL)
 *
 * Enabled via --verbose / --verbose=path. GPU path syncs around stages
 * so timestamps reflect device work; this slows generation slightly.
 *
 * Bare --verbose writes profiles/YYYYMMDD-HHMMSS-verbose.jsonl
 * (--verbose=path keeps an explicit path).
 */

#ifndef PROFILE_H
#define PROFILE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef CP_PROFILE_DIR
#define CP_PROFILE_DIR "profiles"
#endif

/* Sentinel: empty string => auto timestamp under CP_PROFILE_DIR. */
#ifndef CP_PROFILE_AUTO
#define CP_PROFILE_AUTO ""
#endif

/*
 * Open append JSONL.
 * path == CP_PROFILE_AUTO ("") => profiles/<timestamp>-verbose.jsonl
 * otherwise use path as given.
 * Returns 0 on success.
 */
int  cp_profile_open(const char *path);
void cp_profile_close(void);
int  cp_profile_on(void);

/* Last opened path (valid while profiling is on). */
const char *cp_profile_path(void);

double cp_profile_now_ms(void);

void cp_profile_step_begin(size_t pos, uint32_t tok, const char *device,
                           int n_layers);
void cp_profile_add(const char *stage, double ms);
void cp_profile_layer_add(int layer, const char *stage, double ms);
void cp_profile_step_end(void);

#ifdef __cplusplus
}
#endif

#endif /* PROFILE_H */
