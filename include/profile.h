/*
 * profile.h - optional per-token / per-stage timing (JSONL)
 *
 * Enabled via --verbose / --verbose=path. GPU path syncs around stages
 * so timestamps reflect device work; this slows generation slightly.
 *
 * One inference (cp_generate) => one JSONL file:
 *   configure(--verbose) then run_begin/run_end around generate.
 * Bare --verbose => profiles/YYYYMMDD-HHMMSS-NNN-verbose.jsonl per run.
 * --verbose=path => unique file derived from path per run.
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
 * Arm/disarm profiling for subsequent runs.
 * path == NULL => off; path == CP_PROFILE_AUTO ("") => auto names under profiles/;
 * otherwise treat as path template (each run gets a unique sibling file).
 */
void cp_profile_configure(const char *path);

/* Open a fresh JSONL for this inference; no-op if not configured. */
int  cp_profile_run_begin(void);
/* Flush/close the current run file; keeps configure armed. */
void cp_profile_run_end(void);

/* Low-level open/close (prefer run_begin/run_end). */
int  cp_profile_open(const char *path);
void cp_profile_close(void);
int  cp_profile_on(void);

/* Last opened path (valid while profiling is on). */
const char *cp_profile_path(void);

double cp_profile_now_ms(void);

void cp_profile_step_begin(size_t pos, uint32_t tok, const char *device,
                           int n_layers); /* n_layers kept for API; unused */
void cp_profile_add(const char *stage, double ms);
/* Sum into top-level stages (no per-layer JSON); layer index ignored. */
void cp_profile_layer_add(int layer, const char *stage, double ms);
void cp_profile_step_end(void);

#ifdef __cplusplus
}
#endif

#endif /* PROFILE_H */
