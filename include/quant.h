/*
 * quant.h - runtime weight quantization levels (load-time from BF16)
 *
 * --quant=none|int8|int4
 * Matmul weights only (q/k/v/o, gate/up/down, lm_head); per-row scales.
 */

#ifndef QUANT_H
#define QUANT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CP_QUANT_NONE = 0,
    CP_QUANT_INT8 = 1,
    CP_QUANT_INT4 = 2
} cp_quant_t;

/* Parse "none"/"int8"/"int4" (case-insensitive). Returns 0 on success. */
int cp_quant_parse(const char *s, cp_quant_t *out);

const char *cp_quant_name(cp_quant_t q);

/* Bytes of packed weights for a rows×cols matrix. */
size_t cp_quant_packed_bytes(cp_quant_t q, size_t rows, size_t cols);

/*
 * Quantize row-major BF16 matrix.
 * out_q: cp_quant_packed_bytes(...)
 * out_scale: rows floats (caller allocates)
 * Returns 0 on success.
 */
int cp_quant_from_bf16(cp_quant_t q, const uint16_t *W, size_t rows,
                       size_t cols, void *out_q, float *out_scale);

#ifdef __cplusplus
}
#endif

#endif /* QUANT_H */
