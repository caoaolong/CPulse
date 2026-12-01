/*
 * quant.c - BF16 -> int8/int4 per-row symmetric quant (see quant.h)
 */

#include "quant.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

const char *cp_quant_name(cp_quant_t q) {
    switch (q) {
    case CP_QUANT_NONE: return "none";
    case CP_QUANT_INT8: return "int8";
    case CP_QUANT_INT4: return "int4";
    default: return "?";
    }
}

int cp_quant_parse(const char *s, cp_quant_t *out) {
    if (!s || !out) return -1;
    char buf[16];
    size_t n = 0;
    for (; s[n] && n + 1 < sizeof buf; n++) buf[n] = (char)tolower((unsigned char)s[n]);
    buf[n] = '\0';
    if (strcmp(buf, "none") == 0 || strcmp(buf, "bf16") == 0 ||
        strcmp(buf, "off") == 0) {
        *out = CP_QUANT_NONE;
        return 0;
    }
    if (strcmp(buf, "int8") == 0 || strcmp(buf, "8") == 0) {
        *out = CP_QUANT_INT8;
        return 0;
    }
    if (strcmp(buf, "int4") == 0 || strcmp(buf, "4") == 0) {
        *out = CP_QUANT_INT4;
        return 0;
    }
    fprintf(stderr, "quant: unknown level '%s' (use none|int8|int4)\n", s);
    return -1;
}

size_t cp_quant_packed_bytes(cp_quant_t q, size_t rows, size_t cols) {
    if (rows == 0 || cols == 0) return 0;
    if (q == CP_QUANT_INT8) return rows * cols;
    if (q == CP_QUANT_INT4) return rows * ((cols + 1) / 2);
    return 0;
}

static int quant_row_i8(const uint16_t *row, size_t cols, int8_t *out,
                        float *scale_out) {
    float amax = 0.0f;
    for (size_t c = 0; c < cols; c++) {
        float v = fabsf(bf16_to_f32(row[c]));
        if (v > amax) amax = v;
    }
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv = 1.0f / scale;
    for (size_t c = 0; c < cols; c++) {
        float q = roundf(bf16_to_f32(row[c]) * inv);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        out[c] = (int8_t)q;
    }
    *scale_out = scale;
    return 0;
}

static int quant_row_i4(const uint16_t *row, size_t cols, uint8_t *out,
                        float *scale_out) {
    float amax = 0.0f;
    for (size_t c = 0; c < cols; c++) {
        float v = fabsf(bf16_to_f32(row[c]));
        if (v > amax) amax = v;
    }
    float scale = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
    float inv = 1.0f / scale;
    size_t packed = (cols + 1) / 2;
    for (size_t i = 0; i < packed; i++) {
        size_t c0 = i * 2;
        float q0 = roundf(bf16_to_f32(row[c0]) * inv);
        if (q0 > 7.0f) q0 = 7.0f;
        if (q0 < -7.0f) q0 = -7.0f;
        int i0 = (int)q0;
        int i1 = 0;
        if (c0 + 1 < cols) {
            float q1 = roundf(bf16_to_f32(row[c0 + 1]) * inv);
            if (q1 > 7.0f) q1 = 7.0f;
            if (q1 < -7.0f) q1 = -7.0f;
            i1 = (int)q1;
        }
        out[i] = (uint8_t)((i0 & 0xf) | ((i1 & 0xf) << 4));
    }
    *scale_out = scale;
    return 0;
}

int cp_quant_from_bf16(cp_quant_t q, const uint16_t *W, size_t rows,
                       size_t cols, void *out_q, float *out_scale) {
    if (!W || !out_q || !out_scale || rows == 0 || cols == 0) return -1;
    if (q == CP_QUANT_INT8) {
        int8_t *oq = (int8_t *)out_q;
        for (size_t r = 0; r < rows; r++) {
            if (quant_row_i8(W + r * cols, cols, oq + r * cols,
                             &out_scale[r]) != 0)
                return -1;
        }
        return 0;
    }
    if (q == CP_QUANT_INT4) {
        uint8_t *oq = (uint8_t *)out_q;
        size_t stride = (cols + 1) / 2;
        for (size_t r = 0; r < rows; r++) {
            if (quant_row_i4(W + r * cols, cols, oq + r * stride,
                             &out_scale[r]) != 0)
                return -1;
        }
        return 0;
    }
    return -1;
}
