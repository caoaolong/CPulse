/*
 * qwen_kernels.cu - Qwen CUDA kernels (compiled at runtime via NVRTC)
 *
 * matvec_bf16 stays byte-identical to the original gputest kernel.
 * gemv_bf16_tiled*: shared-x tiling (one thread per row).
 * gemv_bf16_warp / warp2 / warp2_swiglu: warp-per-row, shared-x tile=512,
 *   float4 x load, uint2 (4×BF16) W packs; swiglu fused on writeback.
 * gemv_bf16_warp_qkv: fused q/k/v + bias.
 * BF16 forward uses warp for qkv / o_proj / gate_up(+swiglu) / down / lm_head.
 */

/* MS C/C++ IntelliSense is not a CUDA front-end; Nsight does not replace it.
 * NVRTC defines __CUDACC__ and ignores this block. */
#ifndef __CUDACC__
#define __global__
#define __device__
#define __host__
#define __shared__
#define __forceinline__ inline
struct __cp_dim3 {
    int x, y, z;
};
static __cp_dim3 threadIdx, blockIdx, blockDim, gridDim;
static inline void __syncthreads(void) {}
static inline float __uint_as_float(unsigned int x) {
    union {
        unsigned int u;
        float f;
    } v;
    v.u = x;
    return v.f;
}
template <typename T>
static inline T __ldg(const T *p) {
    return *p;
}
static inline float __shfl_down_sync(unsigned int, float v, int) { return v; }
static inline float sqrtf(float x) { return x; }
static inline float expf(float x) { return x; }
static inline float cosf(float x) { return x; }
static inline float sinf(float x) { return x; }
static inline float powf(float x, float) { return x; }
struct uint2 {
    unsigned int x, y;
};
struct float4 {
    float x, y, z, w;
};
#endif

#define CP_GEMV_TILE 512
#define CP_BF16_LO(p) __uint_as_float(((unsigned int)(p) & 0xffffu) << 16)
#define CP_BF16_HI(p) __uint_as_float(((unsigned int)(p) >> 16) << 16)

extern "C" __global__ void matvec_bf16(float *y, const unsigned short *W,
                                       const float *x, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float acc = 0.0f;
    const unsigned short *row = W + (size_t)r * (size_t)cols;
    for (int c = 0; c < cols; c++) {
        unsigned int u = (unsigned int)row[c] << 16;
        acc += __uint_as_float(u) * x[c];
    }
    y[r] = acc;
}
extern "C" __global__ void matvec_bf16_2(float *y1, const unsigned short *W1,
                                         float *y2, const unsigned short *W2,
                                         const float *x, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float a1 = 0.0f, a2 = 0.0f;
    const unsigned short *row1 = W1 + (size_t)r * (size_t)cols;
    const unsigned short *row2 = W2 + (size_t)r * (size_t)cols;
    for (int c = 0; c < cols; c++) {
        float xv = x[c];
        unsigned int u1 = (unsigned int)row1[c] << 16;
        unsigned int u2 = (unsigned int)row2[c] << 16;
        a1 += __uint_as_float(u1) * xv;
        a2 += __uint_as_float(u2) * xv;
    }
    y1[r] = a1;
    y2[r] = a2;
}
extern "C" __global__ void gemv_bf16_tiled(float *y, const unsigned short *W,
                                           const float *x, int rows, int cols) {
    __shared__ float xs[256];
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f;
    const unsigned short *wrow =
        (r < rows) ? (W + (size_t)r * (size_t)cols) : 0;
    for (int c0 = 0; c0 < cols; c0 += 256) {
        int tile = cols - c0;
        if (tile > 256) tile = 256;
        for (int i = threadIdx.x; i < tile; i += blockDim.x)
            xs[i] = x[c0 + i];
        __syncthreads();
        if (r < rows) {
            const unsigned short *wr = wrow + c0;
            int i = 0;
            if ((((size_t)wr) & 3u) == 0u) {
                for (; i + 1 < tile; i += 2) {
                    unsigned int pack = *(const unsigned int *)(wr + i);
                    unsigned int u0 = (pack & 0xffffu) << 16;
                    unsigned int u1 = (pack >> 16) << 16;
                    acc += __uint_as_float(u0) * xs[i];
                    acc += __uint_as_float(u1) * xs[i + 1];
                }
            }
            for (; i < tile; i++) {
                unsigned int u = (unsigned int)wr[i] << 16;
                acc += __uint_as_float(u) * xs[i];
            }
        }
        __syncthreads();
    }
    if (r < rows) y[r] = acc;
}
extern "C" __global__ void gemv_bf16_tiled2(float *y1, const unsigned short *W1,
                                            float *y2, const unsigned short *W2,
                                            const float *x, int rows, int cols) {
    __shared__ float xs[256];
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    float a1 = 0.0f, a2 = 0.0f;
    const unsigned short *w1 =
        (r < rows) ? (W1 + (size_t)r * (size_t)cols) : 0;
    const unsigned short *w2 =
        (r < rows) ? (W2 + (size_t)r * (size_t)cols) : 0;
    for (int c0 = 0; c0 < cols; c0 += 256) {
        int tile = cols - c0;
        if (tile > 256) tile = 256;
        for (int i = threadIdx.x; i < tile; i += blockDim.x)
            xs[i] = x[c0 + i];
        __syncthreads();
        if (r < rows) {
            const unsigned short *r1 = w1 + c0;
            const unsigned short *r2 = w2 + c0;
            int i = 0;
            if (((((size_t)r1) | (size_t)r2) & 3u) == 0u) {
                for (; i + 1 < tile; i += 2) {
                    unsigned int p1 = *(const unsigned int *)(r1 + i);
                    unsigned int p2 = *(const unsigned int *)(r2 + i);
                    float x0 = xs[i], x1 = xs[i + 1];
                    a1 += __uint_as_float((p1 & 0xffffu) << 16) * x0;
                    a1 += __uint_as_float((p1 >> 16) << 16) * x1;
                    a2 += __uint_as_float((p2 & 0xffffu) << 16) * x0;
                    a2 += __uint_as_float((p2 >> 16) << 16) * x1;
                }
            }
            for (; i < tile; i++) {
                float xv = xs[i];
                a1 += __uint_as_float((unsigned int)r1[i] << 16) * xv;
                a2 += __uint_as_float((unsigned int)r2[i] << 16) * xv;
            }
        }
        __syncthreads();
    }
    if (r < rows) { y1[r] = a1; y2[r] = a2; }
}
/* Load x tile into shared; prefer float4 when aligned. */
static __device__ void cp_load_x_tile(float *xs, const float *x, int c0,
                                     int tile) {
    if ((((size_t)(x + c0)) & 15u) == 0u) {
        int n4 = tile >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = __ldg((const float4 *)(x + c0 + (i << 2)));
            xs[(i << 2) + 0] = v.x;
            xs[(i << 2) + 1] = v.y;
            xs[(i << 2) + 2] = v.z;
            xs[(i << 2) + 3] = v.w;
        }
        for (int i = (n4 << 2) + threadIdx.x; i < tile; i += blockDim.x)
            xs[i] = __ldg(x + c0 + i);
    } else {
        for (int i = threadIdx.x; i < tile; i += blockDim.x)
            xs[i] = __ldg(x + c0 + i);
    }
}

extern "C" __global__ void gemv_bf16_warp(float *y, const unsigned short *W,
                                           const float *x, int rows, int cols) {
    __shared__ float xs[CP_GEMV_TILE];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int r = (int)blockIdx.x * warps + warp;
    float acc = 0.0f;
    const unsigned short *row =
        (r < rows) ? (W + (size_t)r * (size_t)cols) : 0;
    for (int c0 = 0; c0 < cols; c0 += CP_GEMV_TILE) {
        int tile = cols - c0;
        if (tile > CP_GEMV_TILE) tile = CP_GEMV_TILE;
        cp_load_x_tile(xs, x, c0, tile);
        __syncthreads();
        if (r < rows) {
            const unsigned short *wr = row + c0;
            int i = 0;
            /* 4 BF16 / lane step (uint2); warp covers 128 cols */
            if ((((size_t)wr) & 7u) == 0u) {
                for (; i + 128 <= tile; i += 128) {
                    int j = i + (lane << 2);
                    uint2 wp = __ldg((const uint2 *)(wr + j));
                    float x0 = xs[j], x1 = xs[j + 1], x2 = xs[j + 2],
                          x3 = xs[j + 3];
                    acc += CP_BF16_LO(wp.x) * x0;
                    acc += CP_BF16_HI(wp.x) * x1;
                    acc += CP_BF16_LO(wp.y) * x2;
                    acc += CP_BF16_HI(wp.y) * x3;
                }
            }
            if ((((size_t)wr) & 3u) == 0u) {
                for (; i + 64 <= tile; i += 64) {
                    int j = i + (lane << 1);
                    unsigned int p = __ldg((const unsigned int *)(wr + j));
                    acc += CP_BF16_LO(p) * xs[j];
                    acc += CP_BF16_HI(p) * xs[j + 1];
                }
            }
            for (; i + 32 <= tile; i += 32) {
                int j = i + lane;
                acc += __uint_as_float((unsigned int)__ldg(wr + j) << 16) *
                       xs[j];
            }
            if (i < tile) {
                int j = i + lane;
                if (j < tile)
                    acc += __uint_as_float((unsigned int)__ldg(wr + j) << 16) *
                           xs[j];
            }
        }
        __syncthreads();
    }
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (r < rows && lane == 0) y[r] = acc;
}
extern "C" __global__ void gemv_bf16_warp2(float *y1, const unsigned short *W1,
                                           float *y2, const unsigned short *W2,
                                           const float *x, int rows, int cols) {
    __shared__ float xs[CP_GEMV_TILE];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int r = (int)blockIdx.x * warps + warp;
    float a1 = 0.0f, a2 = 0.0f;
    const unsigned short *row1 =
        (r < rows) ? (W1 + (size_t)r * (size_t)cols) : 0;
    const unsigned short *row2 =
        (r < rows) ? (W2 + (size_t)r * (size_t)cols) : 0;
    for (int c0 = 0; c0 < cols; c0 += CP_GEMV_TILE) {
        int tile = cols - c0;
        if (tile > CP_GEMV_TILE) tile = CP_GEMV_TILE;
        cp_load_x_tile(xs, x, c0, tile);
        __syncthreads();
        if (r < rows) {
            const unsigned short *r1 = row1 + c0;
            const unsigned short *r2 = row2 + c0;
            int i = 0;
            if (((((size_t)r1) | (size_t)r2) & 7u) == 0u) {
                for (; i + 128 <= tile; i += 128) {
                    int j = i + (lane << 2);
                    uint2 p1 = __ldg((const uint2 *)(r1 + j));
                    uint2 p2 = __ldg((const uint2 *)(r2 + j));
                    float x0 = xs[j], x1 = xs[j + 1], x2 = xs[j + 2],
                          x3 = xs[j + 3];
                    a1 += CP_BF16_LO(p1.x) * x0;
                    a1 += CP_BF16_HI(p1.x) * x1;
                    a1 += CP_BF16_LO(p1.y) * x2;
                    a1 += CP_BF16_HI(p1.y) * x3;
                    a2 += CP_BF16_LO(p2.x) * x0;
                    a2 += CP_BF16_HI(p2.x) * x1;
                    a2 += CP_BF16_LO(p2.y) * x2;
                    a2 += CP_BF16_HI(p2.y) * x3;
                }
            }
            if (((((size_t)r1) | (size_t)r2) & 3u) == 0u) {
                for (; i + 64 <= tile; i += 64) {
                    int j = i + (lane << 1);
                    unsigned int p1 = __ldg((const unsigned int *)(r1 + j));
                    unsigned int p2 = __ldg((const unsigned int *)(r2 + j));
                    float x0 = xs[j], x1 = xs[j + 1];
                    a1 += CP_BF16_LO(p1) * x0;
                    a1 += CP_BF16_HI(p1) * x1;
                    a2 += CP_BF16_LO(p2) * x0;
                    a2 += CP_BF16_HI(p2) * x1;
                }
            }
            for (; i + 32 <= tile; i += 32) {
                int j = i + lane;
                float xv = xs[j];
                a1 += __uint_as_float((unsigned int)__ldg(r1 + j) << 16) * xv;
                a2 += __uint_as_float((unsigned int)__ldg(r2 + j) << 16) * xv;
            }
            if (i < tile) {
                int j = i + lane;
                if (j < tile) {
                    float xv = xs[j];
                    a1 += __uint_as_float((unsigned int)__ldg(r1 + j) << 16) * xv;
                    a2 += __uint_as_float((unsigned int)__ldg(r2 + j) << 16) * xv;
                }
            }
        }
        __syncthreads();
    }
    for (int off = 16; off > 0; off >>= 1) {
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
    }
    if (r < rows && lane == 0) {
        y1[r] = a1;
        y2[r] = a2;
    }
}
/* Dual GEMV (gate+up) then SwiGLU in-register: y = silu(gate) * up. */
extern "C" __global__ void gemv_bf16_warp2_swiglu(float *y,
                                                  const unsigned short *Wgate,
                                                  const unsigned short *Wup,
                                                  const float *x, int rows,
                                                  int cols) {
    __shared__ float xs[CP_GEMV_TILE];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int r = (int)blockIdx.x * warps + warp;
    float ag = 0.0f, au = 0.0f;
    const unsigned short *row_g =
        (r < rows) ? (Wgate + (size_t)r * (size_t)cols) : 0;
    const unsigned short *row_u =
        (r < rows) ? (Wup + (size_t)r * (size_t)cols) : 0;
    for (int c0 = 0; c0 < cols; c0 += CP_GEMV_TILE) {
        int tile = cols - c0;
        if (tile > CP_GEMV_TILE) tile = CP_GEMV_TILE;
        cp_load_x_tile(xs, x, c0, tile);
        __syncthreads();
        if (r < rows) {
            const unsigned short *rg = row_g + c0;
            const unsigned short *ru = row_u + c0;
            int i = 0;
            if (((((size_t)rg) | (size_t)ru) & 7u) == 0u) {
                for (; i + 128 <= tile; i += 128) {
                    int j = i + (lane << 2);
                    uint2 pg = __ldg((const uint2 *)(rg + j));
                    uint2 pu = __ldg((const uint2 *)(ru + j));
                    float x0 = xs[j], x1 = xs[j + 1], x2 = xs[j + 2],
                          x3 = xs[j + 3];
                    ag += CP_BF16_LO(pg.x) * x0;
                    ag += CP_BF16_HI(pg.x) * x1;
                    ag += CP_BF16_LO(pg.y) * x2;
                    ag += CP_BF16_HI(pg.y) * x3;
                    au += CP_BF16_LO(pu.x) * x0;
                    au += CP_BF16_HI(pu.x) * x1;
                    au += CP_BF16_LO(pu.y) * x2;
                    au += CP_BF16_HI(pu.y) * x3;
                }
            }
            if (((((size_t)rg) | (size_t)ru) & 3u) == 0u) {
                for (; i + 64 <= tile; i += 64) {
                    int j = i + (lane << 1);
                    unsigned int pg = __ldg((const unsigned int *)(rg + j));
                    unsigned int pu = __ldg((const unsigned int *)(ru + j));
                    float x0 = xs[j], x1 = xs[j + 1];
                    ag += CP_BF16_LO(pg) * x0;
                    ag += CP_BF16_HI(pg) * x1;
                    au += CP_BF16_LO(pu) * x0;
                    au += CP_BF16_HI(pu) * x1;
                }
            }
            for (; i + 32 <= tile; i += 32) {
                int j = i + lane;
                float xv = xs[j];
                ag += __uint_as_float((unsigned int)__ldg(rg + j) << 16) * xv;
                au += __uint_as_float((unsigned int)__ldg(ru + j) << 16) * xv;
            }
            if (i < tile) {
                int j = i + lane;
                if (j < tile) {
                    float xv = xs[j];
                    ag += __uint_as_float((unsigned int)__ldg(rg + j) << 16) * xv;
                    au += __uint_as_float((unsigned int)__ldg(ru + j) << 16) * xv;
                }
            }
        }
        __syncthreads();
    }
    for (int off = 16; off > 0; off >>= 1) {
        ag += __shfl_down_sync(0xffffffffu, ag, off);
        au += __shfl_down_sync(0xffffffffu, au, off);
    }
    if (r < rows && lane == 0)
        y[r] = (ag / (1.0f + expf(-ag))) * au;
}
extern "C" __global__ void gemv_bf16_warp_qkv(float *q, const unsigned short *Wq,
                                               const unsigned short *Bq,
                                               float *k, const unsigned short *Wk,
                                               const unsigned short *Bk,
                                               float *v, const unsigned short *Wv,
                                               const unsigned short *Bv,
                                               const float *x, int H, int kv_dim,
                                               int cols) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int r = (int)blockIdx.x * warps + warp;
    int do_q = (r < H);
    int do_kv = (r < kv_dim);
    float aq = 0.0f, ak = 0.0f, av = 0.0f;
    if (do_q || do_kv) {
        const unsigned short *rq = do_q ? Wq + (size_t)r * (size_t)cols : 0;
        const unsigned short *rk = do_kv ? Wk + (size_t)r * (size_t)cols : 0;
        const unsigned short *rv = do_kv ? Wv + (size_t)r * (size_t)cols : 0;
        for (int c = lane; c < cols; c += 32) {
            float xv = x[c];
            if (do_q)
                aq += __uint_as_float((unsigned int)rq[c] << 16) * xv;
            if (do_kv) {
                ak += __uint_as_float((unsigned int)rk[c] << 16) * xv;
                av += __uint_as_float((unsigned int)rv[c] << 16) * xv;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        aq += __shfl_down_sync(0xffffffffu, aq, off);
        ak += __shfl_down_sync(0xffffffffu, ak, off);
        av += __shfl_down_sync(0xffffffffu, av, off);
    }
    if (lane == 0) {
        if (do_q) {
            unsigned int u = (unsigned int)Bq[r] << 16;
            q[r] = aq + __uint_as_float(u);
        }
        if (do_kv) {
            unsigned int uk = (unsigned int)Bk[r] << 16;
            unsigned int uv = (unsigned int)Bv[r] << 16;
            k[r] = ak + __uint_as_float(uk);
            v[r] = av + __uint_as_float(uv);
        }
    }
}
extern "C" __global__ void embed_row(float *h, const unsigned short *E,
                                       int tok, int H) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    unsigned int u = (unsigned int)E[(size_t)tok * H + d] << 16;
    h[d] = __uint_as_float(u);
}
extern "C" __global__ void add_bf16_bias(float *y, const unsigned short *b,
                                           int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int u = (unsigned int)b[i] << 16;
    y[i] += __uint_as_float(u);
}
extern "C" __global__ void rmsnorm(float *y, const float *x,
                                    const unsigned short *w, int n, float eps) {
    __shared__ float sm[256];
    float local = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        local += x[i] * x[i];
    sm[threadIdx.x] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
        __syncthreads();
    }
    float inv = 1.0f / sqrtf(sm[0] / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        unsigned int u = (unsigned int)w[i] << 16;
        y[i] = x[i] * inv * __uint_as_float(u);
    }
}
extern "C" __global__ void rope(float *t, int n_heads, int head_dim,
                                int pos, float theta) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = head_dim / 2;
    if (idx >= n_heads * half) return;
    int h = idx / half;
    int i = idx - h * half;
    float *head = t + h * head_dim;
    float freq = powf(theta, -(float)(2 * i) / (float)head_dim);
    float ang = (float)pos * freq;
    float co = cosf(ang), si = sinf(ang);
    float a = head[i], b = head[i + half];
    head[i] = a * co - b * si;
    head[i + half] = a * si + b * co;
}
extern "C" __global__ void attn_scores(float *s, const float *q,
                                        const float *k, int n_heads,
                                        int kv_heads, int head_dim,
                                        int pos, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_heads * (pos + 1);
    if (idx >= total) return;
    int h = idx / (pos + 1);
    int j = idx - h * (pos + 1);
    int kh = h / (n_heads / kv_heads);
    const float *qh = q + h * head_dim;
    const float *kj = k + ((size_t)j * kv_heads + kh) * head_dim;
    float acc = 0.0f;
    for (int d = 0; d < head_dim; d++) acc += qh[d] * kj[d];
    s[idx] = acc * scale;
}
extern "C" __global__ void attn_softmax(float *s, int n_heads, int pos) {
    int h = threadIdx.x;
    if (h >= n_heads) return;
    float *sh = s + (size_t)h * (pos + 1);
    float m = sh[0];
    for (int j = 1; j <= pos; j++) if (sh[j] > m) m = sh[j];
    float sum = 0.0f;
    for (int j = 0; j <= pos; j++) { sh[j] = expf(sh[j] - m); sum += sh[j]; }
    float inv = 1.0f / sum;
    for (int j = 0; j <= pos; j++) sh[j] *= inv;
}
extern "C" __global__ void attn_av(float *out, const float *s,
                                    const float *v, int n_heads,
                                    int kv_heads, int head_dim, int pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_heads * head_dim) return;
    int h = idx / head_dim;
    int d = idx - h * head_dim;
    int kh = h / (n_heads / kv_heads);
    const float *sh = s + (size_t)h * (pos + 1);
    float acc = 0.0f;
    for (int j = 0; j <= pos; j++)
        acc += sh[j] * v[((size_t)j * kv_heads + kh) * head_dim + d];
    out[idx] = acc;
}
extern "C" __global__ void swiglu(float *y, const float *gate,
                                  const float *up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    y[i] = g / (1.0f + expf(-g)) * up[i];
}
extern "C" __global__ void add_inplace(float *h, const float *a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    h[i] += a[i];
}
extern "C" __global__ void gemv_i8_tiled(float *y, const signed char *W,
                                         const float *scale, const float *x,
                                         int rows, int cols) {
    __shared__ float xs[256];
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f;
    const signed char *wrow =
        (r < rows) ? (W + (size_t)r * (size_t)cols) : 0;
    float s = (r < rows) ? scale[r] : 0.0f;
    for (int c0 = 0; c0 < cols; c0 += 256) {
        int tile = cols - c0; if (tile > 256) tile = 256;
        for (int i = threadIdx.x; i < tile; i += blockDim.x)
            xs[i] = x[c0 + i];
        __syncthreads();
        if (r < rows) {
            const signed char *wr = wrow + c0;
            for (int i = 0; i < tile; i++)
                acc += (float)wr[i] * s * xs[i];
        }
        __syncthreads();
    }
    if (r < rows) y[r] = acc;
}
extern "C" __global__ void gemv_i8_tiled2(float *y1, const signed char *W1,
                                          const float *s1, float *y2,
                                          const signed char *W2,
                                          const float *s2, const float *x,
                                          int rows, int cols) {
    __shared__ float xs[256];
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    float a1 = 0.0f, a2 = 0.0f;
    const signed char *w1 =
        (r < rows) ? (W1 + (size_t)r * (size_t)cols) : 0;
    const signed char *w2 =
        (r < rows) ? (W2 + (size_t)r * (size_t)cols) : 0;
    float sc1 = (r < rows) ? s1[r] : 0.0f;
    float sc2 = (r < rows) ? s2[r] : 0.0f;
    for (int c0 = 0; c0 < cols; c0 += 256) {
        int tile = cols - c0; if (tile > 256) tile = 256;
        for (int i = threadIdx.x; i < tile; i += blockDim.x)
            xs[i] = x[c0 + i];
        __syncthreads();
        if (r < rows) {
            const signed char *r1 = w1 + c0, *r2 = w2 + c0;
            for (int i = 0; i < tile; i++) {
                float xv = xs[i];
                a1 += (float)r1[i] * sc1 * xv;
                a2 += (float)r2[i] * sc2 * xv;
            }
        }
        __syncthreads();
    }
    if (r < rows) { y1[r] = a1; y2[r] = a2; }
}
extern "C" __global__ void gemv_i4_tiled(float *y, const unsigned char *W,
                                         const float *scale, const float *x,
                                         int rows, int cols) {
    __shared__ float xs[256];
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f;
    int stride = (cols + 1) / 2;
    const unsigned char *wrow =
        (r < rows) ? (W + (size_t)r * (size_t)stride) : 0;
    float s = (r < rows) ? scale[r] : 0.0f;
    for (int c0 = 0; c0 < cols; c0 += 256) {
        int tile = cols - c0; if (tile > 256) tile = 256;
        for (int i = threadIdx.x; i < tile; i += blockDim.x)
            xs[i] = x[c0 + i];
        __syncthreads();
        if (r < rows) {
            for (int i = 0; i < tile; i++) {
                int c = c0 + i;
                unsigned char pack = wrow[c >> 1];
                int q = (c & 1) ? ((int)(signed char)pack >> 4)
                               : ((int)(signed char)(pack << 4) >> 4);
                acc += (float)q * s * xs[i];
            }
        }
        __syncthreads();
    }
    if (r < rows) y[r] = acc;
}
extern "C" __global__ void gemv_i4_tiled2(float *y1, const unsigned char *W1,
                                          const float *s1, float *y2,
                                          const unsigned char *W2,
                                          const float *s2, const float *x,
                                          int rows, int cols) {
    __shared__ float xs[256];
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    float a1 = 0.0f, a2 = 0.0f;
    int stride = (cols + 1) / 2;
    const unsigned char *w1 =
        (r < rows) ? (W1 + (size_t)r * (size_t)stride) : 0;
    const unsigned char *w2 =
        (r < rows) ? (W2 + (size_t)r * (size_t)stride) : 0;
    float sc1 = (r < rows) ? s1[r] : 0.0f;
    float sc2 = (r < rows) ? s2[r] : 0.0f;
    for (int c0 = 0; c0 < cols; c0 += 256) {
        int tile = cols - c0; if (tile > 256) tile = 256;
        for (int i = threadIdx.x; i < tile; i += blockDim.x)
            xs[i] = x[c0 + i];
        __syncthreads();
        if (r < rows) {
            for (int i = 0; i < tile; i++) {
                int c = c0 + i;
                unsigned char p1 = w1[c >> 1], p2 = w2[c >> 1];
                int q1 = (c & 1) ? ((int)(signed char)p1 >> 4)
                                : ((int)(signed char)(p1 << 4) >> 4);
                int q2 = (c & 1) ? ((int)(signed char)p2 >> 4)
                                : ((int)(signed char)(p2 << 4) >> 4);
                float xv = xs[i];
                a1 += (float)q1 * sc1 * xv;
                a2 += (float)q2 * sc2 * xv;
            }
        }
        __syncthreads();
    }
    if (r < rows) { y1[r] = a1; y2[r] = a2; }
}
