/*
 * gpu_runtime.c - shared CUDA driver + NVRTC shell (see gpu_runtime.h)
 */

#include "gpu_runtime.h"

#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#include <dlfcn.h>
#include <dirent.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#include <windows.h>
#endif

/* ---------------- minimal driver-API / NVRTC declarations ---------------- */

typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef unsigned long long CUdeviceptr;
#define CUDA_SUCCESS 0
#define CU_CTX_SCHED_BLOCKING_SYNC 4
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76

typedef struct _nvrtcProgram *nvrtcProgram;
typedef int nvrtcResult;
#define NVRTC_SUCCESS 0

static CUresult (*p_cuInit)(unsigned int);
static CUresult (*p_cuDeviceGet)(CUdevice *, int);
static CUresult (*p_cuDeviceGetName)(char *, int, CUdevice);
static CUresult (*p_cuDeviceGetAttribute)(int *, int, CUdevice);
static CUresult (*p_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
static CUresult (*p_cuCtxDestroy_v2)(CUcontext);
static CUresult (*p_cuCtxSynchronize)(void);
static CUresult (*p_cuMemAlloc_v2)(CUdeviceptr *, size_t);
static CUresult (*p_cuMemFree_v2)(CUdeviceptr);
static CUresult (*p_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
static CUresult (*p_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
static CUresult (*p_cuMemcpyDtoD_v2)(CUdeviceptr, CUdeviceptr, size_t);
static CUresult (*p_cuModuleLoadData)(CUmodule *, const void *);
static CUresult (*p_cuModuleUnload)(CUmodule);
static CUresult (*p_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
static CUresult (*p_cuLaunchKernel)(CUfunction, unsigned int, unsigned int,
                                    unsigned int, unsigned int, unsigned int,
                                    unsigned int, unsigned int, CUstream,
                                    void **, void **);

static nvrtcResult (*p_nvrtcCreateProgram)(nvrtcProgram *, const char *,
                                           const char *, int,
                                           const char *const *,
                                           const char *const *);
static nvrtcResult (*p_nvrtcCompileProgram)(nvrtcProgram, int,
                                            const char *const *);
static nvrtcResult (*p_nvrtcGetPTXSize)(nvrtcProgram, size_t *);
static nvrtcResult (*p_nvrtcGetPTX)(nvrtcProgram, char *);
static nvrtcResult (*p_nvrtcDestroyProgram)(nvrtcProgram *);
static const char *(*p_nvrtcGetErrorString)(nvrtcResult);
static nvrtcResult (*p_nvrtcGetProgramLogSize)(nvrtcProgram, size_t *);
static nvrtcResult (*p_nvrtcGetProgramLog)(nvrtcProgram, char *);

static void     *s_hCuda;
static void     *s_hNvrtc;
static CUcontext s_ctx;
static int       s_ready;
static int       s_ref;
static int       s_major, s_minor;

/* Debug Console (cppdbg) often drops stderr; mirror to stdout. */
static void gpu_log(const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    vfprintf(stderr, fmt, ap);
    vfprintf(stdout, fmt, ap2);
    va_end(ap2);
    va_end(ap);
    fflush(stdout);
}

static int load_sym(void *h, const char *lib, const char *sym, void **out) {
    *out = dlsym(h, sym);
    if (!*out) {
        gpu_log("gpu_rt: dlsym '%s' missing in %s\n", sym, lib);
        return -1;
    }
    return 0;
}

#define LOAD_CU(sym) \
    if (load_sym(s_hCuda, "nvcuda", #sym, (void **)&p_##sym) != 0) return -1
#define LOAD_NVRTC(sym) \
    if (load_sym(s_hNvrtc, "nvrtc", #sym, (void **)&p_##sym) != 0) return -1

static int str_starts(const char *s, const char *p) {
    return strncmp(s, p, strlen(p)) == 0;
}

static int str_ends(const char *s, const char *p) {
    size_t a = strlen(s), b = strlen(p);
    return a >= b && strcmp(s + a - b, p) == 0;
}

/*
 * NVRTC loads nvrtc-builtins64_*.dll by bare name. After dlopen(full path),
 * Windows will not search that directory unless it is on PATH / SetDllDirectory.
 */
static void set_dll_search_dir(const char *dir) {
    char win[1024];
    size_t i;
    for (i = 0; dir[i] && i + 1 < sizeof win; i++)
        win[i] = (dir[i] == '/') ? '\\' : dir[i];
    win[i] = '\0';

    void *k32 = dlopen("kernel32.dll", RTLD_NOW);
    if (!k32) return;
    int (*SetDllDirectoryA)(const char *) =
            (int (*)(const char *))dlsym(k32, "SetDllDirectoryA");
    if (SetDllDirectoryA && SetDllDirectoryA(win))
        gpu_log("gpu_rt: DLL search dir = %s\n", win);
}

static void *try_open_in(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return NULL;
    set_dll_search_dir(dir);
    struct dirent *e;
    void *h = NULL;
    char full[1024];
    while ((e = readdir(d)) != NULL) {
        if (!str_starts(e->d_name, "nvrtc64_") || !str_ends(e->d_name, ".dll"))
            continue;
        if (strstr(e->d_name, ".alt.")) continue;
        snprintf(full, sizeof full, "%s/%s", dir, e->d_name);
        h = dlopen(full, RTLD_NOW);
        if (h) {
            gpu_log("gpu_rt: NVRTC loaded from %s\n", full);
            break;
        }
    }
    closedir(d);
    return h;
}

static void *open_nvrtc(void) {
    char dir[1024];
    const char *env = getenv("CUDA_PATH");
    if (env && *env) {
        gpu_log("gpu_rt: CUDA_PATH=%s\n", env);
        snprintf(dir, sizeof dir, "%s/bin/x64", env);
        void *h = try_open_in(dir);
        if (h) return h;
        snprintf(dir, sizeof dir, "%s/bin", env);
        h = try_open_in(dir);
        if (h) return h;
        gpu_log("gpu_rt: NVRTC not found under CUDA_PATH, scanning toolkit root\n");
    }
    const char *root = "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA";
    DIR *d = opendir(root);
    if (!d) {
        gpu_log("gpu_rt: CUDA toolkit root not found: %s\n", root);
        return NULL;
    }
    /* Prefer CUDA 12.x (supports Pascal sm_61); skip 13+ when both exist. */
    struct dirent *e;
    void *h = NULL;
    char sub[1024];
    char best12[64] = {0};
    while ((e = readdir(d)) != NULL) {
        if (e->d_name[0] == '.') continue;
        if (strncmp(e->d_name, "v12", 3) != 0) continue;
        if (!best12[0] || strcmp(e->d_name, best12) > 0)
            snprintf(best12, sizeof best12, "%s", e->d_name);
    }
    rewinddir(d);
    if (best12[0]) {
        snprintf(sub, sizeof sub, "%s/%s/bin/x64", root, best12);
        h = try_open_in(sub);
        if (!h) {
            snprintf(sub, sizeof sub, "%s/%s/bin", root, best12);
            h = try_open_in(sub);
        }
        if (h) {
            closedir(d);
            return h;
        }
    }
    while ((e = readdir(d)) != NULL) {
        if (e->d_name[0] == '.') continue;
        snprintf(sub, sizeof sub, "%s/%s/bin/x64", root, e->d_name);
        h = try_open_in(sub);
        if (h) break;
        snprintf(sub, sizeof sub, "%s/%s/bin", root, e->d_name);
        h = try_open_in(sub);
        if (h) break;
    }
    closedir(d);
    return h;
}

static void rt_teardown(void) {
    if (s_ctx && p_cuCtxDestroy_v2) {
        p_cuCtxDestroy_v2(s_ctx);
        s_ctx = NULL;
    }
    if (s_hNvrtc) {
        dlclose(s_hNvrtc);
        s_hNvrtc = NULL;
    }
    if (s_hCuda) {
        dlclose(s_hCuda);
        s_hCuda = NULL;
    }
    s_ready = 0;
    s_ref = 0;
    s_major = s_minor = 0;
}

int cp_gpu_rt_init(void) {
    if (s_ready) {
        s_ref++;
        return 0;
    }

    s_hCuda = dlopen("nvcuda.dll", RTLD_NOW);
    if (!s_hCuda) {
        gpu_log("gpu_rt: cannot load nvcuda.dll (no NVIDIA driver?)\n");
        return -1;
    }
    LOAD_CU(cuInit);
    LOAD_CU(cuDeviceGet);
    LOAD_CU(cuDeviceGetName);
    LOAD_CU(cuDeviceGetAttribute);
    LOAD_CU(cuCtxCreate_v2);
    LOAD_CU(cuCtxDestroy_v2);
    LOAD_CU(cuCtxSynchronize);
    LOAD_CU(cuMemAlloc_v2);
    LOAD_CU(cuMemFree_v2);
    LOAD_CU(cuMemcpyHtoD_v2);
    LOAD_CU(cuMemcpyDtoH_v2);
    LOAD_CU(cuMemcpyDtoD_v2);
    LOAD_CU(cuModuleLoadData);
    LOAD_CU(cuModuleUnload);
    LOAD_CU(cuModuleGetFunction);
    LOAD_CU(cuLaunchKernel);

    s_hNvrtc = open_nvrtc();
    if (!s_hNvrtc) {
        gpu_log("gpu_rt: NVRTC library not found\n");
        rt_teardown();
        return -1;
    }
    LOAD_NVRTC(nvrtcCreateProgram);
    LOAD_NVRTC(nvrtcCompileProgram);
    LOAD_NVRTC(nvrtcGetPTXSize);
    LOAD_NVRTC(nvrtcGetPTX);
    LOAD_NVRTC(nvrtcDestroyProgram);
    LOAD_NVRTC(nvrtcGetErrorString);
    LOAD_NVRTC(nvrtcGetProgramLogSize);
    LOAD_NVRTC(nvrtcGetProgramLog);

    if (p_cuInit(0) != CUDA_SUCCESS) {
        gpu_log("gpu_rt: cuInit failed\n");
        rt_teardown();
        return -1;
    }

    CUdevice dev = 0;
    if (p_cuDeviceGet(&dev, 0) != CUDA_SUCCESS) {
        gpu_log("gpu_rt: cuDeviceGet failed\n");
        rt_teardown();
        return -1;
    }
    char name[256] = {0};
    if (p_cuDeviceGetName(name, sizeof name, dev) == CUDA_SUCCESS)
        gpu_log("gpu_rt: device 0: %s\n", name);

    if (p_cuDeviceGetAttribute(&s_major,
                               CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                               dev) != CUDA_SUCCESS ||
        p_cuDeviceGetAttribute(&s_minor,
                               CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                               dev) != CUDA_SUCCESS) {
        gpu_log("gpu_rt: get compute capability failed\n");
        rt_teardown();
        return -1;
    }
    gpu_log("gpu_rt: compute capability %d.%d\n", s_major, s_minor);

    /* Prefer non-blocking under debuggers; fall back if needed. */
    CUresult cr = p_cuCtxCreate_v2(&s_ctx, 0, dev);
    if (cr != CUDA_SUCCESS) {
        gpu_log("gpu_rt: cuCtxCreate(flags=0) failed (CUresult=%d), retry BLOCKING\n",
                (int)cr);
        cr = p_cuCtxCreate_v2(&s_ctx, CU_CTX_SCHED_BLOCKING_SYNC, dev);
    }
    if (cr != CUDA_SUCCESS) {
        gpu_log("gpu_rt: cuCtxCreate failed (CUresult=%d)\n", (int)cr);
        rt_teardown();
        return -1;
    }
    gpu_log("gpu_rt: CUDA context ready\n");

    s_ready = 1;
    s_ref = 1;
    return 0;
}

void cp_gpu_rt_shutdown(void) {
    if (!s_ready) return;
    if (s_ref > 1) {
        s_ref--;
        return;
    }
    rt_teardown();
}

int cp_gpu_rt_ready(void) {
    return s_ready;
}

int cp_gpu_rt_cc(int *major, int *minor) {
    if (!s_ready) return -1;
    if (major) *major = s_major;
    if (minor) *minor = s_minor;
    return 0;
}

int cp_gpu_rt_compile(const char *src, const char *name,
                      cp_gpu_module_t *out_mod) {
    if (!s_ready || !src || !out_mod) return -1;
    *out_mod = NULL;

    nvrtcProgram prog = NULL;
    char arch[64];
    snprintf(arch, sizeof arch, "--gpu-architecture=compute_%d%d", s_major,
             s_minor);
    const char *opts[] = {arch};
    gpu_log("gpu_rt: NVRTC compiling %s with %s\n",
            name ? name : "kernels.cu", arch);

    if (p_nvrtcCreateProgram(&prog, src, name ? name : "kernels.cu", 0, NULL,
                             NULL) != NVRTC_SUCCESS) {
        gpu_log("gpu_rt: nvrtcCreateProgram failed\n");
        return -1;
    }
    nvrtcResult cr = p_nvrtcCompileProgram(prog, 1, opts);
    if (cr != NVRTC_SUCCESS) {
        size_t logSize = 0;
        p_nvrtcGetProgramLogSize(prog, &logSize);
        char *log = malloc(logSize ? logSize : 1);
        if (log && logSize) p_nvrtcGetProgramLog(prog, log);
        gpu_log("gpu_rt: NVRTC compile failed (%s):\n%s\n",
                p_nvrtcGetErrorString(cr), log ? log : "");
        free(log);
        p_nvrtcDestroyProgram(&prog);
        return -1;
    }

    size_t ptxSize = 0;
    if (p_nvrtcGetPTXSize(prog, &ptxSize) != NVRTC_SUCCESS || ptxSize == 0) {
        gpu_log("gpu_rt: nvrtcGetPTXSize failed\n");
        p_nvrtcDestroyProgram(&prog);
        return -1;
    }
    char *ptx = malloc(ptxSize);
    if (!ptx) {
        p_nvrtcDestroyProgram(&prog);
        return -1;
    }

    CUmodule mod = NULL;
    int rc = -1;
    if (p_nvrtcGetPTX(prog, ptx) == NVRTC_SUCCESS &&
        p_cuModuleLoadData(&mod, ptx) == CUDA_SUCCESS) {
        *out_mod = (cp_gpu_module_t)mod;
        rc = 0;
    } else {
        gpu_log("gpu_rt: PTX load failed\n");
    }
    free(ptx);
    p_nvrtcDestroyProgram(&prog);
    return rc;
}

static int file_readable(const char *path) {
    struct stat st;
    return path && path[0] && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static void dirname_inplace(char *p) {
    size_t n = strlen(p);
    while (n > 1 && (p[n - 1] == '/' || p[n - 1] == '\\')) p[--n] = '\0';
    char *slash = strrchr(p, '/');
    char *bslash = strrchr(p, '\\');
    char *s = slash;
    if (bslash && (!s || bslash > s)) s = bslash;
    if (!s) {
        p[0] = '.';
        p[1] = '\0';
        return;
    }
    if (s == p) {
        p[1] = '\0';
        return;
    }
    *s = '\0';
}

static const char *path_basename(const char *path) {
    const char *sl = strrchr(path, '/');
    const char *bs = strrchr(path, '\\');
    const char *s = sl;
    if (bs && (!s || bs > s)) s = bs;
    return (s && s[1]) ? s + 1 : path;
}

static int resolve_kernel_path(const char *name, char *out, size_t cap) {
    if (!name || !name[0] || !out || cap == 0) return -1;

    /* Absolute / drive-letter path: use as-is. */
    if (name[0] == '/' || name[0] == '\\' ||
        ((((name[0] >= 'A' && name[0] <= 'Z') ||
           (name[0] >= 'a' && name[0] <= 'z')) &&
          name[1] == ':'))) {
        snprintf(out, cap, "%s", name);
        return file_readable(out) ? 0 : -1;
    }

    const char *env = getenv("CPULSE_KERNELS");
    if (env && env[0]) {
        snprintf(out, cap, "%s/%s", env, name);
        if (file_readable(out)) return 0;
    }

    char exe_dir[1024];
    exe_dir[0] = '\0';
#if defined(__CYGWIN__)
    {
        char link[1024];
        ssize_t n = readlink("/proc/self/exe", link, sizeof link - 1);
        if (n > 0) {
            link[n] = '\0';
            snprintf(exe_dir, sizeof exe_dir, "%s", link);
            dirname_inplace(exe_dir);
        }
    }
#elif defined(_WIN32)
    {
        char mod[MAX_PATH];
        DWORD n = GetModuleFileNameA(NULL, mod, MAX_PATH);
        if (n > 0 && n < MAX_PATH) {
            snprintf(exe_dir, sizeof exe_dir, "%s", mod);
            dirname_inplace(exe_dir);
        }
    }
#endif
    if (exe_dir[0]) {
        const char *leaf = path_basename(exe_dir);
        if (strcmp(leaf, "debug") == 0 || strcmp(leaf, "release") == 0) {
            char repo[1024];
            snprintf(repo, sizeof repo, "%s", exe_dir);
            dirname_inplace(repo); /* build */
            dirname_inplace(repo); /* repo */
            snprintf(out, cap, "%s/kernels/%s", repo, name);
            if (file_readable(out)) return 0;
        }
        snprintf(out, cap, "%s/kernels/%s", exe_dir, name);
        if (file_readable(out)) return 0;
    }

    char cwd[1024];
    if (getcwd(cwd, sizeof cwd)) {
        snprintf(out, cap, "%s/kernels/%s", cwd, name);
        if (file_readable(out)) return 0;
        snprintf(out, cap, "%s/%s", cwd, name);
        if (file_readable(out)) return 0;
    }

    snprintf(out, cap, "kernels/%s", name);
    return file_readable(out) ? 0 : -1;
}

int cp_gpu_rt_compile_file(const char *path, cp_gpu_module_t *out_mod) {
    if (!s_ready || !path || !out_mod) return -1;
    *out_mod = NULL;

    FILE *fp = fopen(path, "rb");
    if (!fp) {
        gpu_log("gpu_rt: cannot open kernel source '%s'\n", path);
        return -1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    long sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) {
        fclose(fp);
        return -1;
    }
    size_t nread = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (nread != (size_t)sz) {
        free(buf);
        gpu_log("gpu_rt: short read on '%s'\n", path);
        return -1;
    }
    buf[sz] = '\0';

    int rc = cp_gpu_rt_compile(buf, path_basename(path), out_mod);
    free(buf);
    return rc;
}

int cp_gpu_rt_compile_kernel(const char *name, cp_gpu_module_t *out_mod) {
    char path[1024];
    if (resolve_kernel_path(name, path, sizeof path) != 0) {
        gpu_log("gpu_rt: kernel source '%s' not found "
                "(set CPULSE_KERNELS or keep kernels/ next to repo root)\n",
                name ? name : "?");
        return -1;
    }
    gpu_log("gpu_rt: kernel source %s\n", path);
    return cp_gpu_rt_compile_file(path, out_mod);
}

void cp_gpu_rt_module_unload(cp_gpu_module_t mod) {
    if (mod && p_cuModuleUnload) p_cuModuleUnload((CUmodule)mod);
}

int cp_gpu_rt_get_function(cp_gpu_module_t mod, const char *fn_name,
                           cp_gpu_fn_t *out_fn) {
    if (!s_ready || !mod || !fn_name || !out_fn) return -1;
    CUfunction fn = NULL;
    if (p_cuModuleGetFunction(&fn, (CUmodule)mod, fn_name) != CUDA_SUCCESS) {
        fprintf(stderr, "gpu_rt: kernel '%s' missing from module\n", fn_name);
        return -1;
    }
    *out_fn = (cp_gpu_fn_t)fn;
    return 0;
}

int cp_gpu_rt_alloc(cp_dptr_t *d, size_t bytes) {
    if (!s_ready || !d) return -1;
    CUdeviceptr p = 0;
    if (p_cuMemAlloc_v2(&p, bytes) != CUDA_SUCCESS) {
        fprintf(stderr, "gpu_rt: cuMemAlloc(%zu) failed\n", bytes);
        return -1;
    }
    *d = (cp_dptr_t)p;
    return 0;
}

void cp_gpu_rt_free(cp_dptr_t d) {
    if (d && p_cuMemFree_v2) p_cuMemFree_v2((CUdeviceptr)d);
}

int cp_gpu_rt_upload(cp_dptr_t d, const void *src, size_t bytes) {
    if (!s_ready) return -1;
    if (p_cuMemcpyHtoD_v2((CUdeviceptr)d, src, bytes) != CUDA_SUCCESS) {
        fprintf(stderr, "gpu_rt: HtoD %zu bytes failed\n", bytes);
        return -1;
    }
    return 0;
}

int cp_gpu_rt_download(void *dst, cp_dptr_t d, size_t bytes) {
    if (!s_ready) return -1;
    if (p_cuMemcpyDtoH_v2(dst, (CUdeviceptr)d, bytes) != CUDA_SUCCESS) {
        fprintf(stderr, "gpu_rt: DtoH %zu bytes failed\n", bytes);
        return -1;
    }
    return 0;
}

int cp_gpu_rt_copy_d2d(cp_dptr_t dst, cp_dptr_t src, size_t bytes) {
    if (!s_ready) return -1;
    if (p_cuMemcpyDtoD_v2((CUdeviceptr)dst, (CUdeviceptr)src, bytes)
            != CUDA_SUCCESS) {
        fprintf(stderr, "gpu_rt: DtoD %zu bytes failed\n", bytes);
        return -1;
    }
    return 0;
}

int cp_gpu_rt_upload_new(cp_dptr_t *d, const void *src, size_t bytes) {
    if (cp_gpu_rt_alloc(d, bytes) != 0) return -1;
    if (cp_gpu_rt_upload(*d, src, bytes) != 0) {
        cp_gpu_rt_free(*d);
        *d = 0;
        return -1;
    }
    return 0;
}

int cp_gpu_rt_launch(cp_gpu_fn_t fn, unsigned grid, unsigned block,
                     void **args) {
    if (!s_ready || !fn) return -1;
    if (p_cuLaunchKernel((CUfunction)fn, grid, 1, 1, block, 1, 1, 0, NULL, args,
                         NULL) != CUDA_SUCCESS) {
        fprintf(stderr, "gpu_rt: kernel launch failed\n");
        return -1;
    }
    return 0;
}

int cp_gpu_rt_sync(void) {
    if (!s_ready) return -1;
    if (p_cuCtxSynchronize() != CUDA_SUCCESS) {
        fprintf(stderr, "gpu_rt: synchronize failed\n");
        return -1;
    }
    return 0;
}
