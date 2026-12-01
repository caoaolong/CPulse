/*
 * profile.c - JSONL per-token stage timings (see profile.h)
 */

#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#include "profile.h"
#include "cJSON.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#include <windows.h>
#endif

#if defined(_WIN32) && !defined(__CYGWIN__)
#include <direct.h>
#define CP_MKDIR(path) _mkdir(path)
#else
#define CP_MKDIR(path) mkdir((path), 0755)
#endif

#define CP_PROFILE_MAX_LAYERS 128
#define CP_PROFILE_MAX_STAGES 32

typedef struct {
    char   name[32];
    double ms;
} cp_prof_kv_t;

typedef struct {
    cp_prof_kv_t kv[CP_PROFILE_MAX_STAGES];
    int          n;
} cp_prof_layer_t;

static FILE           *s_fp;
static int             s_on;
static int             s_armed;
static char            s_template[1024]; /* "" => auto under profiles/ */
static unsigned        s_seq;
static char            s_path[1024];
static size_t          s_pos;
static uint32_t        s_tok;
static char            s_device[16];
static double          s_t0;
static cp_prof_kv_t    s_top[CP_PROFILE_MAX_STAGES];
static int             s_ntop;
static cp_prof_layer_t s_layers[CP_PROFILE_MAX_LAYERS];
static int             s_nlayers;

double cp_profile_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

const char *cp_profile_path(void) {
    return s_on ? s_path : NULL;
}

static int ensure_dir(const char *dir) {
    struct stat st;
    if (stat(dir, &st) == 0) {
        if (S_ISDIR(st.st_mode)) return 0;
        fprintf(stderr, "profile: '%s' exists but is not a directory\n", dir);
        return -1;
    }
    if (CP_MKDIR(dir) != 0) {
        fprintf(stderr, "profile: cannot mkdir '%s'\n", dir);
        return -1;
    }
    return 0;
}

static void trim_slash(char *p) {
    size_t n = strlen(p);
    while (n > 1 && (p[n - 1] == '/' || p[n - 1] == '\\')) {
        p[--n] = '\0';
    }
}

static void dirname_inplace(char *p) {
    trim_slash(p);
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

static void path_leaf(const char *path, char *leaf, size_t leaf_cap) {
    const char *sl = strrchr(path, '/');
    const char *bs = strrchr(path, '\\');
    const char *s = sl;
    if (bs && (!s || bs > s)) s = bs;
    if (s && s[1])
        snprintf(leaf, leaf_cap, "%s", s + 1);
    else
        snprintf(leaf, leaf_cap, "%s", path ? path : "");
}

/* Prefer <repo>/profiles when exe lives under build/debug|release.
 * Never embed ".." in the final path — mkdir/fopen do not resolve it. */
static int resolve_profiles_dir(char *out, size_t cap) {
    const char *env = getenv("CPULSE_PROFILES");
    if (env && env[0]) {
        snprintf(out, cap, "%s", env);
        return ensure_dir(out);
    }

    char exe_dir[1024];
    exe_dir[0] = '\0';
#if defined(__CYGWIN__)
    {
        /* POSIX path: /cygdrive/d/CPulse/build/debug/cpulse.exe */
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
        char leaf[64];
        path_leaf(exe_dir, leaf, sizeof leaf);
        if (strcmp(leaf, "debug") == 0 || strcmp(leaf, "release") == 0) {
            char repo[1024];
            snprintf(repo, sizeof repo, "%s", exe_dir);
            dirname_inplace(repo); /* .../build */
            dirname_inplace(repo); /* .../<repo> */
            snprintf(out, cap, "%s/%s", repo, CP_PROFILE_DIR);
            if (ensure_dir(out) == 0) return 0;
        }
    }

    char cwd[1024];
    if (!getcwd(cwd, sizeof cwd)) {
        fprintf(stderr, "profile: getcwd failed\n");
        return -1;
    }
    trim_slash(cwd);

    {
        char leaf[64];
        path_leaf(cwd, leaf, sizeof leaf);
        if (strcmp(leaf, "debug") == 0 || strcmp(leaf, "release") == 0) {
            char repo[1024];
            snprintf(repo, sizeof repo, "%s", cwd);
            dirname_inplace(repo);
            dirname_inplace(repo);
            snprintf(out, cap, "%s/%s", repo, CP_PROFILE_DIR);
            return ensure_dir(out);
        }
    }

    snprintf(out, cap, "%s/%s", cwd, CP_PROFILE_DIR);
    return ensure_dir(out);
}

static int make_abs_path(const char *path, char *out, size_t cap) {
    if (!path || !path[0]) return -1;
    if (path[0] == '/' || path[0] == '\\') {
        snprintf(out, cap, "%s", path);
        return 0;
    }
    /* Windows drive letter */
    if (((path[0] >= 'A' && path[0] <= 'Z') ||
         (path[0] >= 'a' && path[0] <= 'z')) &&
        path[1] == ':') {
        snprintf(out, cap, "%s", path);
        return 0;
    }
    char cwd[1024];
    if (!getcwd(cwd, sizeof cwd)) return -1;
    trim_slash(cwd);
    snprintf(out, cap, "%s/%s", cwd, path);
    return 0;
}

static int format_stamp(char *stamp, size_t cap) {
    time_t now = time(NULL);
    struct tm tmv;
#if defined(_WIN32) && !defined(__CYGWIN__)
    localtime_s(&tmv, &now);
#else
    localtime_r(&now, &tmv);
#endif
    return strftime(stamp, cap, "%Y%m%d-%H%M%S", &tmv) == 0 ? -1 : 0;
}

static int build_auto_path(char *out, size_t cap) {
    char dir[1024];
    if (resolve_profiles_dir(dir, sizeof dir) != 0) return -1;
    char stamp[32];
    if (format_stamp(stamp, sizeof stamp) != 0) return -1;
    unsigned seq = ++s_seq;
    snprintf(out, cap, "%s/%s-%03u-verbose.jsonl", dir, stamp, seq);
    return 0;
}

/* foo.jsonl -> foo-YYYYMMDD-HHMMSS-NNN.jsonl ; foo -> foo-... */
static int build_unique_from_template(const char *tmpl, char *out, size_t cap) {
    char stamp[32];
    if (format_stamp(stamp, sizeof stamp) != 0) return -1;
    unsigned seq = ++s_seq;

    char abs[1024];
    const char *use = tmpl;
    if (make_abs_path(tmpl, abs, sizeof abs) == 0) use = abs;

    const char *slash = strrchr(use, '/');
    const char *bslash = strrchr(use, '\\');
    const char *base = use;
    if (slash && slash + 1 > base) base = slash + 1;
    if (bslash && bslash + 1 > base) base = bslash + 1;

    char dir[1024];
    snprintf(dir, sizeof dir, "%s", use);
    dirname_inplace(dir);

    const char *dot = strrchr(base, '.');
    if (dot && dot != base) {
        char stem[512];
        size_t stem_n = (size_t)(dot - base);
        if (stem_n >= sizeof stem) stem_n = sizeof stem - 1;
        memcpy(stem, base, stem_n);
        stem[stem_n] = '\0';
        snprintf(out, cap, "%s/%s-%s-%03u%s", dir, stem, stamp, seq, dot);
    } else {
        snprintf(out, cap, "%s/%s-%s-%03u.jsonl", dir, base, stamp, seq);
    }
    return 0;
}

int cp_profile_open(const char *path) {
    cp_profile_close();
    if (!path) return 0;

    char auto_path[1024];
    char abs_path[1024];
    const char *use = path;
    if (path[0] == '\0') {
        if (build_auto_path(auto_path, sizeof auto_path) != 0) {
            printf("profile: failed to build auto path under %s/\n",
                   CP_PROFILE_DIR);
            fflush(stdout);
            return -1;
        }
        use = auto_path;
    } else if (make_abs_path(path, abs_path, sizeof abs_path) == 0) {
        use = abs_path;
    }

    s_fp = fopen(use, "w");
    if (!s_fp) {
        fprintf(stderr, "profile: cannot open '%s'\n", use);
        printf("profile: cannot open '%s'\n", use);
        fflush(stdout);
        return -1;
    }
    snprintf(s_path, sizeof s_path, "%s", use);
    s_on = 1;
    {
        char cwd[1024];
        if (getcwd(cwd, sizeof cwd))
            printf("profile: cwd=%s\n", cwd);
    }
    printf("profile: writing JSONL to %s\n", s_path);
    fflush(stdout);
    return 0;
}

void cp_profile_configure(const char *path) {
    cp_profile_close();
    if (!path) {
        s_armed = 0;
        s_template[0] = '\0';
        return;
    }
    s_armed = 1;
    snprintf(s_template, sizeof s_template, "%s", path);
}

int cp_profile_run_begin(void) {
    if (!s_armed) return 0;

    char path[1024];
    if (s_template[0] == '\0') {
        if (build_auto_path(path, sizeof path) != 0) {
            printf("profile: failed to build auto path under %s/\n",
                   CP_PROFILE_DIR);
            fflush(stdout);
            return -1;
        }
    } else if (build_unique_from_template(s_template, path, sizeof path) != 0) {
        printf("profile: failed to build unique path from template\n");
        fflush(stdout);
        return -1;
    }
    return cp_profile_open(path);
}

void cp_profile_run_end(void) {
    if (!s_on) return;
    printf("profile: closed %s\n", s_path);
    fflush(stdout);
    cp_profile_close();
}

void cp_profile_close(void) {
    if (s_fp) {
        fclose(s_fp);
        s_fp = NULL;
    }
    s_on = 0;
    s_path[0] = '\0';
    s_ntop = 0;
    s_nlayers = 0;
}

int cp_profile_on(void) {
    return s_on;
}

void cp_profile_step_begin(size_t pos, uint32_t tok, const char *device,
                           int n_layers) {
    if (!s_on) return;
    s_pos = pos;
    s_tok = tok;
    snprintf(s_device, sizeof s_device, "%s", device ? device : "?");
    s_t0 = cp_profile_now_ms();
    s_ntop = 0;
    s_nlayers = n_layers;
    if (s_nlayers > CP_PROFILE_MAX_LAYERS) s_nlayers = CP_PROFILE_MAX_LAYERS;
    if (s_nlayers < 0) s_nlayers = 0;
    for (int i = 0; i < s_nlayers; i++) s_layers[i].n = 0;
}

static void add_kv(cp_prof_kv_t *arr, int *n, const char *stage, double ms) {
    if (!stage || *n >= CP_PROFILE_MAX_STAGES) return;
    for (int i = 0; i < *n; i++) {
        if (strcmp(arr[i].name, stage) == 0) {
            arr[i].ms += ms;
            return;
        }
    }
    snprintf(arr[*n].name, sizeof arr[*n].name, "%s", stage);
    arr[*n].ms = ms;
    (*n)++;
}

void cp_profile_add(const char *stage, double ms) {
    if (!s_on) return;
    add_kv(s_top, &s_ntop, stage, ms);
}

void cp_profile_layer_add(int layer, const char *stage, double ms) {
    if (!s_on || layer < 0 || layer >= s_nlayers) return;
    add_kv(s_layers[layer].kv, &s_layers[layer].n, stage, ms);
}

void cp_profile_step_end(void) {
    if (!s_on || !s_fp) return;

    double total = cp_profile_now_ms() - s_t0;
    cJSON *root = cJSON_CreateObject();
    cJSON *stages = cJSON_CreateObject();
    cJSON *layers = cJSON_CreateArray();
    if (!root || !stages || !layers) {
        cJSON_Delete(root);
        cJSON_Delete(stages);
        cJSON_Delete(layers);
        return;
    }

    cJSON_AddNumberToObject(root, "pos", (double)s_pos);
    cJSON_AddNumberToObject(root, "tok", (double)s_tok);
    cJSON_AddStringToObject(root, "device", s_device);
    cJSON_AddNumberToObject(root, "total_ms", total);

    for (int i = 0; i < s_ntop; i++)
        cJSON_AddNumberToObject(stages, s_top[i].name, s_top[i].ms);

    for (int L = 0; L < s_nlayers; L++) {
        cJSON *lo = cJSON_CreateObject();
        if (!lo) continue;
        cJSON_AddNumberToObject(lo, "L", L);
        for (int i = 0; i < s_layers[L].n; i++)
            cJSON_AddNumberToObject(lo, s_layers[L].kv[i].name,
                                    s_layers[L].kv[i].ms);
        cJSON_AddItemToArray(layers, lo);
    }
    cJSON_AddItemToObject(stages, "layers", layers);
    cJSON_AddItemToObject(root, "stages", stages);

    char *line = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    if (line) {
        fprintf(s_fp, "%s\n", line);
        fflush(s_fp);
        free(line);
    }
    s_ntop = 0;
    s_nlayers = 0;
}
