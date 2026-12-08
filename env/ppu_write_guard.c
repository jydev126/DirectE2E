#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int inside(const char *s, const char *root) {
    size_t n = strlen(root);
    return !strncmp(s, root, n) && (s[n] == '/' || s[n] == '\0');
}

static int allowed(int dirfd, const char *path) {
    char base[PATH_MAX], joined[PATH_MAX], resolved[PATH_MAX], parent[PATH_MAX];
    struct stat st;
    if (!path || !*path) return 0;
    if (path[0] == '/') {
        if (snprintf(joined, sizeof(joined), "%s", path) >= (int)sizeof(joined)) return 0;
    } else {
        if (dirfd == AT_FDCWD) {
            if (!getcwd(base, sizeof(base))) return 0;
        } else {
            char fdpath[64];
            snprintf(fdpath, sizeof(fdpath), "/proc/self/fd/%d", dirfd);
            ssize_t n = readlink(fdpath, base, sizeof(base)-1);
            if (n < 0) return 0;
            base[n] = 0;
        }
        if (snprintf(joined, sizeof(joined), "%s/%s", base, path) >= (int)sizeof(joined)) return 0;
    }
    if (!realpath(joined, resolved)) {
        snprintf(parent, sizeof(parent), "%s", joined);
        char *slash = strrchr(parent, '/');
        if (!slash) return 0;
        *slash = 0;
        if (!realpath(*parent ? parent : "/", resolved)) return 0;
    }
    if (inside(resolved, "/ada/yjy/DirectE2E") || inside(resolved, "/ada/yjy/ppu-sdk")) return 1;
    if (inside(resolved, "/dev") && !stat(resolved, &st) && S_ISCHR(st.st_mode)) return 1;
    dprintf(2, "PPU_WRITE_GUARD_DENIED %s\n", joined);
    errno = EACCES;
    return 0;
}

static int writing(int flags) { return (flags & O_ACCMODE) != O_RDONLY || (flags & (O_CREAT | O_TRUNC)); }

#define OPEN_IMPL(name) \
int name(const char *path, int flags, ...) { \
    static int (*fn)(const char *, int, ...) = NULL; mode_t mode = 0; \
    if (!fn) fn = dlsym(RTLD_NEXT, #name); \
    if (flags & O_CREAT) { va_list ap; va_start(ap, flags); mode = va_arg(ap, int); va_end(ap); } \
    if (writing(flags) && !allowed(AT_FDCWD, path)) return -1; \
    return fn(path, flags, mode); \
}
OPEN_IMPL(open)
OPEN_IMPL(open64)

#define OPENAT_IMPL(name) \
int name(int dirfd, const char *path, int flags, ...) { \
    static int (*fn)(int, const char *, int, ...) = NULL; mode_t mode = 0; \
    if (!fn) fn = dlsym(RTLD_NEXT, #name); \
    if (flags & O_CREAT) { va_list ap; va_start(ap, flags); mode = va_arg(ap, int); va_end(ap); } \
    if (writing(flags) && !allowed(dirfd, path)) return -1; \
    return fn(dirfd, path, flags, mode); \
}
OPENAT_IMPL(openat)
OPENAT_IMPL(openat64)

#define FOPEN_IMPL(name) \
FILE *name(const char *path, const char *mode) { \
    static FILE *(*fn)(const char *, const char *) = NULL; \
    if (!fn) fn = dlsym(RTLD_NEXT, #name); \
    if (strpbrk(mode, "wa+") && !allowed(AT_FDCWD, path)) return NULL; \
    return fn(path, mode); \
}
FOPEN_IMPL(fopen)
FOPEN_IMPL(fopen64)

int mkdir(const char *path, mode_t mode) {
    static int (*fn)(const char *, mode_t) = NULL;
    struct stat st;
    if (!fn) fn = dlsym(RTLD_NEXT, "mkdir");
    if (!stat(path, &st) && S_ISDIR(st.st_mode)) { errno = EEXIST; return -1; }
    if (!allowed(AT_FDCWD, path)) return -1;
    return fn(path, mode);
}

int mkdirat(int dirfd, const char *path, mode_t mode) {
    static int (*fn)(int, const char *, mode_t) = NULL;
    struct stat st;
    if (!fn) fn = dlsym(RTLD_NEXT, "mkdirat");
    if (!fstatat(dirfd, path, &st, 0) && S_ISDIR(st.st_mode)) { errno = EEXIST; return -1; }
    if (!allowed(dirfd, path)) return -1;
    return fn(dirfd, path, mode);
}
