#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Deny physical 0-3 before libc reaches their device nodes. No SDK changes. */
static int forbidden_name(const char *path) {
    const char *prefixes[] = {"/dev/alixpu_ppu", "/dev/diag-"};
    for (int i=0;i<2;i++) {
        size_t n=strlen(prefixes[i]);
        if (!strncmp(path,prefixes[i],n) && path[n]>='0' && path[n]<='3' && path[n+1]=='\0') return 1;
    }
    return 0;
}

int directe2e_forbidden_ppu(const char *path) {
    char resolved[PATH_MAX];
    if (!path) return 0;
    if (forbidden_name(path)) return 1;
    return realpath(path,resolved) && forbidden_name(resolved);
}

static int deny(int dirfd,const char *path) {
    char joined[PATH_MAX],base[PATH_MAX];
    if (!path) return 0;
    const char *test=path;
    if (path[0]!='/' && dirfd!=AT_FDCWD) {
        char fdpath[64]; snprintf(fdpath,sizeof(fdpath),"/proc/self/fd/%d",dirfd);
        ssize_t length=readlink(fdpath,base,sizeof(base)-1);
        if (length<0) return 0;
        base[length]=0;
        if (snprintf(joined,sizeof(joined),"%s/%s",base,path)>=(int)sizeof(joined)) { errno=EPERM; return 1; }
        test=joined;
    }
    if (!directe2e_forbidden_ppu(test)) return 0;
    dprintf(2,"DIRECTE2E_FORBIDDEN_PHYSICAL_PPU %s\n",test);
    errno=EPERM;
    return 1;
}

#define OPEN_WRAPPER(name) \
int name(const char *path,int flags,...) { \
    static int (*next)(const char *,int,...); mode_t mode=0; \
    if (deny(AT_FDCWD,path)) return -1; \
    if (!next) next=dlsym(RTLD_NEXT,#name); \
    if (flags&O_CREAT) { va_list args; va_start(args,flags); mode=va_arg(args,int); va_end(args); } \
    return next(path,flags,mode); \
}
OPEN_WRAPPER(open)
OPEN_WRAPPER(open64)

#define OPENAT_WRAPPER(name) \
int name(int fd,const char *path,int flags,...) { \
    static int (*next)(int,const char *,int,...); mode_t mode=0; \
    if (deny(fd,path)) return -1; \
    if (!next) next=dlsym(RTLD_NEXT,#name); \
    if (flags&O_CREAT) { va_list args; va_start(args,flags); mode=va_arg(args,int); va_end(args); } \
    return next(fd,path,flags,mode); \
}
OPENAT_WRAPPER(openat)
OPENAT_WRAPPER(openat64)

#define FOPEN_WRAPPER(name) \
FILE *name(const char *path,const char *mode) { \
    static FILE *(*next)(const char *,const char *); \
    if (deny(AT_FDCWD,path)) return NULL; \
    if (!next) next=dlsym(RTLD_NEXT,#name); \
    return next(path,mode); \
}
FOPEN_WRAPPER(fopen)
FOPEN_WRAPPER(fopen64)
