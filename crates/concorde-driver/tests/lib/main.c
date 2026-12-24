// Calls library.rs (optcheck's set `lib`): linked with it, or with -DLOAD opening the shared library it is given.
typedef unsigned u32;
typedef unsigned long u64;
int printf(const char *, ...);
int fflush(void *);
void *dlopen(const char *, int);
void *dlsym(void *, const char *);
char *dlerror(void);

extern const u32 LIB_VERSION;
u64 lib_sum(const u32 *, u64);
u32 lib_calls(void);
u64 lib_count(u64);
int lib_try(int);
u32 lib_threads(u32);

#ifdef LOAD
#define GET(name) __typeof__(&name) p_##name = dlsym(lib, #name)
#else
#define GET(name) __typeof__(&name) p_##name = &name
#endif

int main(int argc, char **argv) {
#ifdef LOAD
    void *lib = dlopen(argv[1], 2);
    if (!lib) {
        printf("dlopen: %s\n", dlerror());
        return 1;
    }
#endif
    GET(LIB_VERSION);
    GET(lib_sum);
    GET(lib_calls);
    GET(lib_count);
    GET(lib_try);
    GET(lib_threads);
    u32 v[1000];
    for (u32 i = 0; i < 1000; i++)
        v[i] = i;
    u64 all = p_lib_sum(v, 1000), ten = p_lib_sum(v, 10);
    printf("sums %lu %lu, calls %u, version %u\n", all, ten, p_lib_calls(), *p_LIB_VERSION);
    u64 a = p_lib_count(3), b = p_lib_count(4), c = p_lib_count(3);
    printf("counts %lu %lu %lu\n", a, b, c);
    fflush(0);
    int x = p_lib_try(21), y = p_lib_try(-1);
    printf("tries %d %d\n", x, y);
    // Threads have counters of their own.
    u32 t = p_lib_threads(5);
    printf("threads %u, calls %u, count %lu\n", t, p_lib_calls(), p_lib_count(1));
    return 0;
}
