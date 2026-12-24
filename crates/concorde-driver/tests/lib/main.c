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
void lib_loaded(void);
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef short i16;
u8 lib_u8(u8, u8);
i8 lib_i8(i8, i8);
u16 lib_u16(u16, u16);
i16 lib_i16(i16, i16);
long lib_each(u64 *, u32, i16 (*)(u64 *, u8, i8, u16, i16, _Bool));
long lib_many(u32, long (*)(u8, i8, u16, i16, u8, i8, u16, i16, u8, i8, u16, i16, double));

// The compiler counts on the caller having extended the small numbers: widened, wrong bits above them show.
static i16 each(u64 *ctx, u8 a, i8 b, u16 c, i16 d, _Bool e) {
    *ctx = *ctx * 31 + (u64)a + (u64)(long)b * 3 + (u64)c * 5 + (u64)(long)d * 7 + (e ? 11 : 0);
    return (i16)(a * b - d);
}
static long many(u8 a, i8 b, u16 c, i16 d, u8 e, i8 f, u16 g, i16 h, u8 i, i8 j, u16 k, i16 l, double m) {
    return (long)a + b * 2L + c * 3L + d * 4L + e * 5L + f * 6L + g * 7L + h * 8L + i * 9L + j * 10L + k * 11L + l * 12L
        + (long)(m * 2);
}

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
    GET(lib_loaded);
    p_lib_loaded();
    GET(lib_u8);
    GET(lib_i8);
    GET(lib_u16);
    GET(lib_i16);
    GET(lib_each);
    GET(lib_many);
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
    long small[] = {p_lib_u8(200, 100), p_lib_i8(100, 100), p_lib_u16(700, 700), p_lib_i16(-30000, 10000)};
    printf("small %ld %ld %ld %ld\n", small[0], small[1], small[2], small[3]);
    u64 ctx = 1;
    long sum = p_lib_each(&ctx, 1000, each);
    printf("called back %ld %lu\n", sum, ctx);
    printf("many %ld %ld\n", p_lib_many(0x12345, many), p_lib_many(0xFEDCBA, many));
    return 0;
}
