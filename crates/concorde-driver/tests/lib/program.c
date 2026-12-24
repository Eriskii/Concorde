// The C part of program.rs: called by it, and calls it back.
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef short i16;
typedef unsigned long u64;

i8 rs_small(u8, i8, u16, i16);
u16 rs_u16(u16);
u64 rs_mix(u64, u64);
float rs_float(double, float);
u64 rs_nested(unsigned);
struct name { const char *text; u64 size; };
extern const struct name RS_NAMES[2];
extern u64 RS_TOTAL;

// Widened, the arguments and results of 8 and 16 bits show any wrong bit above them.
long c_small(u8 a, i8 b, u16 c, i16 d, _Bool e) {
    long back = rs_small(a, b, c, d), up = rs_u16(c);
    return (long)a + b * 1000L + c * 1000000L + d * 1000000000L + (e ? 1 : 0) + back * 7 + up * 3;
}
u8 c_u8(u8 a) { return a * 5 + 1; }
i8 c_i8(i8 a) { return a * 5 + 1; }
i16 c_i16(i16 a) { return a * 5 + 1; }

u64 c_keeps(u64 a, u64 b, u64 c, u64 d, u64 e, u64 f) {
    u64 r = 0;
    for (int i = 0; i < 5; i++) {
        r = r * 3 + rs_mix(a ^ r, b + i);
        a += c, b ^= d, c = c * 5 + e, d -= f, e = (e << 7) | (e >> 57), f += r;
    }
    return r ^ a ^ b ^ c ^ d ^ e ^ f;
}
double c_floats(double a, float b) { return rs_float(a, b) + rs_float(b, a) * 2.0 + a; }
double c_varargs(int n, ...) {
    __builtin_va_list l;
    __builtin_va_start(l, n);
    double sum = 0;
    for (int i = 0; i < n; i++) {
        double d = __builtin_va_arg(l, double);
        sum = sum * 1.5 + d - __builtin_va_arg(l, int);
    }
    __builtin_va_end(l);
    return sum;
}
int c_text(const char *s) {
    int n = 0;
    while (s[n]) n++;
    return n;
}
u64 c_nested(unsigned depth) { return rs_nested(depth) ^ depth; }
u64 c_total(u64 n) {
    u64 was = RS_TOTAL;
    RS_TOTAL += n + c_text(RS_NAMES[n % 2].text);
    return was;
}

// What runs before `main` and after it, in the order of the numbers; `order` keeps the first part, the rest prints.
long write(int, const void *, u64);
int atexit(void (*)(void));
static int order, n_args;
static void say(const char *s) { write(1, s, c_text(s)); }
__attribute__((constructor)) static void start(int argc) { order = order * 10 + 3, n_args = argc; }
__attribute__((constructor(300))) static void start_300(void) { order = order * 10 + 2; }
__attribute__((constructor(200))) static void start_200(void) { order = order * 10 + 1; }
__attribute__((destructor)) static void end(void) { say("C: end\n"); }
__attribute__((destructor(200))) static void end_200(void) { say("C: end, 200\n"); }
static void at_exit(void) { say("C: at exit\n"); }
// One call as such and one through a pointer.
static int (*volatile by_pointer)(void (*)(void)) = atexit;
int c_started(void) { return atexit(at_exit) + by_pointer(at_exit) + order * 10 + n_args; }

int c_aligned(void) { return ((u64)__builtin_frame_address(0) & 15) == 0; }
