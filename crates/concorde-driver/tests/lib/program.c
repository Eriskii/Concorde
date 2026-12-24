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
int c_aligned(void) { return ((u64)__builtin_frame_address(0) & 15) == 0; }
