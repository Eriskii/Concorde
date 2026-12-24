#include <stdarg.h>

static int calls;
__attribute__((constructor)) static void start(void) { calls = 100; }

int c_sum(int n, ...) {
    va_list l;
    va_start(l, n);
    int sum = 0;
    while (n--) sum += va_arg(l, int);
    va_end(l);
    calls++;
    return sum;
}
int c_calls(void) { return calls; }
long c_apply(long (*f)(long, void *), void *with) { return f(20, with) + f(1, with); }
