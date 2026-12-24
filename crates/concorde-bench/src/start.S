// Entry point of rustc's Linux builds in `perf`, in place of glibc's crt1.o (the test machines have no C toolchain).
// __libc_start_main(main, argc, argv, init = 0, fini = 0, rtld_fini, stack_end); glibc runs .init_array by itself.
.globl _start
_start:
#ifdef __aarch64__
    mov x29, xzr
    mov x30, xzr
    mov x5, x0
    ldr x1, [sp]
    add x2, sp, #8
    mov x6, sp
    adrp x0, main
    add x0, x0, :lo12:main
    mov x3, xzr
    mov x4, xzr
    bl __libc_start_main
    brk #0
#else
    xorl %ebp, %ebp
    movq %rdx, %r9
    popq %rsi
    movq %rsp, %rdx
    andq $-16, %rsp
    pushq %rax
    pushq %rsp
    xorl %r8d, %r8d
    xorl %ecx, %ecx
    leaq main(%rip), %rdi
    callq *__libc_start_main@GOTPCREL(%rip)
    hlt
#endif
