// Aggregates by value in C calls, as Apple's arm64 C convention passes them (`concorde-lower` `cabi.rs`): a struct of
// at most 16 bytes in one or two general registers (`div_t`, `lldiv_t`), a homogeneous float aggregate in SIMD&FP
// registers (`double _Complex` as a `repr(C)` pair of `f64`s, both ways), a zero-sized one not at all. A C call with
// an aggregate argument or result failed to build.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DivT {
    quot: i32,
    rem: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct LlDivT {
    quot: i64,
    rem: i64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Complex {
    re: f64,
    im: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ComplexF([f32; 2]);

unsafe extern "C" {
    fn div(a: i32, b: i32) -> DivT;
    fn lldiv(a: i64, b: i64) -> LlDivT;
    fn cabs(z: Complex) -> f64;
    fn csqrt(z: Complex) -> Complex;
    fn conj(z: Complex) -> Complex;
    fn cabsf(z: ComplexF) -> f32;
    fn cpow(a: Complex, b: Complex) -> Complex;
}

fn main() {
    unsafe {
        println!("{:?} {:?}", div(-17, 5), lldiv(1 << 40, 7));
        let z = Complex { re: 3.0, im: -4.0 };
        println!("{} {:?} {:?}", cabs(z), csqrt(z), conj(z));
        println!("{} {:?}", cabsf(ComplexF([6.0, 8.0])), cpow(Complex { re: 0.0, im: 1.0 }, Complex { re: 2.0, im: 0.0 }));
    }
}
