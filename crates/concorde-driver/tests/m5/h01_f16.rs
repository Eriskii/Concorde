// f16: literals, arithmetic (through f32, correctly rounded), comparisons, negation, casts to and from integers,
// f32 and f64 (one rounding), and printing.
#![feature(f16)]

fn show(name: &str, x: f16) {
    println!("{name}: {:04x} {} {:?}", x.to_bits(), x, x);
}

fn main() {
    let xs: [f16; 8] = [0.1, 1.0, -2.5, 65504.0, 6.1e-5, 3.14159, -0.0, 1000.75];
    for (i, &a) in xs.iter().enumerate() {
        let b = xs[(i + 3) % 8];
        show("a", a);
        show("a+b", a + b);
        show("a-b", a - b);
        show("a*b", a * b);
        if b != 0.0 {
            show("a/b", a / b);
            show("a%b", a % b);
        }
        show("-a", -a);
        println!("a<b {} a==b {} a>=b {}", a < b, a == b, a >= b);
        println!("as f32 {} as f64 {} as i32 {} as u8 {}", a as f32, a as f64, a as i32, a as u8);
    }
    for v in [0i64, 1, -1, 2049, 65519, 65520, 1 << 40, -70000] {
        show("int", v as f16);
    }
    for v in [1.0009765625f64, 1.00048828125000001, 0.333333333, 1e-7, 7e-8, 3e-8, 1e10, f64::NAN] {
        show("f64", v as f16);
    }
    for v in [1.00048828125f32, 1.00048835f32, 65519.99f32, -1e-6f32] {
        show("f32", v as f16);
    }
    let mut acc: f16 = 0.0;
    for i in 0..100 {
        acc += (i as f16) * 0.125;
    }
    show("acc", acc);
}
