//! The Neural Engine's programs against the CPU: a 1x1 convolution of small integers and a boolean closure. Each call
//! is a fixed program (no loops on the engine).

use concorde_hw::ane::{Ane, Program, blob_f16, f16_of, f32_of, mil_head, mil_tail};
use concorde_hw::util::Rng;

fn to_f16(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f16_of(x).to_le_bytes()).collect()
}

fn from_f16(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<2>().0.iter().map(|c| f32_of(u16::from_le_bytes(*c))).collect()
}

#[test]
fn closure_equals_twin() {
    let ane = Ane::open().expect("engine");
    let (n, k) = (64usize, 6usize);
    let ty = format!("tensor<fp16, [1, 1, {n}, {n}]>");
    let mut body = String::new();
    body += "        bool tx = const()[name = string(\"tx\"), val = bool(false)];\n";
    body += "        bool ty = const()[name = string(\"ty\"), val = bool(false)];\n";
    body += "        fp16 lo = const()[name = string(\"lo\"), val = fp16(0.0)];\n";
    body += "        fp16 hi = const()[name = string(\"hi\"), val = fp16(1.0)];\n";
    let mut cur = "x".to_string();
    for i in 0..k {
        body += &format!(
            "        {ty} p{i} = matmul(transpose_x = tx, transpose_y = ty, x = {cur}, y = {cur})[name = string(\"p{i}\")];\n"
        );
        body += &format!("        {ty} r{i} = clip(x = p{i}, alpha = lo, beta = hi)[name = string(\"r{i}\")];\n");
        cur = format!("r{i}");
    }
    let mil = format!("{}{}{}", mil_head(&format!("{ty} x")), body, mil_tail(&cur));
    let p = Program::compile(&ane, &mil, &[], &[n * n * 2], &[n * n * 2]).expect("compile");
    let mut rng = Rng(4);
    let mut m = vec![0u8; n * n];
    for i in 0..n {
        m[i * n + i] = 1;
        m[i * n + (i + 1) % n] = (rng.below(4) != 0) as u8;
        m[i * n + rng.below(n as u64) as usize] = (rng.below(5) == 0) as u8;
    }
    p.inputs[0].write(&to_f16(&m.iter().map(|&x| x as f32).collect::<Vec<_>>()));
    p.eval().expect("eval");
    let mut out = vec![0u8; n * n * 2];
    p.outputs[0].read(&mut out);
    let got: Vec<u8> = from_f16(&out).iter().map(|&v| (v != 0.0) as u8).collect();
    assert_eq!(got, concorde_hw::cfg::square_bytes(&m, n, k));
}

#[test]
fn conv_equals_twin() {
    let ane = Ane::open().expect("engine");
    let (c, s) = (16usize, 32usize);
    let mut rng = Rng(5);
    let w: Vec<f32> = (0..c * c).map(|_| rng.below(5) as f32 - 2.0).collect();
    let x: Vec<f32> = (0..c * s).map(|_| rng.below(9) as f32 - 4.0).collect();
    let body = format!(
        "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n\
         \x20       tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n\
         \x20       tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n\
         \x20       tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n\
         \x20       int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n\
         \x20       tensor<fp16, [{c}, {c}, 1, 1]> W = const()[name = string(\"W\"), val = tensor<fp16, [{c}, {c}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(64)))];\n\
         \x20       tensor<fp16, [1, {c}, 1, {s}]> y = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = x)[name = string(\"conv\")];\n"
    );
    let mil = format!("{}{}{}", mil_head(&format!("tensor<fp16, [1, {c}, 1, {s}]> x")), body, mil_tail("y"));
    let wb = blob_f16(&w.iter().map(|&v| f16_of(v)).collect::<Vec<_>>());
    let p = Program::compile(&ane, &mil, &[("weights/weight.bin", wb)], &[c * s * 2], &[c * s * 2]).expect("compile");
    p.inputs[0].write(&to_f16(&x));
    p.eval().expect("eval");
    let mut out = vec![0u8; c * s * 2];
    p.outputs[0].read(&mut out);
    let y = from_f16(&out);
    for o in 0..c {
        for j in 0..s {
            let want: f32 = (0..c).map(|i| w[o * c + i] * x[i * s + j]).sum();
            assert_eq!(y[o * s + j], want, "output ({o}, {j})");
        }
    }
}
