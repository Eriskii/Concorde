use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
struct Vertex {
    pos: [f32; 3],
    id: u32,
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, bytemuck::TransparentWrapper)]
struct Meters(f64);

fn main() {
    let v = [Vertex { pos: [1.0, 2.0, 3.0], id: 7 }, Vertex { pos: [0.5, -1.0, 0.0], id: 8 }];
    let bytes: &[u8] = bytemuck::cast_slice(&v);
    println!("{} {:?}", bytes.len(), &bytes[..8]);
    let back: &[Vertex] = bytemuck::cast_slice(bytes);
    println!("{:?}", back[1]);
    let z: Vertex = Zeroable::zeroed();
    println!("{:?}", z);
    let words: [u32; 4] = bytemuck::cast([1u8; 16]);
    println!("{:x?}", words);
    println!("{:?}", bytemuck::try_cast_slice::<u8, u32>(&[1, 2, 3]));
    let m: &Meters = bytemuck::TransparentWrapper::wrap_ref(&2.5f64);
    println!("{:?}", m);
    let x: u64 = bytemuck::pod_read_unaligned(&bytes[1..9]);
    println!("{x:#x}");
}
