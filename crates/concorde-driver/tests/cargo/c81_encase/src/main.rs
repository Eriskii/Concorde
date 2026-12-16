use encase::{ShaderType, StorageBuffer, UniformBuffer};

#[derive(Debug, PartialEq, ShaderType)]
struct Light {
    pos: [f32; 4],
    color: [f32; 4],
    intensity: f32,
    enabled: u32,
}

#[derive(Debug, PartialEq, ShaderType)]
struct SceneUniform {
    count: u32,
    exposure: f32,
    lights: [Light; 2],
}

#[derive(Debug, PartialEq, ShaderType)]
struct ParticleBuf {
    header: u32,
    #[shader(size(runtime))]
    values: Vec<u32>,
}

fn main() {
    let scene = SceneUniform {
        count: 2,
        exposure: 1.25,
        lights: [
            Light { pos: [1.0, 2.0, 3.0, 1.0], color: [1.0, 0.5, 0.25, 1.0], intensity: 10.0, enabled: 1 },
            Light { pos: [-4.0, 5.0, 6.0, 1.0], color: [0.25, 0.75, 1.0, 1.0], intensity: 4.5, enabled: 0 },
        ],
    };
    let mut ubuf = UniformBuffer::new(Vec::new());
    ubuf.write(&scene).expect("uniform write");
    let raw = ubuf.into_inner();
    let mut out = SceneUniform {
        count: 0,
        exposure: 0.0,
        lights: [
            Light { pos: [0.0; 4], color: [0.0; 4], intensity: 0.0, enabled: 0 },
            Light { pos: [0.0; 4], color: [0.0; 4], intensity: 0.0, enabled: 0 },
        ],
    };
    UniformBuffer::new(&raw).read(&mut out).expect("uniform read");
    assert_eq!(scene, out);

    let pbuf = ParticleBuf { header: 99, values: vec![10, 20, 30, 40, 50] };
    let mut sbuf = StorageBuffer::new(Vec::new());
    sbuf.write(&pbuf).expect("storage write");
    let sraw = sbuf.into_inner();
    let mut pout = ParticleBuf { header: 0, values: Vec::new() };
    StorageBuffer::new(&sraw).read(&mut pout).expect("storage read");
    assert_eq!(pbuf, pout);
    println!("uniform_len={} storage_len={} hdr={} vals={:?}", raw.len(), sraw.len(), pout.header, pout.values);
}
