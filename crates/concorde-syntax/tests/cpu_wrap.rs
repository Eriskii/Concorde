//! The CPU parser's output must be wrappable as Metal buffers without a copy (`newBufferWithBytesNoCopy`: a
//! page-aligned address and a whole number of pages), and a Metal device is only created here, after the parse.

mod cpu_support;

use concorde_syntax::cpu::{CpuOptions, CpuParser, PageBuf, Pool, page_size};
use concorde_syntax::grammar;
use cpu_support::{Gpu, core_alloc_std};
use objc2_metal::{MTLBuffer, MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions};
use std::ptr::NonNull;

fn wrap<T: Copy>(device: &objc2::runtime::ProtocolObject<dyn MTLDevice>, buf: PageBuf<T>, what: &str) {
    let base = buf.as_ptr() as usize;
    let (ptr, map_len, len) = buf.into_raw_parts();
    assert_eq!(ptr.as_ptr() as usize % page_size(), 0, "{what}: not page aligned");
    assert_eq!(map_len % page_size(), 0, "{what}: mapping is not whole pages");
    assert!(len * std::mem::size_of::<T>() <= map_len);
    // SAFETY: the region is a live page-aligned mapping of `map_len` bytes; it is leaked (the test process exits).
    let metal = unsafe {
        device.newBufferWithBytesNoCopy_length_options_deallocator(
            NonNull::new(ptr.as_ptr().cast()).unwrap(),
            map_len,
            MTLResourceOptions::StorageModeShared,
            None,
        )
    };
    let metal = metal.unwrap_or_else(|| panic!("{what}: Metal refused to wrap {map_len} bytes"));
    assert_eq!(metal.contents().as_ptr() as usize, base, "{what}: Metal copied the data");
    assert!(metal.length() >= map_len);
}

#[test]
fn outputs_wrap_as_metal_buffers_without_a_copy() {
    // Lex with the GPU lexer (this creates the device), then parse on the CPU, then wrap with the same device: the
    // parse itself needs no device, which `cpu_bench` demonstrates by never creating one.
    let gpu = Gpu::new();
    let paths: Vec<_> = core_alloc_std().into_iter().take(250).collect();
    let host = gpu.lex_paths(&paths);
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(4);
    let out = parser.parse(&pool, &host.tokens(), &CpuOptions::exact()).unwrap();
    assert!(out.errors.is_empty());
    let device = MTLCreateSystemDefaultDevice().expect("a Metal device");
    let (t, a, b) = (out.trees, out.ast, out.bodies);
    let positions = out.positions;
    wrap(&device, t.class, "class");
    wrap(&device, t.tree_match, "tree_match");
    wrap(&device, t.file_tok, "file_tok");
    wrap(&device, t.file_err, "file_err");
    for (buf, name) in [(a.head, "head"), (a.parent, "parent"), (a.size, "size"), (a.tok_lo, "tok_lo")] {
        wrap(&device, buf, name);
    }
    wrap(&device, a.tok_hi, "tok_hi");
    wrap(&device, a.payload, "payload");
    wrap(&device, b.nodes, "body nodes");
    wrap(&device, b.units, "body units");
    wrap(&device, a.rec, "record column");
    wrap(&device, positions.s, "positions");
}

#[test]
fn prefaulted_parse_is_identical() {
    let gpu = Gpu::new();
    let paths: Vec<_> = core_alloc_std().into_iter().take(120).collect();
    let host = gpu.lex_paths(&paths);
    let g = gpu.parse(&host, None);
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(4);
    let opts = CpuOptions::exact();
    parser.prefault(&pool, host.n(), host.n_files(), &opts).unwrap();
    let out = parser.parse(&pool, &host.tokens(), &opts).unwrap();
    cpu_support::compare(&g, &out, true).unwrap();
}
