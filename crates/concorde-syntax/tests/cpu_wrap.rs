//! The CPU parser's output must be wrappable as Metal buffers without a copy (`MetalContext::wrap_pages`: a page-aligned
//! address and a whole number of pages); the parse itself needs no device.

mod cpu_support;

use concorde_gpu::MetalContext;
use concorde_syntax::cpu::{CpuOptions, CpuParser, PageBuf, Pool};
use concorde_syntax::grammar;
use cpu_support::{Gpu, core_alloc_std};

fn wrap<T: Copy + Send + 'static>(ctx: &MetalContext, buf: PageBuf<T>, what: &str) {
    let (ptr, len) = (buf.as_ptr(), buf.len());
    // SAFETY: a page-aligned mapping (`wrap_pages` checks the address) of whole pages, kept alive by `buf`, which the
    // Metal buffer owns from here on.
    let metal = unsafe { ctx.wrap_pages(ptr, len, buf) }.unwrap_or_else(|e| panic!("{what}: {e}"));
    assert_eq!(metal.as_slice().as_ptr(), ptr as *const T, "{what}: Metal copied the data");
}

#[test]
fn outputs_wrap_as_metal_buffers_without_a_copy() {
    // Parse on the CPU, then wrap with the harness's device: the parse itself needs no device, which `cpu_bench`
    // demonstrates by never creating one.
    let gpu = Gpu::new();
    let paths: Vec<_> = core_alloc_std().into_iter().take(250).collect();
    let host = gpu.lex_paths(&paths);
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(4);
    let out = parser.parse(&pool, &host.tokens(), &CpuOptions::exact()).unwrap();
    assert!(out.errors.is_empty());
    let device = &gpu.ctx;
    let (t, a, b) = (out.trees, out.ast, out.bodies);
    let positions = out.positions;
    wrap(device, t.class, "class");
    wrap(device, t.tree_match, "tree_match");
    wrap(device, t.file_tok, "file_tok");
    wrap(device, t.file_err, "file_err");
    for (buf, name) in [(a.head, "head"), (a.parent, "parent"), (a.size, "size"), (a.tok_lo, "tok_lo")] {
        wrap(device, buf, name);
    }
    wrap(device, a.tok_hi, "tok_hi");
    wrap(device, a.payload, "payload");
    wrap(device, b.nodes, "body nodes");
    wrap(device, b.units, "body units");
    wrap(device, a.rec, "record column");
    wrap(device, positions.s, "positions");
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
