//! Which memory-model features the OS's Metal compiler accepts (compile only; nothing runs on the GPU).
//!
//!     cargo run --release -p concorde-mk --example mk_msl

use concorde_mk::rig::Rig;

const HEAD: &str = "#include <metal_stdlib>\nusing namespace metal;\n";

fn main() {
    let mut rig = Rig::new().unwrap();
    let cases: &[(&str, &str)] = &[
        (
            "plain atomic",
            "kernel void K(device atomic_uint* a [[buffer(0)]]) { atomic_store_explicit(a, 1u, memory_order_relaxed); }",
        ),
        (
            "coherent(device) device T*",
            "kernel void K(coherent(device) device atomic_uint* a [[buffer(0)]]) { atomic_store_explicit(a, 1u, memory_order_relaxed); }",
        ),
        (
            "device coherent(device) T*",
            "kernel void K(device coherent(device) atomic_uint* a [[buffer(0)]]) { atomic_store_explicit(a, 1u, memory_order_relaxed); }",
        ),
        (
            "coherent(device) plain uint",
            "kernel void K(coherent(device) device uint* a [[buffer(0)]]) { a[0] = a[1] + 1; }",
        ),
        ("volatile device uint*", "kernel void K(volatile device uint* a [[buffer(0)]]) { a[0] = a[1] + 1; }"),
        (
            "fence relaxed",
            "kernel void K(device atomic_uint* a [[buffer(0)]]) { atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed); atomic_store_explicit(a, 1u, memory_order_relaxed); }",
        ),
        (
            "fence seq_cst device scope",
            "kernel void K(device atomic_uint* a [[buffer(0)]]) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); atomic_store_explicit(a, 1u, memory_order_relaxed); }",
        ),
        (
            "fence acq_rel",
            "kernel void K(device atomic_uint* a [[buffer(0)]]) { atomic_thread_fence(mem_flags::mem_device, memory_order_acq_rel, thread_scope_device); atomic_store_explicit(a, 1u, memory_order_relaxed); }",
        ),
        (
            "fence release",
            "kernel void K(device atomic_uint* a [[buffer(0)]]) { atomic_thread_fence(mem_flags::mem_device, memory_order_release, thread_scope_device); atomic_store_explicit(a, 1u, memory_order_relaxed); }",
        ),
        (
            "fence acquire",
            "kernel void K(device atomic_uint* a [[buffer(0)]]) { atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device); atomic_store_explicit(a, 1u, memory_order_relaxed); }",
        ),
        (
            "fence system scope",
            "kernel void K(device atomic_uint* a [[buffer(0)]]) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system); atomic_store_explicit(a, 1u, memory_order_relaxed); }",
        ),
        (
            "load acquire",
            "kernel void K(device atomic_uint* a [[buffer(0)]]) { uint v = atomic_load_explicit(a, memory_order_acquire); atomic_store_explicit(a + 1, v, memory_order_relaxed); }",
        ),
        (
            "store release",
            "kernel void K(device atomic_uint* a [[buffer(0)]]) { atomic_store_explicit(a, 1u, memory_order_release); }",
        ),
        (
            "load seq_cst",
            "kernel void K(device atomic_uint* a [[buffer(0)]]) { uint v = atomic_load_explicit(a, memory_order_seq_cst); atomic_store_explicit(a + 1, v, memory_order_relaxed); }",
        ),
        (
            "threadgroup_barrier mem_device",
            "kernel void K(device uint* a [[buffer(0)]]) { a[0] = 1; threadgroup_barrier(mem_flags::mem_device); }",
        ),
        (
            "mem_flags::mem_none fence",
            "kernel void K(device atomic_uint* a [[buffer(0)]]) { atomic_thread_fence(mem_flags::mem_none, memory_order_seq_cst, thread_scope_device); atomic_store_explicit(a, 1u, memory_order_relaxed); }",
        ),
        (
            "__metal_version",
            "#if __METAL_VERSION__ < 320\n#error old\n#endif\nkernel void K(device uint* a [[buffer(0)]]) { a[0] = __METAL_VERSION__; }",
        ),
    ];
    for (i, (name, body)) in cases.iter().enumerate() {
        let kernel = format!("mk_msl_case{i}");
        let src = format!("{HEAD}#define K {kernel}\n{body}\n");
        let label = format!("mk_msl_{i}");
        match rig.library(&label, &src, &[&kernel]) {
            Ok(()) => println!("ok    {name}"),
            Err(e) => {
                let first = e.lines().find(|l| l.contains("error")).unwrap_or(e.lines().next().unwrap_or("")).trim();
                println!("FAIL  {name}: {first}")
            }
        }
    }
}
