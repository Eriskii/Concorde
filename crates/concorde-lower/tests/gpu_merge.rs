//! Bit-for-bit parity test: Metal GPU shard merge (`concorde_lower::gpu_merge`) vs CPU twin (`concorde_lower::merge`).
//!
//! Run serially under GPU safety bounds:
//! `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-lower --test gpu_merge -- --test-threads=1`

use concorde_codegen::ir::{Caps, LPAD_CATCH, ModuleBuf, Op, RelocTarget};
use concorde_codegen::opcodes::*;
use concorde_gpu::MetalContext;
use concorde_lower::merge::{self, Appendix, Base, FnRec, Ident, Item, Order, ik};
use concorde_lower::merge_data;

fn tripped() -> bool {
    std::path::Path::new(&std::env::temp_dir()).join("concorde-gpu.tripped").exists()
}

fn op(code: u8, ty: u8, flags: u16, d: u32, a: u32, b: u32) -> Op {
    Op { code, ty, flags, d, a, b }
}

struct Fixture {
    base_mod: ModuleBuf,
    sbase: Base,
    shards: Vec<Appendix>,
    root_pos: Vec<u32>,
    claim_pos: Vec<u32>,
}

/// Builds a multi-shard merge fixture exercising every rewritten opcode, landing pads (cleanup & catch), cross-function
/// block refs, base/new/deduplicated rodata & data items, extern-static GlobalAddr, empty functions, relocations, and
/// `bound_words`.
fn build_fixture(ctx: &MetalContext, inject_missing_data: bool) -> Fixture {
    let caps = Caps { ops: 2048, funcs: 64, blocks: 256 };
    let mut base_mod = ModuleBuf::new(ctx, caps).unwrap();

    // Base function 0 (already lowered in base) + base function 1 (declared in base, lowered by shard 0).
    let base_f0 = base_mod.declare_func();
    let base_f1 = base_mod.declare_func();
    let base_ro = base_mod.add_rodata(b"base_ro\0", 1);
    let base_data = base_mod.add_data(&[1, 2, 3, 4, 5, 6, 7, 8], 8);
    let base_imp = base_mod.import("_write");
    let base_blk = base_mod.new_block();
    base_mod.func_first_op.as_mut_slice()[base_f0.0 as usize] = 0;
    base_mod.place_block(base_blk);
    base_mod.push(op(OP_PROLOGUE, TY_I64, 0, 0, 0, 0));
    base_mod.push(op(OP_RET, TY_I64, 0, 0, 0, 0));
    base_mod.entry_func = base_f0.0;

    let base = Base::of(&base_mod);
    let sbase = Base { ops: 0, blocks: 0, ..base };

    // --- Shard 0 ---
    // Lowers: Ident::Base (base_f1), Ident::Root(1), Ident::Claim(0), plus an empty Ident::Local.
    // Declares: Ident::Root(0) (lowered by shard 1) and Ident::Claim(1) (lowered by shard 1).
    let mut m0 = merge::fork(ctx, &base_mod, caps).unwrap();
    let s0_root1 = m0.declare_func();
    let s0_claim0 = m0.declare_func();
    let s0_empty = m0.declare_func();
    let s0_decl_root0 = m0.declare_func();
    let s0_decl_claim1 = m0.declare_func();

    let s0_imp_a = m0.import("_puts");
    let s0_imp_ext_static = m0.import("_errno_sym");
    let s0_ro_shared = m0.add_rodata(b"shared_str\0", 1);
    let s0_ro_own = m0.add_rodata(b"shard0_only\0", 1);
    let s0_data_static = m0.add_data(&[0xAA; 16], 8);
    let s0_data_content = m0.add_data(&[0xBB; 16], 8);
    m0.add_reloc(s0_data_content, RelocTarget::Func(s0_decl_root0), 0);
    m0.add_reloc(s0_data_content + 8, RelocTarget::Rodata(s0_ro_shared), 0);

    let items0 = vec![
        Item { off: s0_ro_shared, len: 11, align: 1, kind: ik::RO, who: 0 },
        Item { off: s0_ro_own, len: 12, align: 1, kind: ik::RO, who: 0 },
        Item { off: s0_data_static, len: 16, align: 8, kind: ik::STATIC, who: 100 },
        Item { off: s0_data_content, len: 16, align: 8, kind: ik::CONTENT, who: 0 },
    ];

    let mut funcs0 = Vec::new();

    // Fn 0a: Ident::Base (base_f1)
    {
        let op0 = m0.n_ops as u32;
        let blk0 = m0.n_blocks as u32;
        let b0 = m0.new_block();
        let b1 = m0.new_block();
        let b_pad = m0.new_block();
        m0.func_first_op.as_mut_slice()[base_f1.0 as usize] = op0;
        m0.place_block(b0);
        m0.push(op(OP_PROLOGUE, TY_I64, 0, 0, 0, 0));
        // Call base func, own func, declared cross-shard func (with cleanup & catch landing pads).
        m0.push(op(OP_CALL, TY_I64, 0, 0, base_f0.0, 0));
        m0.push(op(OP_CALL, TY_I64, 0, 0, s0_decl_root0.0, b_pad.0 + 1));
        m0.push(op(OP_CALLIND, TY_I64, 0, 0, 16, (b_pad.0 + 1) | LPAD_CATCH));
        m0.push(op(OP_CALLEXT, TY_I64, 0, 0, s0_imp_a.0, b_pad.0 + 1));
        m0.push(op(OP_CALLEXT, TY_I64, 0, 0, base_imp.0, 0));
        m0.push(op(OP_FUNCADDR, TY_PTR, 0, 8, s0_decl_claim1.0, 0));
        m0.push(op(OP_GLOBALADDR, TY_PTR, 0, 8, base_data, 0));
        m0.push(op(OP_GLOBALADDR, TY_PTR, 0, 8, s0_data_static + 4, 0)); // interior data offset
        m0.push(op(OP_GLOBALADDR, TY_PTR, 1, 8, base_ro, 0));
        m0.push(op(OP_GLOBALADDR, TY_PTR, 1, 8, s0_ro_shared + 2, 0)); // interior rodata offset
        m0.push(op(OP_GLOBALADDR, TY_PTR, 2, 8, s0_imp_ext_static.0, 0)); // extern static import
        if inject_missing_data {
            m0.push(op(OP_GLOBALADDR, TY_PTR, 0, 8, 999_999, 0)); // outside every data item
        }
        m0.push(op(OP_JMPNZ, TY_I64, 0, 0, 8, b1.0));
        m0.push(op(OP_JMPZ, TY_I64, 0, 0, 8, b_pad.0));
        m0.push(op(OP_BR, TY_I64, 0, 0, b1.0, 0));
        m0.place_block(b1);
        m0.push(op(OP_JMP_EQ, TY_I64, 0, b_pad.0, 8, 16));
        m0.push(op(OP_JMP_NE, TY_I64, 0, b1.0, 8, 16));
        m0.push(op(OP_JMP_ULT, TY_I64, 0, b1.0, 8, 16));
        m0.push(op(OP_JMP_ULE, TY_I64, 0, b1.0, 8, 16));
        m0.push(op(OP_JMP_SLT, TY_I64, 0, b1.0, 8, 16));
        m0.push(op(OP_JMP_SLE, TY_I64, 0, b_pad.0, 8, 16));
        m0.push(op(OP_TAILCALL, TY_I64, 0, 0, s0_claim0.0, 0));
        m0.place_block(b_pad);
        m0.push(op(OP_TRAP, TY_I8, 0, 0, 0, 0));
        funcs0.push(FnRec {
            fid: base_f1.0,
            ops: (op0, m0.n_ops as u32),
            blocks: (blk0, m0.n_blocks as u32),
            ident: Ident::Base,
            is_cold: false,
        });
    }

    // Fn 0b: Empty local function (0 ops, 0 blocks) to stress binary search on duplicate cumulative offsets.
    {
        let op0 = m0.n_ops as u32;
        let blk0 = m0.n_blocks as u32;
        m0.func_first_op.as_mut_slice()[s0_empty.0 as usize] = op0;
        funcs0.push(FnRec { fid: s0_empty.0, ops: (op0, op0), blocks: (blk0, blk0), ident: Ident::Local, is_cold: false });
    }

    // Fn 0c: Ident::Root(1) with a cross-function block reference to `funcs0[0]`'s first block AND to `base_blk`,
    // plus an unplaced block (`block_first_op == 0 < op0`) to verify both GPU and CPU write `u32::MAX`.
    {
        let op0 = m0.n_ops as u32;
        let blk0 = m0.n_blocks as u32;
        let b0 = m0.new_block();
        let _b_unplaced = m0.new_block();
        m0.func_first_op.as_mut_slice()[s0_root1.0 as usize] = op0;
        m0.place_block(b0);
        m0.push(op(OP_PROLOGUE, TY_I64, 0, 0, 0, 0));
        m0.push(op(OP_BR, TY_I64, 0, 0, funcs0[0].blocks.0, 0)); // cross-function block ref
        m0.push(op(OP_BR, TY_I64, 0, 0, base_blk.0, 0)); // base block ref (note: base.blocks == 0 in sbase)
        m0.push(op(OP_GLOBALADDR, TY_PTR, 1, 8, s0_ro_own, 0));
        m0.push(op(OP_RET, TY_I64, 0, 0, 0, 0));
        funcs0.push(FnRec {
            fid: s0_root1.0,
            ops: (op0, m0.n_ops as u32),
            blocks: (blk0, m0.n_blocks as u32),
            ident: Ident::Root(1),
            is_cold: false,
        });
    }

    // Fn 0d: Ident::Claim(0)
    {
        let op0 = m0.n_ops as u32;
        let blk0 = m0.n_blocks as u32;
        let b0 = m0.new_block();
        m0.func_first_op.as_mut_slice()[s0_claim0.0 as usize] = op0;
        m0.place_block(b0);
        m0.push(op(OP_PROLOGUE, TY_I64, 0, 0, 0, 0));
        m0.push(op(OP_ADD, TY_I64, 0, 8, 16, 24));
        m0.push(op(OP_GLOBALADDR, TY_PTR, 0, 8, s0_data_content, 0));
        m0.push(op(OP_RET, TY_I64, 0, 0, 0, 0));
        funcs0.push(FnRec {
            fid: s0_claim0.0,
            ops: (op0, m0.n_ops as u32),
            blocks: (blk0, m0.n_blocks as u32),
            ident: Ident::Claim(0),
            is_cold: false,
        });
    }

    let prep0 = merge_data::prepare(&m0, &sbase, &items0).unwrap();
    let app0 = Appendix {
        m: m0,
        funcs: funcs0,
        decl: vec![(s0_decl_root0.0, Ident::Root(0)), (s0_decl_claim1.0, Ident::Claim(1))],
        items: items0,
        prep: prep0,
    };

    // --- Shard 1 ---
    // Lowers: Ident::Root(0), Ident::Claim(1).
    // Declares: Ident::Root(1), Ident::Claim(0).
    let mut m1 = merge::fork(ctx, &base_mod, caps).unwrap();
    let s1_root0 = m1.declare_func();
    let s1_claim1 = m1.declare_func();
    let s1_decl_root1 = m1.declare_func();
    let s1_decl_claim0 = m1.declare_func();

    let s1_imp_b = m1.import("_abort");
    let s1_imp_a = m1.import("_puts");
    let s1_ro_shared = m1.add_rodata(b"shared_str\0", 1); // deduplicated with shard 0
    let s1_data_owned = m1.add_data(&[0xCC; 8], 8);
    let items1 = vec![
        Item { off: s1_ro_shared, len: 11, align: 1, kind: ik::RO, who: 0 },
        Item { off: s1_data_owned, len: 8, align: 8, kind: ik::OWNED, who: s1_root0.0 },
    ];

    let mut funcs1 = Vec::new();
    {
        let op0 = m1.n_ops as u32;
        let blk0 = m1.n_blocks as u32;
        let b0 = m1.new_block();
        let b1 = m1.new_block();
        m1.func_first_op.as_mut_slice()[s1_root0.0 as usize] = op0;
        m1.place_block(b0);
        m1.push(op(OP_PROLOGUE, TY_I64, 0, 0, 0, 0));
        m1.push(op(OP_CALL, TY_I64, 0, 0, s1_decl_root1.0, 0));
        m1.push(op(OP_CALL, TY_I64, 0, 0, s1_decl_claim0.0, 0));
        m1.push(op(OP_CALLEXT, TY_I64, 0, 0, s1_imp_b.0, 0));
        m1.push(op(OP_CALLEXT, TY_I64, 0, 0, s1_imp_a.0, 0));
        m1.push(op(OP_GLOBALADDR, TY_PTR, 1, 8, s1_ro_shared, 0));
        m1.push(op(OP_GLOBALADDR, TY_PTR, 0, 8, s1_data_owned, 0));
        m1.push(op(OP_BR, TY_I64, 0, 0, b1.0, 0));
        m1.place_block(b1);
        m1.push(op(OP_RET, TY_I64, 0, 0, 0, 0));
        funcs1.push(FnRec {
            fid: s1_root0.0,
            ops: (op0, m1.n_ops as u32),
            blocks: (blk0, m1.n_blocks as u32),
            ident: Ident::Root(0),
            is_cold: true, // cold root must pack into the cold tail band identically on GPU & CPU
        });
    }
    {
        let op0 = m1.n_ops as u32;
        let blk0 = m1.n_blocks as u32;
        let b0 = m1.new_block();
        m1.func_first_op.as_mut_slice()[s1_claim1.0 as usize] = op0;
        m1.place_block(b0);
        m1.push(op(OP_PROLOGUE, TY_I64, 0, 0, 0, 0));
        m1.push(op(OP_FUNCADDR, TY_PTR, 0, 8, s1_root0.0, 0));
        m1.push(op(OP_TLSADDR, TY_PTR, 0, 8, 0, 0));
        m1.push(op(OP_RET, TY_I64, 0, 0, 0, 0));
        funcs1.push(FnRec {
            fid: s1_claim1.0,
            ops: (op0, m1.n_ops as u32),
            blocks: (blk0, m1.n_blocks as u32),
            ident: Ident::Claim(1),
            is_cold: false,
        });
    }

    let prep1 = merge_data::prepare(&m1, &sbase, &items1).unwrap();
    let app1 = Appendix {
        m: m1,
        funcs: funcs1,
        decl: vec![(s1_decl_root1.0, Ident::Root(1)), (s1_decl_claim0.0, Ident::Claim(0))],
        items: items1,
        prep: prep1,
    };

    Fixture {
        base_mod,
        sbase,
        shards: vec![app0, app1],
        root_pos: vec![0, 1],
        claim_pos: vec![1, 0], // deliberately reversed order vs claim index
    }
}

fn clone_out(ctx: &MetalContext, src: &ModuleBuf) -> ModuleBuf {
    let caps = Caps { ops: src.ops.len(), funcs: src.func_first_op.len(), blocks: src.block_first_op.len() };
    let mut dst = merge::fork(ctx, src, caps).unwrap();
    dst.n_ops = src.n_ops;
    dst.n_blocks = src.n_blocks;
    dst.ops.as_mut_slice()[..src.n_ops].copy_from_slice(&src.ops.as_slice()[..src.n_ops]);
    dst.block_first_op.as_mut_slice()[..src.n_blocks].copy_from_slice(&src.block_first_op.as_slice()[..src.n_blocks]);
    dst.func_first_op.as_mut_slice()[..src.n_funcs].copy_from_slice(&src.func_first_op.as_slice()[..src.n_funcs]);
    dst
}

#[test]
fn gpu_merge_matches_cpu_twin_bit_for_bit() {
    assert!(!tripped(), "concorde-gpu.tripped exists; refusing to run GPU test");
    let mut ctx = MetalContext::empty().expect("MetalContext");
    concorde_lower::gpu_merge::register(&mut ctx).expect("register lower merge shaders");

    let fx = build_fixture(&ctx, false);
    let order = Order { roots: &fx.root_pos, n_roots: fx.root_pos.len(), claims: &fx.claim_pos };

    // Run CPU twin (`ctx = None`).
    let mut out_cpu = clone_out(&ctx, &fx.base_mod);
    let ro_cpu = merge::rodata(&mut out_cpu, &fx.shards).unwrap();
    let (res_cpu, aside_cpu) =
        merge::merge(&mut out_cpu, None, fx.sbase, &fx.shards, &order, ro_cpu, None, |shifts, n_funcs| {
            (shifts.len(), n_funcs)
        })
        .expect("CPU twin merge");

    // Run Metal GPU merge (`merge_gpu`).
    let mut out_gpu = clone_out(&ctx, &fx.base_mod);
    let ro_gpu = merge::rodata(&mut out_gpu, &fx.shards).unwrap();
    let (res_gpu, aside_gpu) =
        merge::merge_gpu(&mut out_gpu, &ctx, fx.sbase, &fx.shards, &order, ro_gpu, None, |shifts, n_funcs| {
            (shifts.len(), n_funcs)
        })
        .expect("GPU merge");

    assert_eq!(aside_gpu, aside_cpu);
    assert_eq!(out_gpu.n_ops, out_cpu.n_ops, "n_ops");
    assert_eq!(out_gpu.n_funcs, out_cpu.n_funcs, "n_funcs");
    assert_eq!(out_gpu.n_blocks, out_cpu.n_blocks, "n_blocks");
    assert_eq!(out_gpu.bound_words, out_cpu.bound_words, "bound_words");
    assert_eq!(out_gpu.ops(), out_cpu.ops(), "merged ops differ between GPU and CPU twin");
    assert_eq!(
        &out_gpu.block_first_op.as_slice()[..out_gpu.n_blocks],
        &out_cpu.block_first_op.as_slice()[..out_cpu.n_blocks],
        "block_first_op differs"
    );
    assert!(
        out_gpu.block_first_op.as_slice()[..out_gpu.n_blocks].contains(&u32::MAX),
        "unplaced block must be marked u32::MAX"
    );
    assert_eq!(
        &out_gpu.func_first_op.as_slice()[..out_gpu.n_funcs],
        &out_cpu.func_first_op.as_slice()[..out_cpu.n_funcs],
        "func_first_op differs"
    );
    assert_eq!(res_gpu.ext_calls, res_cpu.ext_calls, "ext_calls differ");
    assert!(!res_gpu.ext_calls.is_empty(), "fixture must exercise ext_calls");
    assert_eq!(out_gpu.rodata, out_cpu.rodata, "rodata differs");
    assert_eq!(out_gpu.data, out_cpu.data, "data differs");
    assert_eq!(out_gpu.imports, out_cpu.imports, "imports differ");
    assert_eq!(out_gpu.data_items, out_cpu.data_items, "data_items differ");
    assert_eq!(res_gpu.statics, res_cpu.statics, "statics map differs");
    // Verify cold `s1_root0` (`Ident::Root(0)`, shard 1 fid == base.funcs) packed into the cold tail band (last fid)!
    assert_eq!(
        res_gpu.shifts[1].func(fx.sbase.funcs as u32),
        (out_gpu.n_funcs - 1) as u32,
        "cold root must pack after all hot roots, claims, and locals"
    );
    assert_eq!(res_gpu.shifts[1].func(fx.sbase.funcs as u32), res_cpu.shifts[1].func(fx.sbase.funcs as u32));
    assert_eq!(res_gpu.slot_mf, res_cpu.slot_mf, "slot_mf differs");
    assert_eq!(res_gpu.slot_mf[0], (out_gpu.n_funcs - 1) as u32, "slot_mf[0] must point to cold Root(0) tail fid");
    assert_eq!(out_gpu.relocs.len(), out_cpu.relocs.len());
    for (g, c) in out_gpu.relocs.iter().zip(&out_cpu.relocs) {
        assert_eq!((g.at, g.target, g.addend), (c.at, c.target, c.addend), "reloc differs");
    }
    assert!(!tripped(), "concorde-gpu.tripped set during gpu_merge test");
}

#[test]
fn gpu_merge_reports_missing_data_item_like_cpu_twin() {
    assert!(!tripped(), "concorde-gpu.tripped exists; refusing to run GPU test");
    // Deliberately pass an UNREGISTERED context to also verify lazy `LOCAL_CTX` registration.
    let ctx = MetalContext::empty().expect("MetalContext");
    let fx = build_fixture(&ctx, true);
    let order = Order { roots: &fx.root_pos, n_roots: fx.root_pos.len(), claims: &fx.claim_pos };

    let mut out_cpu = clone_out(&ctx, &fx.base_mod);
    let ro_cpu = merge::rodata(&mut out_cpu, &fx.shards).unwrap();
    let err_cpu =
        merge::merge(&mut out_cpu, None, fx.sbase, &fx.shards, &order, ro_cpu, None, |_, _| ()).err().unwrap();

    let mut out_gpu = clone_out(&ctx, &fx.base_mod);
    let ro_gpu = merge::rodata(&mut out_gpu, &fx.shards).unwrap();
    let err_gpu =
        merge::merge_gpu(&mut out_gpu, &ctx, fx.sbase, &fx.shards, &order, ro_gpu, None, |_, _| ()).err().unwrap();

    assert_eq!(err_gpu, err_cpu, "GPU and CPU twin must report identical missing-data error");
    assert!(err_gpu.contains("1 data addresses in no data item"), "unexpected error: {err_gpu}");
    assert!(!tripped(), "concorde-gpu.tripped set during gpu_merge test");
}
