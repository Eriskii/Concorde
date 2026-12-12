//! Flat emission on Metal (`shaders/flat*.metal`, the twin's kernel, `fl_run`): one thread per function counts, a scan
//! gives each its output range, and the same thread emits. Two command buffers per batch, count and emit; the counts
//! are read back between them (to size the output) and scanned here.
//!
//! Fuel (`concorde_gpu::safety`): a thread takes one step per loop iteration (instructions, parameters, arguments), at
//! most two per program word; the walk keeps a function within `MAX_FN_WORDS`, so a thread's cap is
//! `2 * MAX_FN_WORDS` steps and a program the walk made never reaches it. The pool holds the steps of the whole batch
//! (both passes) beyond each thread's free ones. `worst_ms` is the command buffer's bound from those numbers.

use super::prog::{FnIn, FnOut, NO_SC, NONE, desc, op, status};
use super::twin::{MAX_ARGS, MAX_FN_WORDS, MAX_INSTR, MAX_PARAMS, OUT_ARGS};
use concorde_codegen::ir::{MAX_WORDS, Op};
use concorde_codegen::opcodes::*;
use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext, safety};

const SHADER: &str = include_str!("../../shaders/flat.metal");
const SHADER_RUN: &str = include_str!("../../shaders/flat_run.metal");
const KERNELS: &[&str] = &["fl_run"];

/// A thread's cap in steps, and its free steps (beyond them it prepays from the pool).
pub const FUEL_CAP: u32 = 2 * MAX_FN_WORDS;
pub const FUEL_FREE: u32 = 256;
/// Worst cost of one step: an instruction reads its header, operands and operand descriptors and writes a few ops,
/// several dependent accesses (`safety::STEP_NS` is one cache-missing load).
pub const STEP_NS: f64 = 6.0 * safety::STEP_NS;
/// Most functions one batch takes (a larger one is split).
pub const MAX_BATCH: usize = 1 << 16;
/// Device words of argument scratch per thread (`emit_call`'s marshalled arguments).
const ARGV: usize = 2 * MAX_ARGS as usize + 2;

/// The MSL definitions the kernel reads, from the Rust constants they mirror.
fn prelude() -> String {
    let mut s = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    let defs: &[(&str, u32)] = &[
        ("OP_PROLOGUE", OP_PROLOGUE as u32),
        ("OP_CONST", OP_CONST as u32),
        ("OP_COPY", OP_COPY as u32),
        ("OP_COPYN", OP_COPYN as u32),
        ("OP_FRAMEADDR", OP_FRAMEADDR as u32),
        ("OP_LOAD", OP_LOAD as u32),
        ("OP_STORE", OP_STORE as u32),
        ("OP_MEMCPY", OP_MEMCPY as u32),
        ("OP_ADDI", OP_ADDI as u32),
        ("OP_BR", OP_BR as u32),
        ("OP_RET", OP_RET as u32),
        ("OP_RETI", OP_RETI as u32),
        ("OP_TRAP", OP_TRAP as u32),
        ("OP_PARAM", OP_PARAM as u32),
        ("OP_PARAMSTK", OP_PARAMSTK as u32),
        ("OP_ARG", OP_ARG as u32),
        ("OP_ARGSTK", OP_ARGSTK as u32),
        ("OP_CALL", OP_CALL as u32),
        ("OP_CALLIND", OP_CALLIND as u32),
        ("OP_RETVAL", OP_RETVAL as u32),
        ("OP_GLOBALADDR", OP_GLOBALADDR as u32),
        ("OP_SEXT", OP_SEXT as u32),
        ("OP_ZEXT", OP_ZEXT as u32),
        ("OP_TRUNC", OP_TRUNC as u32),
        ("TY_I8", TY_I8 as u32),
        ("TY_I64", TY_I64 as u32),
        ("TY_I128", TY_I128 as u32),
        ("TY_PTR", TY_PTR as u32),
        ("I_PARAMS", op::PARAMS),
        ("I_PARAM_PL", op::PARAM_PL),
        ("I_BEGIN", op::BEGIN),
        ("I_OBJ", op::OBJ),
        ("I_CONST", op::CONST),
        ("I_LOAD_V", op::LOAD_V),
        ("I_STORE_V", op::STORE_V),
        ("I_V_PLACE", op::V_PLACE),
        ("I_BORROW", op::BORROW),
        ("I_DEREF", op::DEREF),
        ("I_UNDEF", op::UNDEF),
        ("I_CALL", op::CALL),
        ("I_RET", op::RET),
        ("I_ZST", op::ZST),
        ("I_NEW_BLOCK", op::NEW_BLOCK),
        ("I_FIN_TRAP", op::FIN_TRAP),
        ("I_FIN_END", op::FIN_END),
        ("I_OP", op::OP),
        ("I_TMP", op::TMP),
        ("I_SC", op::SC),
        ("I_LD", op::LD),
        ("I_ST", op::ST),
        ("I_BLK", op::BLK),
        ("I_PLACE", op::PLACE),
        ("I_BLOCK", op::BLOCK),
        ("I_GOTO", op::GOTO),
        ("I_ENTER", op::ENTER),
        ("I_PAIR", op::PAIR),
        ("I_FLAG", op::FLAG),
        ("I_INT_CONV", op::INT_CONV),
        ("I_GADDR", op::GADDR),
        ("I_FIELD", op::FIELD),
        ("I_FAT", op::FAT),
        ("I_META", op::META),
        ("I_CALL_IND", op::CALL_IND),
        ("ST_OK", status::OK),
        ("ST_BAD_OPCODE", status::BAD_OPCODE),
        ("ST_BAD_OPERAND", status::BAD_OPERAND),
        ("ST_OUT_OF_REACH", status::OUT_OF_REACH),
        ("ST_OUT_ARGS", status::OUT_ARGS),
        ("ST_MISALIGNED_ARG", status::MISALIGNED_ARG),
        ("ST_NO_SRET", status::NO_SRET),
        ("ST_COUNT_MISMATCH", status::COUNT_MISMATCH),
        ("ST_FUEL", status::FUEL),
        ("DESC_ZST", desc::ZST),
        ("DESC_SC", desc::SC),
        ("DESC_PL", desc::PL),
        ("DESC_FR", desc::FR),
        ("DESC_FAR", desc::FAR),
        ("DESC_PTR", desc::PTR),
        ("DESC_META", desc::META),
        ("FL_NONE", NONE),
        ("FL_NO_SC", NO_SC),
        ("FL_MAX_PARAMS", MAX_PARAMS as u32),
        ("FL_MAX_ARGS", MAX_ARGS),
        ("FL_MAX_INSTR", MAX_INSTR),
        ("FL_OUT_ARGS", OUT_ARGS),
        ("FL_FUEL_CAP", FUEL_CAP),
        ("FL_FUEL_FREE", FUEL_FREE),
    ];
    for (n, v) in defs {
        s.push_str(&format!("#define {n} {v}u\n"));
    }
    let log2: Vec<String> = TY_LOG2.iter().map(|x| x.to_string()).collect();
    s.push_str(&format!("constant uint TY_LOG2[8] = {{{}}};\n", log2.join(", ")));
    let mw: Vec<String> = MAX_WORDS.iter().map(|x| x.to_string()).collect();
    s.push_str(&format!("constant uchar MAX_WORDS[128] = {{{}}};\n", mw.join(", ")));
    s.push_str(safety::FUEL_MSL);
    s
}

/// The library of the flat kernels.
pub fn spec() -> LibrarySpec<'static> {
    static SRC: std::sync::OnceLock<[(&'static str, &'static str); 3]> = std::sync::OnceLock::new();
    let s = SRC.get_or_init(|| {
        let p: &'static str = Box::leak(prelude().into_boxed_str());
        [("flat_prelude", p), ("flat.metal", SHADER), ("flat_run.metal", SHADER_RUN)]
    });
    LibrarySpec { label: "concorde-lower/flat", sources: s, kernels: KERNELS }
}

/// Declares the flat kernels in `ctx` (lazily, idempotent).
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    concorde_gpu::scan::register(ctx)?;
    ctx.declare_libraries(&[spec()])
}

/// The worst case of one command buffer of a batch of `threads` functions whose programs have `words` words in all.
pub fn worst_ms(threads: usize, words: usize) -> f64 {
    safety::worst_ms(threads as u64, FUEL_FREE as u64, FUEL_CAP as u64, pool(words) as u64, STEP_NS)
}

/// The fuel pool of a batch: every step both passes may take.
fn pool(words: usize) -> u32 {
    (4 * words as u64 + 4096).min(safety::POOL_MAX - 1) as u32
}

/// What a batch gives back: per-function outputs, the ops and block starts, and the GPU time (ms).
pub type Batch = (Vec<FnOut>, Vec<Op>, Vec<u32>, f64);

/// A batch through the kernels: the same results as `twin::run_batch` (outputs, ops, block starts), and the GPU time.
/// `base`: the op index and block id the batch starts at (see `twin::run_batch`).
pub fn run_batch(ctx: &MetalContext, words: &[u32], fns: &[FnIn], base: (u32, u32)) -> Result<Batch, String> {
    run_batch_pool(ctx, words, fns, base, None)
}

/// `run_batch` with the fuel pool given (tests run out of fuel on purpose).
pub fn run_batch_pool(
    ctx: &MetalContext,
    words: &[u32],
    fns: &[FnIn],
    base: (u32, u32),
    pool_steps: Option<u32>,
) -> Result<Batch, String> {
    let n = fns.len();
    if n == 0 {
        return Ok((vec![], vec![], vec![], 0.0));
    }
    if n > MAX_BATCH {
        return Err(format!("flat GPU batch of {n} functions (at most {MAX_BATCH})"));
    }
    if worst_ms(n, words.len()) > safety::TARGET_MS {
        return Err(format!("flat GPU batch too large for one command buffer ({n} functions, {} words)", words.len()));
    }
    let n_vals = fns.last().map_or(0, |f| f.vals_lo + f.n_instr) as usize;
    let fw: Vec<[u32; 4]> = fns.iter().map(|f| [f.lo, f.hi, f.n_instr, f.vals_lo]).collect();
    let words_b = ctx.upload_slice(if words.is_empty() { &[0u32][..] } else { words })?;
    let fns_b = ctx.upload_slice(&fw)?;
    let vals_b: GpuBuffer<[u32; 4]> = ctx.alloc_buffer(n_vals.max(1))?;
    let n_ops: GpuBuffer<u32> = ctx.alloc_buffer(n)?;
    let n_blocks: GpuBuffer<u32> = ctx.alloc_buffer(n)?;
    let meta: GpuBuffer<[u32; 4]> = ctx.alloc_buffer(n)?;
    let argv: GpuBuffer<u32> = ctx.alloc_buffer(n * ARGV)?;
    let ctl = ctx.upload_slice(&[pool_steps.unwrap_or(pool(words.len())), 0, 0, 0])?;
    let nfn = n as u32;
    // The count pass's output buffers and the emit pass's inputs; the count binds placeholders for the latter.
    let mut op_lo: GpuBuffer<u32> = ctx.alloc_buffer(n)?;
    let mut blk_lo: GpuBuffer<u32> = ctx.alloc_buffer(n)?;
    let none_ops: GpuBuffer<Op> = ctx.alloc_buffer(1)?;
    let none_u32: GpuBuffer<u32> = ctx.alloc_buffer(1)?;
    type Lo = GpuBuffer<u32>;
    let pass = |ops: &GpuBuffer<Op>, blocks: &Lo, lo: (&Lo, &Lo), caps: [u32; 4], emit: u32| -> Result<f64, String> {
        let b = ctx.begin_batch()?;
        b.bind_pipeline(ctx.pipeline("fl_run"));
        b.set_buffer(0, &words_b);
        b.set_buffer(1, &fns_b);
        b.set_buffer(2, &vals_b);
        b.set_buffer(3, &n_ops);
        b.set_buffer(4, &n_blocks);
        b.set_buffer(5, &meta);
        b.set_buffer(6, &ctl);
        b.set_bytes(7, &nfn);
        b.set_buffer(8, &argv);
        b.set_buffer(9, ops);
        b.set_buffer(10, blocks);
        b.set_bytes(11, &caps);
        b.set_buffer(12, lo.0);
        b.set_buffer(13, lo.1);
        b.set_bytes(14, &emit);
        b.dispatch_threads(n, 64);
        b.commit_and_wait()
    };
    let mut gpu_ms = pass(&none_ops, &none_u32, (&op_lo, &blk_lo), [0; 4], 0)?;
    // The scan of the counts (on this thread: the counts are read back anyway, to size the output).
    let (mut o, mut bk) = base;
    for (i, (&c, &cb)) in n_ops.as_slice().iter().zip(n_blocks.as_slice()).enumerate() {
        op_lo.as_mut_slice()[i] = o;
        blk_lo.as_mut_slice()[i] = bk;
        o += c;
        bk += cb;
    }
    let (tot_ops, tot_blocks) = ((o - base.0) as usize, (bk - base.1) as usize);
    let ops: GpuBuffer<Op> = ctx.alloc_buffer(tot_ops.max(1))?;
    let mut blocks: GpuBuffer<u32> = ctx.alloc_buffer(tot_blocks.max(1))?;
    blocks.as_mut_slice().fill(NONE);
    gpu_ms += pass(&ops, &blocks, (&op_lo, &blk_lo), [base.0, base.1, tot_ops as u32, tot_blocks as u32], 1)?;
    if ctl.as_slice()[0] == 0 {
        return Err("flat lowering on the GPU ran out of fuel".into());
    }
    let (m, ol, bl, no, nb) =
        (meta.as_slice(), op_lo.as_slice(), blk_lo.as_slice(), n_ops.as_slice(), n_blocks.as_slice());
    let outs = (0..n)
        .map(|i| FnOut { op_lo: ol[i], n_ops: no[i], blk_lo: bl[i], n_blocks: nb[i], bound: m[i][0], status: m[i][1] })
        .collect();
    Ok((outs, ops.as_slice()[..tot_ops].to_vec(), blocks.as_slice()[..tot_blocks].to_vec(), gpu_ms))
}
