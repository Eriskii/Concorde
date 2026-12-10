//! Code generation with the same failure policy as lowering: a function the back end rejects (an op without a stencil
//! that slipped through, a value that does not fit its instruction field) is turned into a trap stub in place and the
//! module is generated again. A function that calls a libSystem symbol that does not exist (dyld would refuse to load
//! the executable) is stubbed the same way, and the import is bound to `abort` instead. Every such stub is reported.

use concorde_codegen::cpu::{CompileError, CpuBackend};
use concorde_codegen::ir::{ModuleBuf, Op};
use concorde_codegen::opcodes::{OP_CALLEXT, OP_TRAP, TY_I8};
use concorde_lower::Stats;
use std::ffi::CString;

/// Code generation runs before giving up (every run stubs all the functions the previous one rejected).
const MAX_RUNS: usize = 4;

pub struct Rejected {
    pub func: usize,
    pub reason: String,
}

/// The function that contains op `n`, and the end of its op run.
fn func_of(m: &ModuleBuf, n: u32) -> (usize, usize) {
    let fo = &m.func_first_op.as_slice()[..m.n_funcs];
    let f = (0..m.n_funcs).filter(|&f| fo[f] <= n).max_by_key(|&f| fo[f]).unwrap_or(0);
    let end = (0..m.n_funcs).map(|g| fo[g] as usize).filter(|&x| x > fo[f] as usize).min().unwrap_or(m.n_ops);
    (f, end)
}

fn stub_in_place(m: &mut ModuleBuf, f: usize, end: usize) {
    // Keep the prologue; every other op becomes a trap (each one a block of its own, so block ids stay valid).
    let first = m.func_first_op.as_slice()[f] as usize;
    let trap = Op { code: OP_TRAP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
    for op in &mut m.ops.as_mut_slice()[first + 1..end] {
        *op = trap;
    }
}

/// Imports libSystem (with what it re-exports) does not define.
fn missing_imports(m: &ModuleBuf) -> Vec<bool> {
    let lib = CString::new("/usr/lib/libSystem.B.dylib").unwrap();
    // SAFETY: libSystem is loaded in every process; RTLD_NOLOAD only returns a handle to it.
    let h = unsafe { libc::dlopen(lib.as_ptr(), libc::RTLD_NOLOAD | libc::RTLD_LAZY) };
    m.imports
        .iter()
        .map(|name| {
            let Ok(c) = CString::new(name.strip_prefix('_').unwrap_or(name)) else { return true };
            // SAFETY: a symbol lookup in a loaded image.
            !h.is_null() && unsafe { libc::dlsym(h, c.as_ptr()) }.is_null()
        })
        .collect()
}

/// Stubs every function that calls an import libSystem lacks, and binds those imports to `abort`.
pub fn check_imports(m: &mut ModuleBuf, ls: &Stats, keep_going: bool) -> Result<Vec<Rejected>, String> {
    let miss = missing_imports(m);
    if !miss.iter().any(|&x| x) {
        return Ok(vec![]);
    }
    let fo: Vec<u32> = m.func_first_op.as_slice()[..m.n_funcs].to_vec();
    let mut order: Vec<usize> = (0..m.n_funcs).collect();
    order.sort_by_key(|&f| fo[f]);
    let mut out = vec![];
    for (i, &f) in order.iter().enumerate() {
        let end = order.get(i + 1).map_or(m.n_ops, |&g| fo[g] as usize);
        let first = fo[f] as usize;
        let bad = m.ops()[first..end].iter().find(|op| op.code == OP_CALLEXT && miss.get(op.a as usize) == Some(&true));
        if let Some(op) = bad {
            let name = m.imports[op.a as usize].clone();
            if ls.user.get(f) == Some(&true) && !keep_going {
                return Err(format!("{} calls `{name}`, which libSystem does not define", ls.names[f]));
            }
            stub_in_place(m, f, end);
            out.push(Rejected { func: f, reason: format!("calls `{name}`, which libSystem does not define") });
        }
    }
    for (i, &x) in miss.iter().enumerate() {
        if x {
            m.imports[i] = "_abort".into();
        }
    }
    Ok(out)
}

/// Compiles `m` to `out`, stubbing rejected functions (user functions only when `keep_going`).
pub fn compile(m: &mut ModuleBuf, out: &str, ls: &Stats, keep_going: bool) -> Result<Vec<Rejected>, String> {
    let mut rejected = vec![];
    let be = CpuBackend::new();
    // Each run reports every op it could not emit; all their functions are stubbed before the next run. Stubs always
    // compile, so a second run normally succeeds (a third covers a function pushed out of range by the first stubs).
    for _ in 0..MAX_RUNS {
        let _ = std::fs::remove_file(out);
        let bad = match be.compile_collect(m, out) {
            Ok(_) => return Ok(rejected),
            Err(CompileError::Other(e)) => return Err(e),
            Err(CompileError::Ops(v)) => v,
        };
        let mut done = std::collections::HashSet::new();
        for &(n, why) in &bad {
            if n as usize >= m.n_ops {
                return Err(format!("codegen error at op {n}: {why}"));
            }
            let (f, end) = func_of(m, n);
            if !done.insert(f) {
                continue;
            }
            let name = ls.names.get(f).cloned().unwrap_or_default();
            if ls.user.get(f) == Some(&true) && !keep_going {
                return Err(format!("codegen error at op {n} ({:?}): {why} (in {name})", m.ops()[n as usize]));
            }
            stub_in_place(m, f, end);
            rejected.push(Rejected { func: f, reason: format!("codegen: {why}") });
        }
    }
    Err(format!("code generation still fails after {MAX_RUNS} runs ({} functions stubbed)", rejected.len()))
}
