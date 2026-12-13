//! The engine's dataflow programs (`ane::mil`), batched and sliced, against `flow::solve_jacobi` on synthetic
//! functions of at most 8 blocks. The engine's programs have no loops.

use concorde_exotic::ane::{Shape, compile, pack_dense, unpack};
use concorde_exotic::flow::{Func, solve_jacobi, synthetic};
use concorde_hw::ane::Ane;

#[test]
fn tiles_equal_twin() {
    let p = synthetic(64, 8, 32, 12);
    let ane = Ane::open().expect("engine");
    for s in [
        Shape { n: 8, f: 32, r: 8, t: 64, batched: true },
        Shape { n: 64, f: 32, r: 8, t: 8, batched: true },
        Shape { n: 64, f: 32, r: 3, t: 2, batched: false },
    ] {
        let fs: Vec<&Func> = p.funcs.iter().take(s.funcs_per_call()).collect();
        let prog = compile(&ane, s).expect("compile");
        let w = |i: usize| -> &mut [u16] {
            let sf = &prog.inputs[i];
            // SAFETY: surface memory of `bytes` bytes, written only between calls.
            unsafe { std::slice::from_raw_parts_mut(sf.base() as *mut u16, sf.bytes / 2) }
        };
        pack_dense(&p, &fs, s, w(0), w(1), w(2));
        prog.eval().expect("eval");
        let o = &prog.outputs[0];
        // SAFETY: as above, after the call.
        let out = unsafe { std::slice::from_raw_parts(o.base() as *const u16, o.bytes / 2) };
        let mut got = vec![0u64; p.words()];
        unpack(&fs, s, out, &mut got);
        let mut want = vec![0u64; p.words()];
        for f in &fs {
            solve_jacobi(&p, f, &mut want, s.r as u32);
            let r = f.word0 as usize..(f.word0 + f.nb) as usize;
            assert_eq!(got[r.clone()], want[r], "{s:?}");
        }
    }
}
