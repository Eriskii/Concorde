//! Lowering what is queued (`Drain`), with the trap stubs of what fails.

use super::{Opts, Span, Stats, Stub, class_of, describe, is_user};
use crate::R;
use crate::cx::Cx;
use crate::fx::Fx;
use crate::inst::Key;
use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::cpu::StencilCheck;
use concorde_codegen::ir::{FuncId, ModuleBuf};

/// `Prologue; Trap` (plus the empty trailing block every function ends with). With `CONCORDE_STUB_TRACE=1` (a debugging
/// aid, off by default) the stub first writes `concorde stub: <name>` to stderr.
fn stub(cx: &mut Cx, m: &mut ModuleBuf, fid: FuncId, name: &str) {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let trace = *TRACE.get_or_init(|| std::env::var_os("CONCORDE_STUB_TRACE").is_some_and(|v| v == "1"));
    let msg = format!("concorde stub: {name}\n");
    let off = if trace { Some(cx.rodata(m, msg.as_bytes())) } else { None };
    let imp = if trace { Some(cx.import_c(m, "write")) } else { None };
    let mut b = FuncBuilder::new(m, fid, 0);
    if let (Some(off), Some(imp)) = (off, imp) {
        use concorde_codegen::opcodes::*;
        let fd = b.konst_new(TY_I64, 2);
        let p = b.slot(TY_PTR);
        b.global_addr(p, true, off);
        let n = b.konst_new(TY_I64, msg.len() as u64);
        b.op(OP_ARG, TY_I64, 0, 0, fd, 0);
        b.op(OP_ARG, TY_PTR, 1, 0, p, 0);
        b.op(OP_ARG, TY_I64, 2, 0, n, 0);
        b.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, 0);
    }
    b.trap();
    b.block();
    b.finish();
}

pub(crate) struct Drain {
    pub qi: usize,
    pub statics_done: usize,
    pub phase_a: bool,
    pub stencils: StencilCheck,
}

impl Drain {
    /// Lowers queued instances (and the initializers of newly referenced statics) until the queue is empty.
    pub(crate) fn run(&mut self, cx: &mut Cx<'_>, m: &mut ModuleBuf, opts: &Opts, st: &mut Stats) -> R<()> {
        loop {
            while self.qi < cx.queue.len() {
                let key = cx.queue[self.qi].clone();
                self.qi += 1;
                let fid = cx
                    .fids
                    .get(&key)
                    .copied()
                    .ok_or_else(|| format!("lowering: queued key {} not declared in fids", describe(cx, &key)))?;
                cx.cur_fn = fid.0;
                let saved = (m.n_ops, m.n_blocks, m.bound_words);
                let log_at = |cx: &Cx| cx.refs.as_ref().map_or(0, |r| r.log.len() as u32);
                let log0 = log_at(cx);
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Fx::lower_key(cx, m, &key, fid)));
                let err = match r {
                    Ok(Ok(())) => self.stencils.first_missing(&m.ops()[saved.0..]).map(|i| {
                        let op = m.ops()[saved.0 + i];
                        format!("no stencil for op code {} type {} variant {}", op.code, op.ty, op.flags & 7)
                    }),
                    Ok(Err(e)) => Some(e),
                    Err(p) => {
                        let msg = p
                            .downcast_ref::<String>()
                            .cloned()
                            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                        Some(format!("lowerer panicked: {}", msg.unwrap_or_default()))
                    }
                };
                let c = class_of(cx, &key);
                let log = (log0, log_at(cx));
                let span = |m: &ModuleBuf, stubbed| Span {
                    fid: fid.0,
                    ops: (saved.0 as u32, m.n_ops as u32),
                    blocks: (saved.1 as u32, m.n_blocks as u32),
                    class: c as u8,
                    stubbed,
                    log,
                };
                let Some(e) = err else {
                    st.ok[c] += 1;
                    st.spans.push(span(m, false));
                    continue;
                };
                let user = is_user(cx, &key);
                if user && !opts.keep_going {
                    return Err(format!("lowering {}: {e}", describe(cx, &key)));
                }
                let hi_blk = m.n_blocks.min(m.block_first_op.len());
                if saved.1 < hi_blk {
                    m.block_first_op.as_mut_slice()[saved.1..hi_blk].fill(0);
                }
                (m.n_ops, m.n_blocks, m.bound_words) = saved;
                let name = describe(cx, &key);
                if m.n_ops + 16 > m.ops.len() || m.n_blocks + 2 > m.block_first_op.len() {
                    return Err(format!(
                        "lowering {name}: IR op/block capacity ({}/{}) exceeded while stubbing: {e}",
                        m.ops.len(),
                        m.block_first_op.len()
                    ));
                }
                stub(cx, m, fid, &name);
                st.spans.push(span(m, true));
                st.stubbed[c] += 1;
                st.stubs.push(Stub { class: c, reason: e, reachable: self.phase_a, user, name, fid: fid.0 });
            }
            if self.statics_done == cx.static_list.len() {
                return Ok(());
            }
            for i in self.statics_done..cx.static_list.len() {
                let def = cx.static_list[i].0;
                let skey = Key::item(def, vec![]);
                if !cx.fids.contains_key(&skey) && m.n_funcs >= m.func_first_op.len() {
                    return Err(format!(
                        "lowering: function capacity ({}) exceeded while queueing static {}",
                        m.func_first_op.len(),
                        cx.path_str(def)
                    ));
                }
                cx.func_id(m, skey);
            }
            self.statics_done = cx.static_list.len();
        }
    }
}
