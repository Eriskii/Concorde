//! The kernel sequence of one lex, encoded into a single command buffer.

use concorde_gpu::{CommandBatch, GpuBuffer, MetalContext};

use crate::lexer::Lexer;
use crate::output::LexOutput;
use crate::sym;

/// Tokens per range in the symbol ranking passes; matches `RANGE` in `intern.metal`.
pub(crate) const RANGE: u32 = 128;

pub(crate) struct Run<'a> {
    pub(crate) lexer: &'a Lexer,
    pub(crate) src: &'a GpuBuffer<u8>,
    pub(crate) n_files: usize,
    pub(crate) n_slots: usize,
    pub(crate) cap: usize,
    pub(crate) file_start: GpuBuffer<u32>,
    pub(crate) slot_lo: GpuBuffer<u32>,
    pub(crate) params: GpuBuffer<u32>,
    pub(crate) slot_s: GpuBuffer<u32>,
    pub(crate) slot_ce: GpuBuffer<u32>,
    pub(crate) slot_cnt: GpuBuffer<u32>,
    pub(crate) p1_exit: GpuBuffer<u32>,
    pub(crate) entry: GpuBuffer<u32>,
    pub(crate) bad: GpuBuffer<u32>,
    pub(crate) plan: GpuBuffer<u32>,
    pub(crate) tab_ref: GpuBuffer<u32>,
    pub(crate) tab_first: GpuBuffer<u32>,
    pub(crate) tab_id: GpuBuffer<u32>,
    pub(crate) tok_slot: GpuBuffer<u32>,
    pub(crate) range_cnt: GpuBuffer<u32>,
    pub(crate) out: LexOutput,
}

macro_rules! bind {
    ($b:expr; $($rest:tt)+) => {{ let mut _s: usize = 0; bind!(@m $b, _s; $($rest)+); let _ = _s; }};
    (@m $b:expr, $i:expr;) => {};
    (@m $b:expr, $i:expr; (bytes $v:expr) $(, $($rest:tt)*)?) => {
        $b.set_bytes($i, $v); $i += 1; bind!(@m $b, $i; $($($rest)*)?);
    };
    (@m $b:expr, $i:expr; (off $buf:expr, $off:expr) $(, $($rest:tt)*)?) => {
        $b.set_buffer_offset($i, $buf, $off); $i += 1; bind!(@m $b, $i; $($($rest)*)?);
    };
    (@m $b:expr, $i:expr; $buf:expr $(, $($rest:tt)*)?) => {
        $b.set_buffer($i, $buf); $i += 1; bind!(@m $b, $i; $($($rest)*)?);
    };
}

impl Run<'_> {
    pub(crate) fn into_output(self) -> LexOutput {
        let mut out = self.out;
        out.keep = vec![
            self.file_start, self.slot_lo, self.params, self.slot_s, self.slot_ce, self.slot_cnt,
            self.p1_exit, self.entry, self.bad, self.plan, self.tab_ref, self.tab_first,
            self.tab_id, self.tok_slot, self.range_cnt,
        ];
        out
    }

    /// One pass of the `lex_main` kernel; `mode` and the thread count are explained in `lex_kernels.metal`.
    fn lex_main(&self, ctx: &MetalContext, b: &CommandBatch, mode: u32, threads: usize) {
        b.bind_pipeline(ctx.pipeline("lex_main"));
        bind!(b; self.src, &self.lexer.unicode, &self.file_start, &self.slot_lo, &self.slot_s, &self.slot_ce,
            &self.slot_cnt, &self.p1_exit, &self.entry, &self.bad, &self.out.kind, &self.out.flags,
            &self.out.lo, &self.out.hi, &self.out.aux, &self.params, (bytes &mode), &self.out.status);
        b.dispatch_threads(threads, 32);
    }

    pub(crate) fn encode(&self, ctx: &MetalContext, b: &CommandBatch) {
        let lx = self.lexer;
        let cap = self.cap as u32;
        self.lex_main(ctx, b, 0, self.n_slots); // starts
        self.lex_main(ctx, b, 1, self.n_slots); // count
        self.lex_main(ctx, b, 2, self.n_files); // chain

        b.bind_pipeline(ctx.pipeline("lex_scan_tg")); // slot offsets scan
        bind!(b; &self.slot_cnt, (off &self.params, 4), (bytes &1u32), &self.out.n_tokens);
        b.dispatch_threadgroups(1, 1024);

        self.lex_main(ctx, b, 3, self.n_slots); // emit

        b.bind_pipeline(ctx.pipeline("lex_plan"));
        bind!(b; &self.out.n_tokens, &self.plan, (bytes &RANGE), &self.out.status, (bytes &(self.out.token_capacity as u32)));
        b.dispatch_threads(1, 1);

        b.bind_pipeline(ctx.pipeline("lex_tab_init"));
        bind!(b; &self.tab_ref, &self.tab_first, &self.tab_id, (bytes &cap));
        b.dispatch_threads(self.cap, 256);

        b.bind_pipeline(ctx.pipeline("lex_preseed"));
        bind!(b; self.src, &lx.pre_text, &lx.pre_off, &self.tab_ref, &self.tab_id,
            &self.out.sym_lo, &self.out.sym_hi, &self.out.status, (bytes &cap));
        b.dispatch_threads(sym::FIRST_DYNAMIC as usize, 64);

        b.bind_pipeline(ctx.pipeline("lex_intern_insert"));
        bind!(b; self.src, &lx.pre_text, &lx.pre_off, &self.out.kind, &self.out.hi, &self.out.aux,
            &self.out.n_tokens, &self.tab_ref, &self.tab_first, &self.tok_slot, &self.out.status, (bytes &cap));
        b.dispatch_threadgroups_indirect(&self.plan, 0, 256);

        b.bind_pipeline(ctx.pipeline("lex_rank_count"));
        bind!(b; &self.out.kind, &self.out.aux, &self.tok_slot, &self.tab_first, &self.tab_id,
            &self.out.n_tokens, &self.range_cnt);
        b.dispatch_threadgroups_indirect(&self.plan, 3, 256);

        b.bind_pipeline(ctx.pipeline("lex_scan_tg")); // rank scan
        bind!(b; &self.range_cnt, &self.out.n_tokens, (bytes &RANGE), (off &self.out.status, 4));
        b.dispatch_threadgroups(1, 1024);

        b.bind_pipeline(ctx.pipeline("lex_rank_assign"));
        bind!(b; &self.out.kind, &self.out.hi, &self.out.aux, &self.tok_slot, &self.tab_first, &self.tab_id,
            &self.out.n_tokens, &self.range_cnt, &self.out.sym_lo, &self.out.sym_hi);
        b.dispatch_threadgroups_indirect(&self.plan, 3, 256);

        b.bind_pipeline(ctx.pipeline("lex_intern_final"));
        bind!(b; &self.out.kind, &self.out.aux, &self.tok_slot, &self.tab_id, &self.out.n_tokens);
        b.dispatch_threadgroups_indirect(&self.plan, 0, 256);
    }
}
