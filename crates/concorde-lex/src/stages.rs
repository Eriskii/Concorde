//! The kernel sequence of one lex, as stages that can run fused in one command buffer or one per command buffer.

use concorde_gpu::{CommandBatch, GpuBuffer, MetalContext};

use crate::lexer::Lexer;
use crate::output::LexOutput;
use crate::sym;

/// Tokens per range in the symbol ranking passes; matches `RANGE` in `intern.metal`.
pub(crate) const RANGE: u32 = 128;

#[derive(Clone, Copy)]
pub(crate) enum Stage {
    Starts,
    Count,
    Chain,
    FileScan,
    Emit,
    Plan,
    TableInit,
    Preseed,
    Insert,
    RankCount,
    RankScan,
    RankAssign,
    Final,
}

pub(crate) const STAGES: [Stage; 13] = [
    Stage::Starts,
    Stage::Count,
    Stage::Chain,
    Stage::FileScan,
    Stage::Emit,
    Stage::Plan,
    Stage::TableInit,
    Stage::Preseed,
    Stage::Insert,
    Stage::RankCount,
    Stage::RankScan,
    Stage::RankAssign,
    Stage::Final,
];

impl Stage {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Stage::Starts => "lex_starts",
            Stage::Count => "lex_p1 (count)",
            Stage::Chain => "lex_chain",
            Stage::FileScan => "slot offsets scan",
            Stage::Emit => "lex_emit",
            Stage::Plan => "plan",
            Stage::TableInit => "symtab init",
            Stage::Preseed => "symtab preseed",
            Stage::Insert => "intern insert",
            Stage::RankCount => "rank count",
            Stage::RankScan => "rank scan",
            Stage::RankAssign => "rank assign",
            Stage::Final => "intern final",
        }
    }
}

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

impl Run<'_> {
    pub(crate) fn into_output(self) -> LexOutput {
        let mut out = self.out;
        out.keep = vec![
            self.file_start,
            self.slot_lo,
            self.params,
            self.slot_s,
            self.slot_ce,
            self.slot_cnt,
            self.p1_exit,
            self.entry,
            self.bad,
            self.plan,
            self.tab_ref,
            self.tab_first,
            self.tab_id,
            self.tok_slot,
            self.range_cnt,
        ];
        out
    }

    /// One pass of the `lex_main` kernel; `mode` and the thread count are explained in `lex_kernels.metal`.
    fn lex_main(&self, ctx: &MetalContext, b: &CommandBatch, mode: u32, threads: usize) {
        b.bind_pipeline(ctx.pipeline("lex_main"));
        b.set_buffer(0, self.src);
        b.set_buffer(1, &self.lexer.unicode);
        b.set_buffer(2, &self.file_start);
        b.set_buffer(3, &self.slot_lo);
        b.set_buffer(4, &self.slot_s);
        b.set_buffer(5, &self.slot_ce);
        b.set_buffer(6, &self.slot_cnt);
        b.set_buffer(7, &self.p1_exit);
        b.set_buffer(8, &self.entry);
        b.set_buffer(9, &self.bad);
        b.set_buffer(10, &self.out.kind);
        b.set_buffer(11, &self.out.flags);
        b.set_buffer(12, &self.out.lo);
        b.set_buffer(13, &self.out.hi);
        b.set_buffer(14, &self.out.aux);
        b.set_buffer(15, &self.params);
        b.set_bytes(16, &mode);
        b.set_buffer(17, &self.out.status);
        b.dispatch_threads(threads, 32);
    }

    pub(crate) fn encode_stage(&self, ctx: &MetalContext, b: &CommandBatch, stage: Stage) -> Result<(), String> {
        let lx = self.lexer;
        let slots = |name: &str| {
            b.bind_pipeline(ctx.pipeline(name));
        };
        let cap = self.cap as u32;
        match stage {
            Stage::Starts => self.lex_main(ctx, b, 0, self.n_slots),
            Stage::Count => self.lex_main(ctx, b, 1, self.n_slots),
            Stage::Chain => self.lex_main(ctx, b, 2, self.n_files),
            Stage::FileScan => {
                slots("lex_scan_tg");
                b.set_buffer(0, &self.slot_cnt);
                b.set_buffer_offset(1, &self.params, 4);
                b.set_bytes(2, &1u32);
                b.set_buffer(3, &self.out.n_tokens);
                b.dispatch_threadgroups(1, 1024);
            }
            Stage::Emit => self.lex_main(ctx, b, 3, self.n_slots),
            Stage::Plan => {
                slots("lex_plan");
                b.set_buffer(0, &self.out.n_tokens);
                b.set_buffer(1, &self.plan);
                b.set_bytes(2, &RANGE);
                b.set_buffer(3, &self.out.status);
                b.set_bytes(4, &(self.out.token_capacity as u32));
                b.dispatch_threads(1, 1);
            }
            Stage::TableInit => {
                slots("lex_tab_init");
                b.set_buffer(0, &self.tab_ref);
                b.set_buffer(1, &self.tab_first);
                b.set_buffer(2, &self.tab_id);
                b.set_bytes(3, &cap);
                b.dispatch_threads(self.cap, 256);
            }
            Stage::Preseed => {
                slots("lex_preseed");
                b.set_buffer(0, self.src);
                b.set_buffer(1, &lx.pre_text);
                b.set_buffer(2, &lx.pre_off);
                b.set_buffer(3, &self.tab_ref);
                b.set_buffer(4, &self.tab_id);
                b.set_buffer(5, &self.out.sym_lo);
                b.set_buffer(6, &self.out.sym_hi);
                b.set_buffer(7, &self.out.status);
                b.set_bytes(8, &cap);
                b.dispatch_threads(sym::FIRST_DYNAMIC as usize, 64);
            }
            Stage::Insert => {
                slots("lex_intern_insert");
                b.set_buffer(0, self.src);
                b.set_buffer(1, &lx.pre_text);
                b.set_buffer(2, &lx.pre_off);
                b.set_buffer(3, &self.out.kind);
                b.set_buffer(4, &self.out.hi);
                b.set_buffer(5, &self.out.aux);
                b.set_buffer(6, &self.out.n_tokens);
                b.set_buffer(7, &self.tab_ref);
                b.set_buffer(8, &self.tab_first);
                b.set_buffer(9, &self.tok_slot);
                b.set_buffer(10, &self.out.status);
                b.set_bytes(11, &cap);
                b.dispatch_threadgroups_indirect(&self.plan, 0, 256);
            }
            Stage::RankCount => {
                slots("lex_rank_count");
                b.set_buffer(0, &self.out.kind);
                b.set_buffer(1, &self.out.aux);
                b.set_buffer(2, &self.tok_slot);
                b.set_buffer(3, &self.tab_first);
                b.set_buffer(4, &self.tab_id);
                b.set_buffer(5, &self.out.n_tokens);
                b.set_buffer(6, &self.range_cnt);
                b.dispatch_threadgroups_indirect(&self.plan, 3, 256);
            }
            Stage::RankScan => {
                slots("lex_scan_tg");
                b.set_buffer(0, &self.range_cnt);
                b.set_buffer(1, &self.out.n_tokens);
                b.set_bytes(2, &RANGE);
                b.set_buffer_offset(3, &self.out.status, 4);
                b.dispatch_threadgroups(1, 1024);
            }
            Stage::RankAssign => {
                slots("lex_rank_assign");
                b.set_buffer(0, &self.out.kind);
                b.set_buffer(1, &self.out.hi);
                b.set_buffer(2, &self.out.aux);
                b.set_buffer(3, &self.tok_slot);
                b.set_buffer(4, &self.tab_first);
                b.set_buffer(5, &self.tab_id);
                b.set_buffer(6, &self.out.n_tokens);
                b.set_buffer(7, &self.range_cnt);
                b.set_buffer(8, &self.out.sym_lo);
                b.set_buffer(9, &self.out.sym_hi);
                b.dispatch_threadgroups_indirect(&self.plan, 3, 256);
            }
            Stage::Final => {
                slots("lex_intern_final");
                b.set_buffer(0, &self.out.kind);
                b.set_buffer(1, &self.out.aux);
                b.set_buffer(2, &self.tok_slot);
                b.set_buffer(3, &self.tab_id);
                b.set_buffer(4, &self.out.n_tokens);
                b.dispatch_threadgroups_indirect(&self.plan, 0, 256);
            }
        }
        Ok(())
    }
}
