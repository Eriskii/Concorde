//! What lowering would allocate before it lowers anything, made ahead by its caller while the bodies are checked
//! (`Env::ahead`): the shards' modules, and the scratch modules and interpreter stacks of the starting context's first
//! const evaluations (the thread-locals' initial values). Made on the shards' threads and in the start, they would be on
//! the critical path between the check and the shards (Metal allocations and their first page faults).

use crate::ceval::Scratch;
use concorde_codegen::ir::ModuleBuf;

/// How deep the starting context's const evaluations nest (std's `DTORS` three levels: `RefCell::new`, `Vec::new`).
const START_LEVELS: usize = 4;

#[derive(Default)]
pub struct Ahead {
    /// Modules of `shards::shard_caps`, one per shard (a shard whose base does not fit makes its own).
    pub(crate) shard_modules: Vec<ModuleBuf>,
    /// The starting context's const evaluation scratch.
    pub(crate) scratch: Option<Scratch>,
}

impl Ahead {
    /// The modules of `shards` shards (with their initial op/block pages prefaulted off the critical path so shards
    /// don't contend on macOS `vm_map_lock` at `t = 0`) and the starting context's scratch.
    pub fn make(ctx: &concorde_gpu::MetalContext, shards: usize) -> Ahead {
        Self::make_for(ctx, shards, 1)
    }

    /// Like `make`, sizing per-shard virtual capacities for a graph with `n_roots` roots (`shards::shard_caps_for`).
    pub fn make_for(ctx: &concorde_gpu::MetalContext, shards: usize, n_roots: usize) -> Ahead {
        Self::make_for_world(ctx, shards, n_roots, 0)
    }

    /// Like `make_for`, also taking the linked world's total def count `n_defs` (`shards::shard_caps_for_world`) so
    /// `main_only_lower` (`n_roots == 0`) uses lean `MAIN_ONLY_*` (`-414 MiB` Metal buffers) on `<= 200k`-def worlds
    /// while scaling up front for `selfhost` (`~260k` defs) and `bevy` (`~750k` defs) with zero reallocation.
    pub fn make_for_world(
        ctx: &concorde_gpu::MetalContext,
        shards: usize,
        n_roots: usize,
        n_defs: usize,
    ) -> Ahead {
        const PAGE: usize = 16 << 10;
        let lean_main_only = n_roots == 0 && n_defs <= crate::shards::MAIN_ONLY_MAX_DEFS;
        let (prefault_ops_bytes, prefault_blks_bytes) = if lean_main_only {
            (64 << 10, 16 << 10)
        } else {
            (256 << 10, 64 << 10)
        };
        let _span = concorde_cpu::trace::span("lowering's shard modules and scratch (ahead)");
        let shard_modules = if shards > 1 {
            let caps = crate::shards::shard_caps_for_world_budgeted(1 << 14, shards, n_roots, n_defs);
            (0..shards)
                .map_while(|_| {
                    let mut m = ModuleBuf::new(ctx, caps).ok()?;
                    let ops = m.ops.as_mut_slice();
                    let n_ops = ops.len().min(prefault_ops_bytes / std::mem::size_of::<concorde_codegen::ir::Op>());
                    let step = PAGE / std::mem::size_of::<concorde_codegen::ir::Op>();
                    for o in ops[..n_ops].iter_mut().step_by(step) {
                        *o = Default::default();
                    }
                    let blks = m.block_first_op.as_mut_slice();
                    let n_blks = blks.len().min(prefault_blks_bytes / std::mem::size_of::<u32>());
                    for b in blks[..n_blks].iter_mut().step_by(PAGE / std::mem::size_of::<u32>()) {
                        *b = 0;
                    }
                    Some(m)
                })
                .collect()
        } else {
            vec![]
        };
        Ahead { shard_modules, scratch: Scratch::ahead(ctx, START_LEVELS).ok() }
    }
}
