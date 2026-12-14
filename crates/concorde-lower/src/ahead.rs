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
    /// The modules of `shards` shards and the starting context's scratch (what cannot be made is made later, where it
    /// was before).
    pub fn make(ctx: &concorde_gpu::MetalContext, shards: usize) -> Ahead {
        let _span = concorde_cpu::trace::span("lowering's shard modules and scratch (ahead)");
        let shard_modules = if shards > 1 {
            let caps = crate::shards::shard_caps(1 << 14, shards);
            (0..shards).map_while(|_| ModuleBuf::new(ctx, caps).ok()).collect()
        } else {
            vec![]
        };
        Ahead { shard_modules, scratch: Scratch::ahead(ctx, START_LEVELS).ok() }
    }
}
