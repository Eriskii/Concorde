//! Pre-allocated Metal columns (`Cols`, `Prefault`) and metadata (`Merged`, `local_rules`) for the spliced arena.

use crate::cfgattr::CfgAttrStats;
use crate::upload;
use concorde_cpu::FxMap;
use concorde_expand::arena::{NONE, k};
use concorde_expand::driver::Expander;
use concorde_gpu::{GpuBuffer, MetalContext};
use concorde_resolve::ModFile;

/// The six arena columns and the node flags, allocated at an upper bound (the expander's arena) and filled by
/// `splice`.
pub struct Cols {
    pub head: GpuBuffer<u32>,
    pub parent: GpuBuffer<u32>,
    pub size: GpuBuffer<u32>,
    pub tok_lo: GpuBuffer<u32>,
    pub tok_hi: GpuBuffer<u32>,
    pub payload: GpuBuffer<u32>,
    /// `flag::*` per node.
    pub flags: GpuBuffer<u32>,
}

impl Cols {
    pub fn alloc(ctx: &MetalContext, cap: usize) -> Result<Cols, String> {
        let a = || ctx.alloc_buffer::<u32>(cap);
        Ok(Cols { head: a()?, parent: a()?, size: a()?, tok_lo: a()?, tok_hi: a()?, payload: a()?, flags: a()? })
    }

    pub fn cap(&self) -> usize {
        self.head.len()
    }

    pub fn columns(&self) -> Vec<&GpuBuffer<u32>> {
        vec![&self.head, &self.parent, &self.size, &self.tok_lo, &self.tok_hi, &self.payload, &self.flags]
    }

    /// Touches the first `n` elements of every column, so the page faults happen on the calling thread now.
    /// Splits the seven disjoint Metal buffers across two threads on wide machines to halve prefault wall time
    /// without VM-object lock contention.
    pub fn prefault(&mut self, n: usize) {
        let parallel = !concorde_cpu::is_beside()
            && concorde_cpu::Capabilities::global().cpu_threads >= 8
            && n >= (1 << 16);
        if parallel {
            let (head, parent, size, tok_lo, tok_hi, payload, flags) = (
                self.head.as_mut_slice(),
                self.parent.as_mut_slice(),
                self.size.as_mut_slice(),
                self.tok_lo.as_mut_slice(),
                self.tok_hi.as_mut_slice(),
                self.payload.as_mut_slice(),
                self.flags.as_mut_slice(),
            );
            std::thread::scope(|s| {
                s.spawn(move || {
                    for col in [tok_hi, payload, flags] {
                        upload::touch(col, n);
                    }
                });
                for col in [head, parent, size, tok_lo] {
                    upload::touch(col, n);
                }
            });
        } else {
            for c in [
                &mut self.head,
                &mut self.parent,
                &mut self.size,
                &mut self.tok_lo,
                &mut self.tok_hi,
                &mut self.payload,
                &mut self.flags,
            ] {
                upload::touch(c.as_mut_slice(), n);
            }
        }
    }
}

struct SendCols(Cols);
// SAFETY: Metal buffers are thread-safe objects; the memory is only touched by one thread at a time here.
unsafe impl Send for SendCols {}

/// `Cols::prefault` running on a thread of its own.
pub struct Prefault(std::thread::JoinHandle<SendCols>);

impl Cols {
    /// Prefaults the first `n` elements of every column on a helper thread (during the expansion).
    pub fn prefault_async(self, n: usize) -> Prefault {
        let c = SendCols(self);
        Prefault(std::thread::spawn(move || {
            let mut c = c;
            c.0.prefault(n);
            c
        }))
    }
}

impl Prefault {
    pub fn join(self) -> Cols {
        self.0.join().expect("prefault thread panicked").0
    }
}

/// What is known about the merged arena besides its columns (`Cols`, which the later stages take over).
pub struct Merged {
    /// Nodes.
    pub n: usize,
    /// Old node (expander arena) of each new node; `new_of` is its inverse.
    pub old: Vec<u32>,
    /// Per compact crate id: `[lo, hi)` of its nodes and its root `FILE`.
    pub range: Vec<(u32, u32)>,
    pub root: Vec<u32>,
    /// Every emitted file root, in order, with its load file index.
    pub files: Vec<(u32, u32)>,
    pub mod_files: Vec<ModFile>,
    pub n_dead_dropped: usize,
    /// `cfg_attr` applied to the emitted rows (`cfgattr::row`).
    pub cfg_attr: CfgAttrStats,
    /// Some body was emitted (`Cols::flags` marks its nodes).
    pub bodies: bool,
    /// The leaves (`FN_BODY`, `CONST_INIT`) a body was emitted under, ascending.
    pub body_leaves: Vec<u32>,
    /// Type paths and trait bounds under those leaves and outside every item-free body subtree: a bound on the
    /// records of the body resolver's header pass (`Resolved::body_heads_begin`).
    pub head_cap: usize,
    /// New node of the definition of every `macro` (2.0, opaque) macro that was emitted (`inputs::ctx_tables`).
    pub opaque_defs: FxMap<u32, u32>,
    /// New node of the definition of every `macro_rules!` declared inside a body that was emitted (`local_rules`;
    /// `inputs::ctx_tables`: where such a macro's body sees the locals).
    pub local_rules_defs: FxMap<u32, u32>,
}

impl Merged {
    /// Old node to new node, `NONE` if dropped (`n_old` nodes in the expander's arena).
    pub fn new_of(&self, n_old: usize) -> Vec<u32> {
        let mut v = vec![NONE; n_old];
        for (new, &old) in self.old.iter().enumerate() {
            v[old as usize] = new as u32;
        }
        v
    }
}

/// The definitions (expander nodes) of the `macro_rules!` declared inside a body (`FN_BODY`, `CONST_INIT`): their
/// expansions see the locals in scope where they are declared (`inputs::ctx_tables`). Each walk up is bounded by the
/// arena size.
pub fn local_rules(ex: &Expander) -> Vec<u32> {
    let a = &ex.arena;
    let in_body = |node: u32| {
        let mut p = a.parent[node as usize];
        for _ in 0..a.len() {
            if p == NONE {
                return false;
            }
            if matches!(a.kind(p as usize), k::FN_BODY | concorde_syntax::ast::CONST_INIT) {
                return true;
            }
            p = a.parent[p as usize];
        }
        false
    };
    ex.macros
        .iter()
        .filter(|mi| mi.def_node != NONE && a.kind(mi.def_node as usize) == k::MACRO_RULES && in_body(mi.def_node))
        .map(|mi| mi.def_node)
        .collect()
}
