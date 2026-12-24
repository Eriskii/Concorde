//! Kernel loop budgets and per-command-buffer fuel pools (GPU safety rule 0; `shaders/fuel.metal`).
//!
//! Every kernel loop belongs to a site (`SITES`) with a class budget; every looping kernel also has a per-thread cap
//! (`KERNELS`) and prepays steps from its command buffer's pool (`GROUPS`). `Submit::fit` splits command buffers to
//! stay within `safety::TARGET_MS`; a tight run that exhausts fuel retries once with `Limits::wide` caps/pools.

use concorde_gpu::safety;

/// A loop class and its budget (steps one thread may take in one loop).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Up, Kids, Nodes, List, Toks, Bytes, Probe, Bin, Assoc, Supers, Match, Impls,
}

impl Class {
    pub const fn budget(self) -> u32 {
        match self {
            // As concorde-resolve's `fuel::UP`: legal input nests as deep as its longest expression chain.
            Class::Up | Class::Kids | Class::Nodes | Class::List | Class::Toks | Class::Bytes => 1 << 16,
            Class::Probe => 1 << 12,
            Class::Bin => 40,
            Class::Assoc | Class::Supers => 1024,
            Class::Match => 4096,
            Class::Impls => 1 << 18,
        }
    }
}

use Class::*;

/// Every loop site of the shaders, in id order: site `i` is `FS_<name>` = i, its budget `FB_<name>`.
pub const SITES: &[(&str, Class)] = &[
    // intern.metal
    ("TY_PROBE", Probe), ("LIST_HASH", List), ("LS_PROBE", Probe), ("LIST_CMP", List), ("LIST_COPY", List),
    // common.metal
    ("ALIVE", Up), ("FIND_CHILD", Kids), ("OWN_GENERICS", Kids), ("OWN_PARAMS", Nodes), ("OWNER_UP", Up),
    ("LAST_CHILD", Kids),
    // prep.metal, attrs.metal, generics.metal
    ("TRAIT_PATH", Kids), ("GEN_RANK", Kids), ("ATTR_TOKS", Toks), ("PUSH_PARAMS", Kids), ("IDENT_PAD", List),
    // assoc.metal
    ("ASSOC_BIN", Bin), ("SUPER_KIDS", Kids), ("SUPER_WHERE", Kids), ("SUPER_WHERE_TY", Kids),
    ("SUPER_WHERE_BOUND", Kids), ("ASSOC_SEARCH", Assoc), ("PB_KIDS", Kids), ("PB_WHERE", Kids),
    ("PB_WHERE_TY", Kids), ("PB_WHERE_BOUND", Kids),
    // kids.metal
    ("PARAM_NODE", Kids), ("IMPL_SELF", Kids), ("SEG_ARGS", Kids), ("DEFAULTS", List), ("NTH_SEG", Kids),
    ("NSEG", Kids), ("ALIAS_BODY", Kids), ("IMPL_TRAIT", Kids), ("KIDS_TY", Kids), ("KIDS_PAREN_SEG", Kids),
    ("KIDS_ARRAY", Kids), ("DYN_BOUNDS", Kids), ("DYN_BINDINGS", Kids), ("DYN_ARGS", Kids), ("DYN_TERM", Kids),
    ("BOUND_SELF", Kids), ("SELF_TYPED", Kids), ("SIG_PARAMS", Kids), ("SIG_RET", Kids),
    // inst.metal, leaf.metal
    ("INST_BODY", Kids), ("INST_BIN", Bin), ("INST_COPY", Nodes), ("INST_KIDS", List), ("INST_PARAMS", Kids),
    ("INST_SCAN", Nodes), ("LIT_BYTES", Bytes), ("SIG_VARIADIC", Kids),
    // lower.metal
    ("CONST_PARAM", Kids), ("READY", List), ("DYN_KIDS", List), ("DYN_PRINCIPAL_ARGS", List), ("TUPLE", List),
    ("FN_INPUTS", List), ("TRAIT_ARGS", List), ("PROJ_ENV", List), ("PROJ_HOPS", List), ("PROJ_ARGS", List),
    ("PROJ_BACK", List), ("PROJ_OWN_ARGS", List), ("ADT_DEFAULTS", List), ("ADT_ARGS", List),
    // preds.metal
    ("SZ_BOUNDS", Kids), ("SZ_WHERE", Kids), ("SZ_WHERE_TY", Kids), ("SZ_WHERE_BOUND", Kids), ("SUPERS", Supers),
    ("PRED_WHERE_SELF", Kids), ("PRED_ARGS", Kids), ("PRED_TERM", Kids), ("PRED_PROJ_ARGS", List),
    ("PRED_CONST_TY", Kids),
    // index.metal
    ("IMPL_KIDS", Kids), ("IMPL_ITEMS", Kids), ("MATCH", Match), ("SPEC_IMPLS", Impls),
    // binder.metal
    ("BND_SCAN", Nodes), ("BND_KIDS", Kids), ("BND_UP", Up), ("BND_ELIDE", Nodes), ("BND_RANK", List), ("BND_GEN", Kids),
];

/// The id of the site named `name` (panics if there is none).
pub fn site(name: &str) -> usize {
    SITES.iter().position(|s| s.0 == name).unwrap_or_else(|| panic!("no fuel site {name}"))
}

/// Per-thread caps `(name, tight, wide)` for every looping kernel (`TY_K_<name>`, `TY_CAP_<name>`).
pub const KERNELS: &[(&str, u32, u32)] = &[
    ("ty_insert", 1 << 6, FLAT),
    ("ls_insert", 1 << 9, FLAT),
    ("ls_assign", 1 << 8, FLAT),
    ("ty_attrs", 1 << 6, FLAT),
    ("ty_gen_owners", 1 << 10, FLAT),
    ("ty_gen_params", 1 << 8, FLAT),
    ("ty_classify", 1 << 8, WALK + FLAT),
    ("ty_wscatter", 1 << 6, FLAT),
    ("ty_leaf_info", 1 << 8, FLAT),
    ("ty_kids_count", 1 << 11, NESTED),
    ("ty_kids_emit", 1 << 11, NESTED),
    ("ty_inst_size", 1 << 10, FLAT),
    ("ty_inst_copy", 1 << 8, NESTED),
    ("ty_ident_req", 1 << 10, FLAT),
    ("ty_step_a", 1 << 9, FLAT),
    ("ty_pred_count", 1 << 12, NESTED),
    ("ty_pred_emit", 1 << 12, NESTED),
    ("ix_rec", NESTED, NESTED),
    ("ix_spec", 1 << 12, NESTED),
    ("ty_binder", 1 << 9, NESTED),
];

/// Wide cap classes: sequential loops, nested loops, and parent-chain walks to the root.
pub const FLAT: u32 = 1 << 12;
pub const NESTED: u32 = 1 << 14;
pub const WALK: u32 = 1 << 16;

/// Dispatch groups a command buffer can be split between (`Submit::fit`), with std-graph step counts.
pub struct Group {
    pub name: &'static str,
    pub kernels: &'static [&'static str],
    pub steps: u64,
}

pub const PREP_INIT: Group = Group { name: "preparation init", kernels: &["ty_attrs"], steps: 600_000 };
pub const PREP_CLASSIFY: Group =
    Group { name: "preparation classify", kernels: &["ty_classify"], steps: 5_674_416 };
pub const PREP_B: Group = Group {
    name: "W nodes and kids",
    kernels: &["ty_gen_owners", "ty_gen_params", "ty_wscatter", "ty_kids_count", "ty_kids_emit", "ty_leaf_info"],
    steps: 3_348_537,
};
/// The first instance round, and the later ones (which copy only what nests: 60k and 14 steps on std, so a quarter of
/// the first round's).
pub const INST: Group =
    Group { name: "an instance round", kernels: &["ty_inst_size", "ty_inst_copy"], steps: 1_029_187 };
pub const INST_LATER: Group =
    Group { name: "a later instance round", kernels: &["ty_inst_size", "ty_inst_copy"], steps: 1_029_187 / 4 };
/// The binder signatures (`binder.rs`): two passes of `ty_binder` over the holder W nodes and their lists' interning
/// round.
pub const BINDERS: Group =
    Group { name: "binder signatures", kernels: &["ty_binder", "ty_binder", "ls_insert", "ls_assign"], steps: 11_126 };
pub const GENERICS: Group = Group {
    name: "generics",
    kernels: &["ls_insert", "ls_assign", "ty_insert", "ty_ident_req", "ls_insert", "ls_assign"],
    steps: 817_638,
};
/// Lowering rounds per group (`ROUND_GROUP`).
pub const ROUNDS_PER_GROUP: usize = 4;
const FOUR_ROUNDS: &[&str] = &[
    "ty_step_a", "ls_insert", "ls_assign", "ty_insert",
    "ty_step_a", "ls_insert", "ls_assign", "ty_insert",
    "ty_step_a", "ls_insert", "ls_assign", "ty_insert",
    "ty_step_a", "ls_insert", "ls_assign", "ty_insert",
];
/// The first four lowering rounds of a run, and later ones (190k, 1.4k and 63 steps on std: a quarter of the first's).
pub const ROUND_GROUP: Group = Group { name: "four lowering rounds", kernels: FOUR_ROUNDS, steps: 1_930_194 };
pub const ROUND_LATER: Group = Group { name: "four later lowering rounds", kernels: FOUR_ROUNDS, steps: 1_930_194 / 4 };
pub const PREDS: Group = Group {
    name: "predicates",
    kernels: &["ty_pred_count", "ty_pred_emit", "ls_insert", "ls_assign", "ty_insert"],
    steps: 427_411,
};
pub const INDEX: Group = Group { name: "impl index", kernels: &["ix_rec", "ix_spec"], steps: 460_417 };
/// Every group, in the order a run encodes them.
pub const GROUPS: [&Group; 11] = [
    &PREP_INIT, &PREP_CLASSIFY, &PREP_B, &INST, &INST_LATER, &BINDERS, &GENERICS, &ROUND_GROUP, &ROUND_LATER, &PREDS,
    &INDEX,
];

/// The arena of the std graph with every body, which the steps of `GROUPS` were measured on.
pub const STD_NODES: u64 = 2_506_508;
/// What a pool holds over what the std graph took (a wide run's: `WIDE` times more).
pub const MARGIN: u64 = 4;
pub const WIDE: u64 = 4;
/// The smallest share of a group.
pub const MIN_SHARE: u64 = 1 << 12;
/// The pool of a command buffer committed without `Interner::end_buffer` (the interner's own tests): 4.4 ms.
pub const DEFAULT_POOL: u64 = 1 << 22;

impl Group {
    /// Its share of a pool on an arena of `nodes` nodes (`wide`: a wide run's).
    pub fn share(&self, nodes: u64, wide: bool) -> u64 {
        let m = if wide { MARGIN * WIDE } else { MARGIN };
        (m * self.steps).saturating_mul(nodes.max(1)).div_ceil(STD_NODES).max(MIN_SHARE)
    }

    /// The caps of its looping dispatches.
    pub fn caps(&self, wide: bool) -> Vec<u64> {
        self.kernels.iter().map(|k| cap(k, wide) as u64).collect()
    }
}

/// Max pool per command buffer (`< safety::POOL_MAX`) and max steps prepaid per thread chunk (`TY_CHUNK`).
pub const POOL_MAX: u64 = (1 << 30) - 1;
pub const CHUNK: u32 = 4;

/// The index of looping kernel `name` in `KERNELS` (panics if it is not one).
pub fn kernel(name: &str) -> usize {
    KERNELS.iter().position(|k| k.0 == name).unwrap_or_else(|| panic!("{name} is not a looping kernel (fuel::KERNELS)"))
}

/// The per-thread cap of looping kernel `name` (`wide`: in a wide run).
pub fn cap(name: &str, wide: bool) -> u32 {
    let k = KERNELS[kernel(name)];
    if wide { k.2 } else { k.1 }
}

/// Worst-case ms of a command buffer with these looping caps and `pool` steps (conservative branchy class).
pub fn buffer_ms(caps: &[u64], pool: u64) -> f64 {
    safety::branchy_buffer_ms(caps, 0, pool)
}

/// Max pool a command buffer with `caps` may hold within `safety::TARGET_MS`.
pub fn room(caps: &[u64]) -> u64 {
    let ms = (safety::TARGET_MS - buffer_ms(caps, 0)).max(0.0);
    ((ms * 1e3 * safety::STEPS_PER_US / safety::BRANCHY_DERATE) as u64).min(POOL_MAX)
}

/// Fuel buffer binding index and per-command-buffer region layout (256-byte aligned).
pub const BUF: usize = 30;
pub const W_OUT: usize = 0;
pub const W_SITE: usize = 1;
pub const W_POOL: usize = 2;
pub const W_POOL0: usize = 3;
pub const W_STOPPED: usize = 4;
pub const W_POOLV: usize = 5;
pub const W_STATS: usize = 8;
pub const W_KSTATS: usize = W_STATS + SITES.len();
pub const W_CAPS: usize = W_KSTATS + KERNELS.len();
pub const REGION: usize = (W_CAPS + KERNELS.len()).next_multiple_of(64);
pub const REGIONS: usize = 64;

/// Length of the fuel buffer.
pub fn words() -> usize {
    REGION * REGIONS
}

/// Shader fuel build options (defaults for production; `cap`/`kernel_cap`/`pool` for exhaustion tests).
#[derive(Clone, Copy, Debug, Default)]
pub struct FuelOpts {
    pub stats: bool,
    pub cap: Option<u32>,
    pub kernel_cap: Option<u32>,
    pub pool: Option<u32>,
}

impl FuelOpts {
    pub fn from_env() -> FuelOpts {
        FuelOpts {
            stats: std::env::var_os("CONCORDE_TY_FUEL_STATS").is_some_and(|v| v != "0"),
            ..FuelOpts::default()
        }
    }

    pub fn budget(&self, class: Class) -> u32 {
        self.cap.map_or(class.budget(), |c| class.budget().min(c))
    }

    pub fn cap_of(&self, cap: u32) -> u32 {
        self.kernel_cap.map_or(cap, |c| cap.min(c))
    }

    pub fn pool(&self) -> u32 {
        self.pool.map_or(POOL_MAX as u32, |p| p.clamp(1, POOL_MAX as u32))
    }
}

/// MSL `#define`s for fuel sites, kernel caps, region layout, and `concorde_gpu::safety::FUEL_MSL`.
pub fn defines(opts: &FuelOpts) -> String {
    let mut s = format!("#define TY_FUEL_STATS {}\n", opts.stats as u32);
    for (name, w) in [
        ("W_STATS", W_STATS), ("W_KSTATS", W_KSTATS), ("W_POOL", W_POOL), ("W_POOL0", W_POOL0),
        ("W_STOPPED", W_STOPPED), ("W_POOLV", W_POOLV), ("W_CAPS", W_CAPS),
    ] {
        s.push_str(&format!("#define TY_FUEL_{name} {w}u\n"));
    }
    s.push_str(&format!("#define TY_POOL {}u\n#define TY_CHUNK {CHUNK}u\n", opts.pool()));
    for (i, (name, class)) in SITES.iter().enumerate() {
        s.push_str(&format!("#define FS_{name} {i}u\n#define FB_{name} {}u\n", opts.budget(*class)));
    }
    for (i, (name, _, wide)) in KERNELS.iter().enumerate() {
        s.push_str(&format!("#define TY_K_{name} {i}u\n#define TY_CAP_{name} {}u\n", opts.cap_of(*wide)));
    }
    s.push_str(safety::FUEL_MSL);
    s
}

/// The regions of the fuel buffer.
fn all_regions(fuel: &[u32]) -> &[[u32; REGION]] {
    fuel.as_chunks::<REGION>().0
}

/// The regions of the fuel buffer that a command buffer started (`ty_fuel_init`).
fn regions(fuel: &[u32]) -> impl Iterator<Item = (usize, &[u32; REGION])> {
    all_regions(fuel).iter().enumerate().filter(|(_, r)| r[W_POOL0] != 0)
}

/// Loop exits that ran out of fuel in all command buffers, and the largest site id + 1 that did.
pub fn outs(fuel: &[u32]) -> (u64, u32) {
    all_regions(fuel).iter().fold((0, 0), |(n, s), r| (n + r[W_OUT] as u64, s.max(r[W_SITE])))
}

/// The words that start the error of a run that ran out of fuel (`check`): `pipeline.rs` runs it again with the wide
/// caps, once.
pub const FUEL_ERR: &str = "concorde-ty fuel:";

/// `Err` if a loop ran out of fuel or a command buffer's pool is empty in the run that wrote `fuel` (its results must
/// not be used).
pub fn check(fuel: &[u32]) -> Result<(), String> {
    let (n, site) = outs(fuel);
    let empty = regions(fuel).find(|(_, r)| r[W_POOL] == 0);
    if n == 0 && empty.is_none() {
        return Ok(());
    }
    let site = site.checked_sub(1).and_then(|s| SITES.get(s as usize));
    let at = site.map_or("?".to_string(), |(name, class)| format!("{name} ({class:?}, budget {})", class.budget()));
    let pool = empty.map_or(String::new(), |(k, r)| {
        format!(
            "; the fuel pool of command buffer {k} ({} steps) is empty: one of its threads reached its kernel's cap \
             (fuel::KERNELS) or its threads together took the whole pool",
            r[W_POOL0]
        )
    });
    Err(format!("{FUEL_ERR} {n} kernel loops ran out of fuel (GPU safety rule 0), last site {at}{pool}"))
}

/// The steps each started command buffer took from its pool, in order: `(region, taken, pool, stopped)`; `stopped` if
/// it started empty because the buffer before it ran out.
pub fn pools(fuel: &[u32]) -> Vec<(usize, u32, u32, bool)> {
    regions(fuel).map(|(k, r)| (k, r[W_POOL0].saturating_sub(r[W_POOL]), r[W_POOL0], r[W_STOPPED] != 0)).collect()
}

/// The maxima of a stats run: one line per site (name, class, most steps, budget, budget / most steps), one per
/// kernel (most steps of one thread in all its loops, cap, cap / most steps), and the pool each command buffer took.
pub fn report(fuel: &[u32]) -> String {
    let most = |w: usize| all_regions(fuel).iter().map(|r| r[w]).max().unwrap_or(0);
    let margin = |b: u32, m: u32| b.checked_div(m).map_or("-".to_string(), |q| format!("{q}x"));
    let mut s = String::new();
    for (i, (name, class)) in SITES.iter().enumerate() {
        let (m, b) = (most(W_STATS + i), class.budget());
        s.push_str(&format!("{name:<20} {:<7} {m:>8} {b:>8} {:>8}\n", format!("{class:?}"), margin(b, m)));
    }
    s.push_str("kernel, most steps of one thread, tight cap, margin, wide cap\n");
    for (i, (name, cap, wide)) in KERNELS.iter().enumerate() {
        let m = most(W_KSTATS + i);
        s.push_str(&format!("{name:<20} {m:>8} {cap:>8} {:>8} {wide:>8}\n", margin(*cap, m)));
    }
    s.push_str("command buffer, steps taken from its pool, pool\n");
    for (k, taken, pool, stopped) in pools(fuel) {
        let note = if stopped { " (started empty: an earlier buffer ran out)" } else { "" };
        s.push_str(&format!("buffer {k:<3} {taken:>12} {pool:>12}{note}\n"));
    }
    s
}
