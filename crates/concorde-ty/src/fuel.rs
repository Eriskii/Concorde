//! Loop budgets of the kernels (GPU safety rule 0; `shaders/fuel.metal`), in steps and in time.
//!
//! Steps: every loop of every kernel belongs to a site; each site has a class whose budget ends the loop, counted in
//! the fuel buffer, and `lower_headers` fails when any loop ran out. The budgets are safe multiples of the per-site
//! maxima measured on the std graph with every body in the arena (`CONCORDE_TY_FUEL_STATS=1`, `FORMAT.md` "Fuel"), so
//! no legal input of a much bigger crate graph reaches them; a loop that does is a bug (or a corrupt table) and must
//! never decide a result.
//!
//! Time: a site budget ends one loop, but loops nest and call helpers that loop, so on their own the budgets bound a
//! thread only by their product. Every thread of a looping kernel therefore also has one cap for all its loops together
//! (`KERNELS`), and every step is prepaid from the pool of its command buffer, which each group of dispatches adds its
//! share to (`GROUPS`): a command buffer's worst case is then its dispatches' caps in a row plus its pool at the GPU's
//! throughput, in the conservative class (`buffer_ms`, `safety::branchy_buffer_ms`), whatever the thread counts.
//! `Submit::fit` starts a new command buffer when the next group would take one over `safety::TARGET_MS`, and
//! `Interner::end_buffer` refuses to commit one that could.
//!
//! The caps are tight (about 4x the most steps one thread of each kernel took on the std graph); a run whose threads run
//! out of fuel is done again with the wide caps and wider pools (`Limits::wide`, `pipeline.rs`), which legal input
//! that nests deep or is dense takes (the walks to the root of `concorde-front/tests/deep_nesting.rs`). Only a wide run
//! that runs out fails the stage.

use concorde_gpu::safety;

/// A loop class and its budget (steps one thread may take in one loop).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Steps up the parent chain of one node.
    Up,
    /// Children of one node walked with `c += size[c]`.
    Kids,
    /// Nodes of one subtree walked one by one (a parameter list, the W nodes of an alias body).
    Nodes,
    /// Elements of one list or kid row.
    List,
    /// Tokens of one attribute.
    Toks,
    /// Bytes of one literal.
    Bytes,
    /// Probes of one interner insert, counting the retries of a failed weak CAS.
    Probe,
    /// Steps of a binary search.
    Bin,
    /// Supertrait bounds visited by one associated type search (depth <= 3).
    Assoc,
    /// Supertrait bounds of one trait.
    Supers,
    /// Steps of one impl header comparison (`header_ge`).
    Match,
    /// Impls of one trait compared by the specialization search.
    Impls,
}

impl Class {
    pub const fn budget(self) -> u32 {
        match self {
            // As concorde-resolve's `fuel::UP`: legal input nests as deep as its longest expression chain.
            Class::Up => 1 << 16,
            Class::Kids => 1 << 16,
            Class::Nodes => 1 << 16,
            Class::List => 1 << 16,
            Class::Toks => 1 << 16,
            Class::Bytes => 1 << 16,
            Class::Probe => 1 << 12,
            Class::Bin => 40,
            Class::Assoc => 1024,
            Class::Supers => 1024,
            Class::Match => 4096,
            Class::Impls => 1 << 18,
        }
    }
}

use Class::*;

/// Every loop site of the shaders, in id order: site `i` is `FS_<name>` = i, its budget `FB_<name>`.
pub const SITES: &[(&str, Class)] = &[
    // intern.metal
    ("TY_PROBE", Probe),
    ("LIST_HASH", List),
    ("LS_PROBE", Probe),
    ("LIST_CMP", List),
    ("LIST_COPY", List),
    // common.metal
    ("ALIVE", Up),
    ("FIND_CHILD", Kids),
    ("OWN_GENERICS", Kids),
    ("OWN_PARAMS", Nodes),
    ("OWNER_UP", Up),
    ("LAST_CHILD", Kids),
    // prep.metal, attrs.metal, generics.metal
    ("TRAIT_PATH", Kids),
    ("GEN_RANK", Kids),
    ("ATTR_TOKS", Toks),
    ("PUSH_PARAMS", Kids),
    ("IDENT_PAD", List),
    // assoc.metal
    ("ASSOC_BIN", Bin),
    ("SUPER_KIDS", Kids),
    ("SUPER_WHERE", Kids),
    ("SUPER_WHERE_TY", Kids),
    ("SUPER_WHERE_BOUND", Kids),
    ("ASSOC_SEARCH", Assoc),
    ("PB_KIDS", Kids),
    ("PB_WHERE", Kids),
    ("PB_WHERE_TY", Kids),
    ("PB_WHERE_BOUND", Kids),
    // kids.metal
    ("PARAM_NODE", Kids),
    ("IMPL_SELF", Kids),
    ("SEG_ARGS", Kids),
    ("DEFAULTS", List),
    ("NTH_SEG", Kids),
    ("NSEG", Kids),
    ("ALIAS_BODY", Kids),
    ("IMPL_TRAIT", Kids),
    ("KIDS_TY", Kids),
    ("KIDS_PAREN_SEG", Kids),
    ("KIDS_ARRAY", Kids),
    ("DYN_BOUNDS", Kids),
    ("DYN_BINDINGS", Kids),
    ("DYN_ARGS", Kids),
    ("DYN_TERM", Kids),
    ("BOUND_SELF", Kids),
    ("SELF_TYPED", Kids),
    ("SIG_PARAMS", Kids),
    ("SIG_RET", Kids),
    // inst.metal, leaf.metal
    ("INST_BODY", Kids),
    ("INST_BIN", Bin),
    ("INST_COPY", Nodes),
    ("INST_KIDS", List),
    ("INST_PARAMS", Kids),
    ("INST_SCAN", Nodes),
    ("LIT_BYTES", Bytes),
    ("SIG_VARIADIC", Kids),
    // lower.metal
    ("CONST_PARAM", Kids),
    ("READY", List),
    ("DYN_KIDS", List),
    ("DYN_PRINCIPAL_ARGS", List),
    ("TUPLE", List),
    ("FN_INPUTS", List),
    ("TRAIT_ARGS", List),
    ("PROJ_ENV", List),
    ("PROJ_HOPS", List),
    ("PROJ_ARGS", List),
    ("PROJ_BACK", List),
    ("PROJ_OWN_ARGS", List),
    ("ADT_DEFAULTS", List),
    ("ADT_ARGS", List),
    // preds.metal
    ("SZ_BOUNDS", Kids),
    ("SZ_WHERE", Kids),
    ("SZ_WHERE_TY", Kids),
    ("SZ_WHERE_BOUND", Kids),
    ("SUPERS", Supers),
    ("PRED_WHERE_SELF", Kids),
    ("PRED_ARGS", Kids),
    ("PRED_TERM", Kids),
    ("PRED_PROJ_ARGS", List),
    ("PRED_CONST_TY", Kids),
    // index.metal
    ("IMPL_KIDS", Kids),
    ("IMPL_ITEMS", Kids),
    ("MATCH", Match),
    ("SPEC_IMPLS", Impls),
    // binder.metal
    ("BND_SCAN", Nodes),
    ("BND_KIDS", Kids),
    ("BND_UP", Up),
    ("BND_ELIDE", Nodes),
    ("BND_RANK", List),
    ("BND_GEN", Kids),
];

/// The id of the site named `name` (panics if there is none).
pub fn site(name: &str) -> usize {
    SITES.iter().position(|s| s.0 == name).unwrap_or_else(|| panic!("no fuel site {name}"))
}

/// Per-thread caps of the kernels that loop (`TY_K_<kernel>` is the index here): the steps of all the loops one thread
/// runs, in the kernel and in every helper it calls, tight and wide (`TY_CAP_<kernel>`, the shader's limit). The tight
/// cap is about 4x the most steps one thread took on the std graph with every body (`CONCORDE_TY_FUEL_STATS=1`,
/// `report`, 2026-12-12; in brackets); the wide cap is what the loops of each kernel can take on legal input (the
/// per-site budgets, their nesting: the walks to the root as deep as legal input nests). A cap costs its command buffer
/// `cap * BRANCHY_STEP_NS` of worst-case latency. The host writes the run's caps into each command buffer's region of the
/// fuel buffer (`W_CAPS`), and a thread takes the smaller of that and its kernel's `TY_CAP_<kernel>`.
pub const KERNELS: &[(&str, u32, u32)] = &[
    // intern.metal: a probe sequence, or one list's hash and the compares of its few probes, or one list's copy
    ("ty_insert", 1 << 6, FLAT), // 3
    ("ls_insert", 1 << 9, FLAT), // 69
    ("ls_assign", 1 << 8, FLAT), // 34
    // prep.metal, attrs.metal, leaf.metal
    ("ty_attrs", 1 << 6, FLAT),           // 10
    ("ty_gen_info", 1 << 10, FLAT),       // 136
    ("ty_classify", 1 << 8, WALK + FLAT), // 29, a walk to the root
    ("ty_wscatter", 1 << 6, FLAT),        // 6
    ("ty_leaf_info", 1 << 8, FLAT),       // 32
    // kids.metal: the shorthand plan searches bounds, where clauses and supertraits
    ("ty_kids_count", 1 << 11, NESTED), // 406
    ("ty_kids_emit", 1 << 11, NESTED),  // 406
    // inst.metal, generics.metal
    ("ty_inst_size", 1 << 10, FLAT),  // 132
    ("ty_inst_copy", 1 << 8, NESTED), // 36
    ("ty_ident_req", 1 << 10, FLAT),  // 132
    // lower.metal
    ("ty_step_a", 1 << 9, FLAT), // 65
    // preds.metal
    ("ty_pred_flag", 1 << 7, WALK),     // 18, a walk to the root
    ("ty_pred_count", 1 << 12, NESTED), // 943
    ("ty_pred_emit", 1 << 12, NESTED),  // 943
    // index.metal
    ("ix_flag", 1 << 7, WALK),    // 13, a walk to the root
    ("ix_rec", 1 << 10, NESTED),  // 178
    ("ix_spec", 1 << 12, NESTED), // 723
    // binder.metal: a type's nodes, each with walks up and over children, and the elision scans of its inputs
    ("ty_binder", 1 << 9, NESTED), // 111
];

/// Wide cap of a kernel whose loops run one after another, each over the children, kids or elements of one node or list.
pub const FLAT: u32 = 1 << 12;
/// Wide cap of a kernel whose loops nest (a search over bounds, where clauses and supertraits; impls times header
/// matches; a copy's nodes times their kids).
pub const NESTED: u32 = 1 << 14;
/// Wide cap of a kernel that walks a node's parent chain to the root (`node_alive`), which legal input makes as long as
/// its longest expression chain: the budget of an `Up` site.
pub const WALK: u32 = 1 << 16;

/// The groups of dispatches a command buffer is cut between (`Submit::fit`; a group's scratch buffers live in one
/// command buffer), their looping kernels in order, and the steps their threads took from the pool on the std graph
/// with every body (`CONCORDE_TY_FUEL_STATS=1 CONCORDE_TY_SPLIT=1`: every group a command buffer of its own, prepaid in
/// runs doubling up to `CHUNK`; 2026-12-12).
pub struct Group {
    pub name: &'static str,
    pub kernels: &'static [&'static str],
    pub steps: u64,
}

pub const PREP_A: Group =
    Group { name: "preparation", kernels: &["ty_insert", "ty_attrs", "ty_gen_info", "ty_classify"], steps: 7_174_416 };
pub const PREP_B: Group = Group {
    name: "W nodes and kids",
    kernels: &["ty_wscatter", "ty_kids_count", "ty_kids_emit", "ty_leaf_info"],
    steps: 2_448_537,
};
/// The first instance round, and the later ones (which copy only what nests: 60k and 14 steps on std, so a quarter of
/// the first round's).
pub const INST: Group =
    Group { name: "an instance round", kernels: &["ty_inst_size", "ty_inst_copy"], steps: 1_029_187 };
pub const INST_LATER: Group =
    Group { name: "a later instance round", kernels: &["ty_inst_size", "ty_inst_copy"], steps: 1_029_187 / 4 };
/// The binder signatures (`binder.rs`): two passes of `ty_binder` over the holder W nodes and their lists' interning
/// round (2026-12-13).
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
    "ty_step_a",
    "ls_insert",
    "ls_assign",
    "ty_insert",
    "ty_step_a",
    "ls_insert",
    "ls_assign",
    "ty_insert",
    "ty_step_a",
    "ls_insert",
    "ls_assign",
    "ty_insert",
    "ty_step_a",
    "ls_insert",
    "ls_assign",
    "ty_insert",
];
/// The first four lowering rounds of a run, and later ones (190k, 1.4k and 63 steps on std: a quarter of the first's).
pub const ROUND_GROUP: Group = Group { name: "four lowering rounds", kernels: FOUR_ROUNDS, steps: 1_930_194 };
pub const ROUND_LATER: Group = Group { name: "four later lowering rounds", kernels: FOUR_ROUNDS, steps: 1_930_194 / 4 };
pub const PRED_FLAGS: Group = Group { name: "predicate sources", kernels: &["ty_pred_flag"], steps: 233_842 };
pub const PREDS: Group = Group {
    name: "predicates",
    kernels: &["ty_pred_count", "ty_pred_emit", "ls_insert", "ls_assign", "ty_insert"],
    steps: 427_411,
};
pub const IMPL_FLAGS: Group = Group { name: "impls", kernels: &["ix_flag"], steps: 62_619 };
pub const INDEX: Group = Group { name: "impl index", kernels: &["ix_rec", "ix_spec"], steps: 460_417 };
/// Every group, in the order a run encodes them.
pub const GROUPS: [&Group; 12] = [
    &PREP_A,
    &PREP_B,
    &INST,
    &INST_LATER,
    &BINDERS,
    &GENERICS,
    &ROUND_GROUP,
    &ROUND_LATER,
    &PRED_FLAGS,
    &PREDS,
    &IMPL_FLAGS,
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

/// The largest pool a command buffer may hold: below `safety::POOL_MAX` (the shader reads a larger old value as a
/// drained pool).
pub const POOL_MAX: u64 = (1 << 30) - 1;
/// The largest run of steps a thread prepays from the pool at a time (`TY_CHUNK`; runs double from 1 up to it, so a
/// thread that takes s steps prepays fewer than 2s). Measured on the std graph with every body (`CONCORDE_TY_FUEL_STATS
/// =1`, 2026-12-12): with chunks of 16 the preparation buffer took 33.6M of its pool, almost all of it prepaid and not
/// taken (millions of threads take a step or two); with 4, 12.1M; with runs doubling up to 4, 9.6M.
pub const CHUNK: u32 = 4;
/// The looping kernels of one lowering round (`rounds.rs`).
pub const ROUND: &[&str] = &["ty_step_a", "ls_insert", "ls_assign", "ty_insert"];

/// The index of looping kernel `name` in `KERNELS` (panics if it is not one).
pub fn kernel(name: &str) -> usize {
    KERNELS.iter().position(|k| k.0 == name).unwrap_or_else(|| panic!("{name} is not a looping kernel (fuel::KERNELS)"))
}

/// The per-thread cap of looping kernel `name` (`wide`: in a wide run).
pub fn cap(name: &str, wide: bool) -> u32 {
    let k = KERNELS[kernel(name)];
    if wide { k.2 } else { k.1 }
}

/// Worst case in ms of a command buffer whose looping dispatches have these caps, with no free steps and a pool of
/// `pool` steps, in the conservative class.
pub fn buffer_ms(caps: &[u64], pool: u64) -> f64 {
    safety::branchy_buffer_ms(caps, 0, pool)
}

/// The most pool a command buffer with looping dispatches of these caps may hold within `safety::TARGET_MS` (a pool the
/// shares ask more of is cut to it: its threads may then run out, and the run is redone wide).
pub fn room(caps: &[u64]) -> u64 {
    let ms = (safety::TARGET_MS - buffer_ms(caps, 0)).max(0.0);
    ((ms * 1e3 * safety::STEPS_PER_US / safety::BRANCHY_DERATE) as u64).min(POOL_MAX)
}

/// Buffer index of the fuel buffer in every kernel that loops (bound at the offset of the command buffer's region).
pub const BUF: usize = 30;
/// Words of a command buffer's region of the fuel buffer: loop exits that ran out, the largest site id + 1 that ran
/// out, the pool, the pool it started with, whether it started empty because the buffer before it ran out
/// (`ty_fuel_init`), then (from `W_STATS`) the most steps one thread took at each site and (from `W_KSTATS`) the most
/// steps one thread of each kernel took in all (only with `FuelOpts::stats`).
pub const W_OUT: usize = 0;
pub const W_SITE: usize = 1;
pub const W_POOL: usize = 2;
pub const W_POOL0: usize = 3;
pub const W_STOPPED: usize = 4;
/// The pool the command buffer starts with, written by the host before the commit (`Interner::end_buffer`).
pub const W_POOLV: usize = 5;
pub const W_STATS: usize = 8;
pub const W_KSTATS: usize = W_STATS + SITES.len();
/// The per-thread cap of each looping kernel in this command buffer, written by the host (`Interner::begin_buffer`).
pub const W_CAPS: usize = W_KSTATS + KERNELS.len();
/// Words of one region (256-byte aligned offsets).
pub const REGION: usize = (W_CAPS + KERNELS.len()).next_multiple_of(64);
/// Regions of the fuel buffer; command buffer `k` of a run uses region `k % REGIONS`.
pub const REGIONS: usize = 64;

/// Length of the fuel buffer.
pub fn words() -> usize {
    REGION * REGIONS
}

/// How the shaders are built: `stats` records the per-site and per-kernel maxima (`CONCORDE_TY_FUEL_STATS=1`); for
/// tests of the exhaustion paths, `cap` lowers every site budget, `kernel_cap` every kernel's cap and `pool` every pool
/// to at most this many steps (in tight and wide runs alike: runaways).
#[derive(Clone, Copy, Debug, Default)]
pub struct FuelOpts {
    pub stats: bool,
    pub cap: Option<u32>,
    pub kernel_cap: Option<u32>,
    pub pool: Option<u32>,
}

impl FuelOpts {
    pub fn from_env() -> FuelOpts {
        FuelOpts { stats: std::env::var_os("CONCORDE_TY_FUEL_STATS").is_some_and(|v| v != "0"), ..Default::default() }
    }

    /// The budget of `class` under these options.
    pub fn budget(&self, class: Class) -> u32 {
        self.cap.map_or(class.budget(), |c| class.budget().min(c))
    }

    /// The per-thread cap of the kernel with `cap` in `KERNELS` under these options.
    pub fn cap_of(&self, cap: u32) -> u32 {
        self.kernel_cap.map_or(cap, |c| cap.min(c))
    }

    /// The largest pool of a command buffer under these options (the shader takes at most this of the host's value).
    pub fn pool(&self) -> u32 {
        self.pool.map_or(POOL_MAX as u32, |p| p.clamp(1, POOL_MAX as u32))
    }
}

/// The `#define`s of the sites, their budgets, the kernels, their caps, the pool and the options, then concorde-gpu's
/// `FUEL_MSL` (part of the MSL header).
pub fn defines(opts: &FuelOpts) -> String {
    let mut s = format!("#define TY_FUEL_STATS {}\n", opts.stats as u32);
    for (name, w) in [
        ("W_STATS", W_STATS),
        ("W_KSTATS", W_KSTATS),
        ("W_POOL", W_POOL),
        ("W_POOL0", W_POOL0),
        ("W_STOPPED", W_STOPPED),
        ("W_POOLV", W_POOLV),
        ("W_CAPS", W_CAPS),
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
