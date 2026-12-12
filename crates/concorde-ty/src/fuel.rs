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
//! (`KERNELS`), and every step is prepaid from the pool of its command buffer (`POOL`): a command buffer's worst case
//! is then its dispatches' caps in a row plus its pool at the GPU's throughput (`buffer_ms`), whatever the thread
//! counts, and `Interner::end_buffer` refuses to commit one that could take more than `safety::TARGET_MS`. Running out
//! of either fails the stage like a site budget.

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
    ("PROJ_HOPS", List),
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
    ("PRED_CONST_TY", Kids),
    // index.metal
    ("IMPL_KIDS", Kids),
    ("IMPL_ITEMS", Kids),
    ("MATCH", Match),
    ("SPEC_IMPLS", Impls),
];

/// The id of the site named `name` (panics if there is none).
pub fn site(name: &str) -> usize {
    SITES.iter().position(|s| s.0 == name).unwrap_or_else(|| panic!("no fuel site {name}"))
}

/// Per-thread caps of the kernels that loop (`TY_CAP_<kernel>`; `TY_K_<kernel>` is the index here): the steps of all
/// the loops one thread runs, in the kernel and in every helper it calls. PROVISIONAL (2026-12-12): set from what the
/// loops of each kernel can take on legal input (the per-site maxima above, their nesting), not measured per kernel
/// yet; `CONCORDE_TY_FUEL_STATS=1` records the most steps one thread of each kernel took (`report`), and the caps are
/// to be tuned from that on the GPU. A cap costs its command buffer `cap * STEP_NS` of worst-case latency.
pub const KERNELS: &[(&str, u32)] = &[
    // intern.metal: a probe sequence, or one list's hash and the compares of its few probes, or one list's copy
    ("ty_insert", FLAT),
    ("ls_insert", FLAT),
    ("ls_assign", FLAT),
    // prep.metal, attrs.metal, leaf.metal
    ("ty_attrs", FLAT),
    ("ty_gen_info", FLAT),
    ("ty_classify", WALK + FLAT),
    ("ty_wscatter", FLAT),
    ("ty_leaf_info", FLAT),
    // kids.metal: the shorthand plan searches bounds, where clauses and supertraits
    ("ty_kids_count", NESTED),
    ("ty_kids_emit", NESTED),
    // inst.metal, generics.metal
    ("ty_inst_size", FLAT),
    ("ty_inst_copy", NESTED),
    ("ty_ident_req", FLAT),
    // lower.metal
    ("ty_step_a", FLAT),
    // preds.metal
    ("ty_pred_flag", WALK),
    ("ty_pred_count", NESTED),
    ("ty_pred_emit", NESTED),
    // index.metal
    ("ix_flag", WALK),
    ("ix_rec", NESTED),
    ("ix_spec", NESTED),
];

/// Cap of a kernel whose loops run one after another, each over the children, kids or elements of one node or list.
pub const FLAT: u32 = 1 << 12;
/// Cap of a kernel whose loops nest (a search over bounds, where clauses and supertraits; impls times header matches;
/// a copy's nodes times their kids).
pub const NESTED: u32 = 1 << 14;
/// Cap of a kernel that walks a node's parent chain to the root (`node_alive`), which legal input makes as long as its
/// longest expression chain: the budget of an `Up` site.
pub const WALK: u32 = 1 << 16;

/// Steps all the threads of one command buffer may take together (PROVISIONAL, like the caps): at most `POOL /
/// STEPS_PER_US` of GPU time at the GPU's throughput. A thread prepays `CHUNK` at a time, so a looping thread takes at
/// least `CHUNK` of it.
pub const POOL: u32 = 1 << 26;
/// Steps a thread prepays from the pool at a time (`TY_CHUNK`; it wastes at most `CHUNK - 1`). Measured on the std graph
/// with every body (`CONCORDE_TY_FUEL_STATS=1`, 2026-12-12): with 16 the preparation buffer took 33.6M of its pool,
/// almost all of it prepaid and not taken (millions of threads take a step or two); with 4, 12.1M, and the other
/// buffers at most 4.1M. The GPU time does not change (6 buffers, 10.2 ms).
pub const CHUNK: u32 = 4;
/// Worst-case nanoseconds of one step of one thread (`safety::STEP_NS`: a dependent load that misses the caches).
pub const STEP_NS: f64 = safety::STEP_NS;
/// The looping kernels of one lowering round (`rounds.rs`), for `rounds_per_buffer`.
pub const ROUND: &[&str] = &["ty_step_a", "ls_insert", "ls_assign", "ty_insert"];

/// The index of looping kernel `name` in `KERNELS` (panics if it is not one).
pub fn kernel(name: &str) -> usize {
    KERNELS.iter().position(|k| k.0 == name).unwrap_or_else(|| panic!("{name} is not a looping kernel (fuel::KERNELS)"))
}

/// The per-thread cap of looping kernel `name`.
pub fn cap(name: &str) -> u32 {
    KERNELS[kernel(name)].1
}

/// Worst case in ms of a command buffer whose looping dispatches have these caps, with no free steps and `POOL`.
pub fn buffer_ms(caps: &[u64]) -> f64 {
    safety::buffer_ms(caps, 0, POOL as u64, STEP_NS)
}

/// Lowering rounds per command buffer: as many as keep its worst case within `safety::TARGET_MS` (at least one; a
/// buffer that does not fit even so is refused by `Interner::end_buffer`).
pub fn rounds_per_buffer() -> usize {
    let round: u64 = ROUND.iter().map(|k| cap(k) as u64).sum();
    (1..256).take_while(|&r| buffer_ms(&vec![round; r]) <= safety::TARGET_MS).last().unwrap_or(1)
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
pub const W_STATS: usize = 8;
pub const W_KSTATS: usize = W_STATS + SITES.len();
/// Words of one region (256-byte aligned offsets).
pub const REGION: usize = (W_KSTATS + KERNELS.len()).next_multiple_of(64);
/// Regions of the fuel buffer; command buffer `k` of a run uses region `k % REGIONS`.
pub const REGIONS: usize = 64;

/// Length of the fuel buffer.
pub fn words() -> usize {
    REGION * REGIONS
}

/// How the shaders are built: `stats` records the per-site and per-kernel maxima (`CONCORDE_TY_FUEL_STATS=1`); for
/// tests of the exhaustion paths, `cap` lowers every site budget, `kernel_cap` every kernel's cap and `pool` the pool
/// to at most this many steps.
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

    /// The pool of a command buffer under these options (never more than `POOL`, which the bounds are computed with).
    pub fn pool(&self) -> u32 {
        self.pool.map_or(POOL, |p| p.clamp(1, POOL))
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
    ] {
        s.push_str(&format!("#define TY_FUEL_{name} {w}u\n"));
    }
    s.push_str(&format!("#define TY_POOL {}u\n#define TY_CHUNK {CHUNK}u\n", opts.pool()));
    for (i, (name, class)) in SITES.iter().enumerate() {
        s.push_str(&format!("#define FS_{name} {i}u\n#define FB_{name} {}u\n", opts.budget(*class)));
    }
    for (i, (name, cap)) in KERNELS.iter().enumerate() {
        s.push_str(&format!("#define TY_K_{name} {i}u\n#define TY_CAP_{name} {}u\n", opts.cap_of(*cap)));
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
    Err(format!("concorde-ty: {n} kernel loops ran out of fuel (GPU safety rule 0), last site {at}{pool}"))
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
    s.push_str("kernel, most steps of one thread, cap, margin\n");
    for (i, (name, cap)) in KERNELS.iter().enumerate() {
        let m = most(W_KSTATS + i);
        s.push_str(&format!("{name:<20} {m:>8} {cap:>8} {:>8}\n", margin(*cap, m)));
    }
    s.push_str("command buffer, steps taken from its pool, pool\n");
    for (k, taken, pool, stopped) in pools(fuel) {
        let note = if stopped { " (started empty: an earlier buffer ran out)" } else { "" };
        s.push_str(&format!("buffer {k:<3} {taken:>12} {pool:>12}{note}\n"));
    }
    s
}
