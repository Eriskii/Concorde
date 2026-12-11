//! Loop budgets of the kernels (GPU safety rule 0; `shaders/fuel.metal`). Every loop of every kernel belongs to a
//! site; each site has a class whose budget ends the loop, counted in the fuel buffer, and `lower_headers` fails when
//! any loop ran out. The budgets are safe multiples of the per-site maxima measured on the std graph with every body
//! in the arena (`CONCORDE_TY_FUEL_STATS=1`, `FORMAT.md` "Fuel"), so no legal input of a much bigger crate graph
//! reaches them; a loop that does is a bug (or a corrupt table) and must never decide a result.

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

/// Buffer index of the fuel buffer in every kernel that loops.
pub const BUF: usize = 30;
/// Words of the fuel buffer: loop exits that ran out, the largest site id + 1 that ran out, then (from `W_STATS`) the
/// most steps one thread took at each site (only with `FuelOpts::stats`).
pub const W_OUT: usize = 0;
pub const W_SITE: usize = 1;
pub const W_STATS: usize = 8;

/// Length of the fuel buffer.
pub fn words() -> usize {
    W_STATS + SITES.len()
}

/// How the shaders are built: `stats` records the per-site maxima (`CONCORDE_TY_FUEL_STATS=1`), `cap` lowers every
/// budget to at most this many steps (tests of the exhaustion path).
#[derive(Clone, Copy, Debug, Default)]
pub struct FuelOpts {
    pub stats: bool,
    pub cap: Option<u32>,
}

impl FuelOpts {
    pub fn from_env() -> FuelOpts {
        FuelOpts { stats: std::env::var_os("CONCORDE_TY_FUEL_STATS").is_some_and(|v| v != "0"), cap: None }
    }

    /// The budget of `class` under these options.
    pub fn budget(&self, class: Class) -> u32 {
        self.cap.map_or(class.budget(), |c| class.budget().min(c))
    }
}

/// The `#define`s of the sites, their budgets and the options (part of the MSL header).
pub fn defines(opts: &FuelOpts) -> String {
    let mut s = format!("#define TY_FUEL_STATS {}\n#define TY_FUEL_W_STATS {W_STATS}u\n", opts.stats as u32);
    for (i, (name, class)) in SITES.iter().enumerate() {
        s.push_str(&format!("#define FS_{name} {i}u\n#define FB_{name} {}u\n", opts.budget(*class)));
    }
    s
}

/// `Err` if a loop ran out of fuel in the run that wrote `fuel` (its results must not be used).
pub fn check(fuel: &[u32]) -> Result<(), String> {
    let n = fuel[W_OUT];
    if n == 0 {
        return Ok(());
    }
    let site = fuel[W_SITE].checked_sub(1).and_then(|s| SITES.get(s as usize));
    let at = site.map_or("?".to_string(), |(name, class)| format!("{name} ({class:?}, budget {})", class.budget()));
    Err(format!("concorde-ty: {n} kernel loops ran out of fuel (GPU safety rule 0), last site {at}"))
}

/// The per-site maxima of a stats run, one line per site: name, class, most steps, budget, budget / most steps.
pub fn report(fuel: &[u32]) -> String {
    let mut s = String::new();
    for (i, (name, class)) in SITES.iter().enumerate() {
        let m = fuel.get(W_STATS + i).copied().unwrap_or(0);
        let b = class.budget();
        let margin = b.checked_div(m).map_or("-".to_string(), |q| format!("{q}x"));
        s.push_str(&format!("{name:<20} {:<7} {m:>8} {b:>8} {margin:>8}\n", format!("{class:?}")));
    }
    s
}
