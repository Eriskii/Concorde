//! Goals, answers and the keys of the global goal cache.

/// Goal operations (bits 24.. of key word 0; the low 24 bits are a def where the operation has one).
pub mod op {
    /// Select a candidate for `args[0]: Trait<args[1..]>`. Key `(TRAIT | trait, args list, env, 0)`.
    pub const TRAIT: u32 = 1;
    /// Select, then evaluate the nested obligations of the selected candidate. Same key layout.
    pub const EVAL: u32 = 2;
    /// Nested obligations of one candidate of a trait goal. Key `(CANDEVAL, goal id, candidate, 0)`.
    pub const CANDEVAL: u32 = 3;
    /// Normalize `<args[0] as Trait<args[1..ntr]>>::Item<own>`. Key `(PROJ | item, args list, env, 0)`.
    pub const PROJ: u32 = 4;
    /// Normalize every alias inside a type. Key `(NORM, type, env, 0)`.
    pub const NORM: u32 = 5;
    /// Whether impl `a` specializes impl `b`. Key `(SPEC, a, b, 0)`.
    pub const SPEC: u32 = 6;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Key(pub [u32; 4]);

impl std::hash::Hash for Key {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.0[0] as u64 | ((self.0[1] as u64) << 32));
        state.write_u64(self.0[2] as u64 | ((self.0[3] as u64) << 32));
    }
}

impl Key {
    pub fn op(&self) -> u32 {
        self.0[0] >> 24
    }

    pub fn def(&self) -> u32 {
        self.0[0] & 0xFF_FFFF
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Status {
    #[default]
    None,
    /// A candidate was selected / the result is valid.
    Ok,
    /// Cannot be decided yet (inference variable, several candidates).
    Ambig,
    /// No candidate applies.
    No,
    /// This solver cannot answer (see `Why`).
    Err,
    /// Projection with nothing to normalize through: `term` is the alias itself.
    Rigid,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CandKind {
    #[default]
    None,
    Impl,
    Env,
    Builtin,
    Object,
    /// An auto trait, assumed to hold.
    Auto,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Why {
    #[default]
    None,
    /// Step budget of the root goal exhausted.
    Overflow,
    /// Nesting deeper than `MAX_DEPTH`.
    Depth,
    /// A type this solver does not handle (error, unsupported, opaque, coroutine).
    Unsupported,
    /// Impl parameters that no obligation determines.
    Unbound,
    /// A dependency finished with an error.
    Child,
    /// A builtin the solver does not implement.
    Builtin,
    /// The selected impl has no such associated item and the trait has no default (macro-made item?).
    MissingItem,
}

/// A solved goal. `rec` is the impl record, the env clause index or the builtin class; `args` the impl's full
/// argument list (`UNSET` holes are unbound parameters); `term` the normalized type of projection and norm goals;
/// `binds` a list over the goal's canonical variables (`UNSET` = not bound by the selection).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Answer {
    pub status: Status,
    pub cand: CandKind,
    pub why: Why,
    pub flags: u8,
    pub rec: u32,
    pub args: u32,
    pub term: u32,
    pub binds: u32,
}

pub mod af {
    /// An auto trait assumed to hold without evaluation.
    pub const AUTO_ASSUMED: u8 = 1;
    /// The answer rests on a provisional cycle result and is not cached beyond its root.
    pub const CYCLE: u8 = 2;
    /// Nested obligations of the selected candidate were evaluated and hold.
    pub const EVALUATED: u8 = 4;
    /// Builtin candidate with nested obligations (tuple / array / closure Clone and Copy).
    pub const NESTED: u8 = 8;
}

impl Answer {
    pub fn of(status: Status) -> Answer {
        Answer { status, ..Default::default() }
    }

    pub fn err(why: Why) -> Answer {
        Answer { status: Status::Err, why, ..Default::default() }
    }

    pub fn ok(&self) -> bool {
        self.status == Status::Ok
    }
}

/// Candidates: kind plus a payload (impl record, env clause index, builtin class).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cand {
    pub kind: CandKind,
    pub id: u32,
}

impl Cand {
    pub fn pack(&self) -> u32 {
        (self.kind as u32) << 28 | self.id
    }

    pub fn unpack(p: u32) -> Cand {
        let kind = match p >> 28 {
            1 => CandKind::Impl,
            2 => CandKind::Env,
            3 => CandKind::Builtin,
            4 => CandKind::Object,
            5 => CandKind::Auto,
            _ => CandKind::None,
        };
        Cand { kind, id: p & 0xFFF_FFFF }
    }
}

/// A where-clause of a param env (elaborated by the caller or by `Solver::env_of_def`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Clause {
    /// `args[0]: Trait<args[1..]>`
    Trait { trait_def: u32, args: u32 },
    /// `<args[0] as Trait<args[1..]>>::Item == term`
    Proj { item: u32, args: u32, term: u32 },
}
