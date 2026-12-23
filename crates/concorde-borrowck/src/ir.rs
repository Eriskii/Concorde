//! One body as the borrow checker sees it: blocks of points (the facts, in evaluation order), the control flow
//! between blocks, the values that carry loans (locals and temporaries) and the flow of loans between them, the loans,
//! the places, the move paths.
//!
//! Every array is flat and indexed by small integers, the shape the dataflow (`flow.rs`, the GPU kernel) reads.

pub const NONE: u32 = u32::MAX;
/// An unknown index of `Proj::Elem`.
pub const ELEM_NONE: u16 = u16::MAX;

/// A point's operation.
pub mod op {
    /// `a` = place, `b` = access kind (`acc`): checked against the loans in scope and the moved paths.
    pub const ACCESS: u8 = 1;
    /// `a` = loan: the loan comes into scope after this point.
    pub const LOAN: u8 = 2;
    /// `a` = loan: a two-phase borrow is activated (checked as a mutable borrow of its place).
    pub const ACTIVATE: u8 = 3;
    /// `a` = move path: maybe moved from here on.
    pub const MOVE: u8 = 4;
    /// `a` = move path: initialized (the path and every path under it).
    pub const INIT: u8 = 5;
    /// `a` = value: a use (liveness).
    pub const USE: u8 = 6;
    /// `a` = value: overwritten whole (liveness).
    pub const DEF: u8 = 7;
    /// `a` = local: storage ends (a loan of the local still live is an error; loans of it go out of scope).
    pub const DEAD: u8 = 8;
    /// `a` = local: assigned (not its declaration's initializer): an immutable local assigned twice is an error.
    pub const ASSIGN: u8 = 9;
    /// `a` = move path: declared without a value (maybe uninitialized from here on).
    pub const DECL: u8 = 10;
}

/// Access kinds (`op::ACCESS`'s `b`).
pub mod acc {
    /// A copy, a shared borrow's read, a discriminant read: conflicts with mutable loans.
    pub const READ: u32 = 1;
    /// A shared borrow (conflicts with mutable loans; E0502).
    pub const BORROW: u32 = 2;
    /// A mutable borrow (conflicts with every loan; E0499 / E0502).
    pub const BORROW_MUT: u32 = 3;
    /// An assignment (shallow write; E0506).
    pub const WRITE: u32 = 4;
    /// A move (deep write; E0505).
    pub const MOVE: u32 = 5;
    /// A shallow read of a match scrutinee (E0503 against mutable loans).
    pub const INSPECT: u32 = 6;
    /// A two-phase borrow's reservation: a shared borrow until activated.
    pub const RESERVE: u32 = 7;
}

/// A projection step of a place.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Proj {
    /// A field by index (tuple position, struct field position, variant field position).
    Field(u32),
    /// A builtin deref: of a `&`, of a `&mut`, of a raw pointer, of a box.
    Deref(Ptr),
    /// Any element (indexing).
    Index,
    /// A slice pattern's element: `i` from the start and `j` from the end (0 the last), either `ELEM_NONE` when
    /// unknown (an array's length gives both), plus `min_len` (minimum slice length guaranteed by the pattern).
    Elem { i: u16, j: u16, min_len: u16 },
    /// A slice pattern's rest: all but `from` elements at the start and `to` at the end.
    Sub { from: u16, to: u16 },
}

const _: () = assert!(std::mem::size_of::<Proj>() == 8);

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Ptr {
    Shared,
    Mut,
    Raw { mutable: bool },
    Box,
}

/// What a place starts from.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Root {
    /// A local (its index in `Ir::locals`).
    Local(u32),
    /// A temporary value (its value id, or NONE): no loans are taken of it.
    Temp(u32),
    /// A static, or something the checker does not follow.
    Other,
}

/// Most projections a place keeps (a longer place is not followed: `Place::with` makes it `Root::Other`).
pub const MAX_PROJS: usize = 6;

/// A place's projections, inline (places are copied freely); the slots past `len` hold `Proj::Index`, so the derived
/// equality and hash see only the projections.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Projs {
    len: u8,
    v: [Proj; MAX_PROJS],
}

impl Projs {
    pub const fn new() -> Projs {
        Projs { len: 0, v: [Proj::Index; MAX_PROJS] }
    }
    pub fn one(p: Proj) -> Projs {
        let mut x = Projs::new();
        x.push(p);
        x
    }
    pub fn from_slice(s: &[Proj]) -> Projs {
        let mut x = Projs::new();
        for &p in s.iter().take(MAX_PROJS) {
            x.push(p);
        }
        x
    }
    /// Appends `p`; false (unchanged) when full.
    pub fn push(&mut self, p: Proj) -> bool {
        if self.len as usize >= MAX_PROJS {
            return false;
        }
        self.v[self.len as usize] = p;
        self.len += 1;
        true
    }
}

impl Default for Projs {
    fn default() -> Projs {
        Projs::new()
    }
}

impl std::ops::Deref for Projs {
    type Target = [Proj];
    fn deref(&self) -> &[Proj] {
        &self.v[..self.len as usize]
    }
}

impl std::fmt::Debug for Projs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Place {
    pub root: Root,
    pub projs: Projs,
}

impl Proj {
    /// Whether a move path may go through this projection: a field, a box's contents, or an array element a pattern
    /// names by its position from both ends (rustc's constant-index move paths).
    #[inline]
    pub fn in_move_path(&self) -> bool {
        match *self {
            Proj::Field(_) | Proj::Deref(Ptr::Box) => true,
            Proj::Elem { i, j, .. } => i != ELEM_NONE && j != ELEM_NONE,
            _ => false,
        }
    }
}

impl Place {
    pub fn local(l: u32) -> Place {
        Place { root: Root::Local(l), projs: Projs::new() }
    }
    /// A place rooted at temporary value `v` (NONE: none) through `p`.
    pub fn temp(v: u32, p: Proj) -> Place {
        Place { root: Root::Temp(v), projs: Projs::one(p) }
    }
    pub fn with(&self, p: Proj) -> Place {
        let mut x = *self;
        if !x.projs.push(p) {
            x.root = Root::Other;
        }
        x
    }
    /// The place with its first `n` projections.
    pub fn prefix(&self, n: usize) -> Place {
        Place { root: self.root, projs: Projs::from_slice(&self.projs[..n.min(self.projs.len())]) }
    }
    /// Whether the place goes through a deref of a reference or raw pointer (data the root does not own).
    pub fn through_ptr(&self) -> bool {
        self.projs.iter().any(|p| matches!(p, Proj::Deref(Ptr::Shared | Ptr::Mut | Ptr::Raw { .. })))
    }
}

/// A loan: a borrow of a place, at a node.
#[derive(Clone, Debug)]
pub struct Loan {
    pub place: u32,
    pub mutable: bool,
    pub two_phase: bool,
    pub closure_cap: bool,
    pub node: u32,
    /// The slot loans of this borrow start in (`Ir::slot`).
    pub slot: u32,
}

/// Temporary lifetime class of a local (normal binding, block-extended temporary, or statement temporary).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum TempKind {
    #[default]
    None,
    /// Block-extended or return-checked temporary: reports E0515 on return, never E0597/E0716.
    Block,
    /// Non-extended statement temporary: reports E0515 on return, E0716 if still borrowed at `;`.
    Stmt,
}

/// A local: a binding of the body (or the return place).
#[derive(Clone, Debug)]
pub struct Local {
    /// The binding node (NONE for the return place).
    pub node: u32,
    pub mutable: bool,
    /// Its value (`NONE`: its type carries no loans).
    pub val: u32,
    /// Its move path (the local itself).
    pub path: u32,
    pub ty: u32,
    /// A parameter of the body.
    pub param: bool,
    /// Moved out somewhere (then its drop at the scope's end is not counted as a use).
    pub moved: bool,
    /// Temporary local class for a non-promoted rvalue borrow.
    pub temp: TempKind,
}

/// A point: `op`, operands, the body node it comes from.
#[derive(Clone, Copy, Debug)]
pub struct Pt {
    pub op: u8,
    pub a: u32,
    pub b: u32,
    pub node: u32,
}

#[derive(Default)]
pub struct Ir {
    /// Block `b`'s points.
    pub blocks: Vec<Vec<Pt>>,
    /// Successors (block -> blocks).
    pub succ: Vec<Vec<u32>>,
    pub locals: Vec<Local>,
    /// Values (locals and temporaries whose types carry loans): `n_vals`; slots are `2 * val + bucket`.
    pub n_vals: u32,
    /// Loan flow between slots: `(from, to)`.
    pub edges: Vec<(u32, u32)>,
    pub loans: Vec<Loan>,
    pub places: Vec<Place>,
    /// Move paths: `(local, projections)`; path 0.. of each local first.
    pub paths: Vec<Place>,
    /// The return place's value (`NONE`: the return type carries no loans).
    pub ret_val: u32,
    /// The values of the body's parameters (their regions are the signature's: live to the end).
    pub param_vals: Vec<u32>,
    /// The exit block.
    pub exit: u32,
    /// Points that move or declare without a value, and assignments to immutable locals (the analyses that need
    /// them run only when there are some).
    pub n_moves: u32,
    pub n_assigns: u32,
    /// Blocks' vectors from earlier bodies, emptied, for the next ones.
    pub spare_pts: Vec<Vec<Pt>>,
    pub spare_succ: Vec<Vec<u32>>,
}

impl Ir {
    pub fn clear(&mut self) {
        for mut b in self.blocks.drain(..) {
            b.clear();
            self.spare_pts.push(b);
        }
        for mut s in self.succ.drain(..) {
            s.clear();
            self.spare_succ.push(s);
        }
        self.locals.clear();
        self.n_vals = 0;
        self.edges.clear();
        self.loans.clear();
        self.places.clear();
        self.paths.clear();
        self.ret_val = NONE;
        self.param_vals.clear();
        self.exit = 0;
        self.n_moves = 0;
        self.n_assigns = 0;
    }

    #[inline]
    pub fn slot(val: u32, bucket: u8) -> u32 {
        debug_assert!(val != NONE, "Ir::slot called with NONE");
        2 * val + bucket as u32
    }
}
