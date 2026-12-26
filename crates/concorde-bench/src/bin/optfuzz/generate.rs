//! Random programs that are full of what an optimizer rewrites: loops over slices of every element type, arithmetic at
//! the edges of every width, aliasing the language allows, panics out of loops.
//!
//! Every program is valid and has one result: unsafe code comes from fixed patterns with their guards, NaNs lose their
//! bits before anything looks at them, and loops end.
use super::tree::*;

/// What a name in scope is.
#[derive(Clone, PartialEq)]
enum V {
    /// A scalar; whether it may be assigned.
    S(T, bool),
    /// `&[T]`, `&mut [T]` or a local array; whether its elements may be assigned.
    Slice(T, bool),
    /// `&[Cell<T>]`: others may alias it.
    Cells(T),
    /// A struct (by its number) or a reference to one; whether it may be changed.
    Struct(usize, bool),
    Enum(usize),
    /// `&dyn Tr` over this type.
    Dyn(T),
    /// `&UnsafeCell<T>`.
    Raw(T),
    /// The drop log, a `&Cell<u64>`.
    Log,
}

#[derive(Clone)]
struct Var {
    name: String,
    v: V,
}

#[derive(Clone)]
enum Ret {
    S(T),
    Opt(T),
    Pair(T, T),
    Res(T, T),
    Struct(usize),
    Arr(T, usize),
    Unit,
}

struct Helper {
    name: String,
    args: Vec<T>,
    ret: T,
}

struct Struct {
    name: String,
    /// Element type and, for an array, its length.
    fields: Vec<(T, usize)>,
}

struct Enum {
    name: String,
    variants: Vec<Vec<T>>,
}

pub struct Gen {
    r: Rng,
    n: usize,
    vars: Vec<Var>,
    /// Index variables below the length of a slice.
    inside: Vec<(String, String)>,
    /// Loops around this point; whether `continue` is fine in the innermost.
    loops: Vec<bool>,
    ret: Option<Ret>,
    /// In a closure or a borrowed place: expressions only read copies.
    pure: bool,
    /// Statements the function may still have.
    left: usize,
    helpers: Vec<Helper>,
    structs: Vec<Struct>,
    enums: Vec<Enum>,
    items: Vec<Item>,
}

fn e(t: T, template: &str, parts: impl IntoIterator<Item = Node>) -> Node {
    Node::new(Kind::Expr(t), template, parts)
}
fn st(template: &str, parts: impl IntoIterator<Item = Node>) -> Node {
    Node::new(Kind::Stmt, template, parts)
}
fn fixed(text: &str) -> Node {
    Node { kind: Kind::Fixed, parts: vec![Part::Text(text.into())] }
}
/// `template` with `$A`, `$B`.. replaced by the strings.
fn fill(template: &str, with: &[(&str, &str)]) -> String {
    let mut s = template.to_string();
    for (k, v) in with {
        s = s.replace(k, v);
    }
    s
}

pub fn program(seed: u64, functions: usize) -> Program {
    let mut g = Gen {
        r: Rng::new(seed),
        n: 0,
        vars: vec![],
        inside: vec![],
        loops: vec![],
        ret: None,
        pure: false,
        left: 0,
        helpers: vec![],
        structs: vec![],
        enums: vec![],
        items: vec![],
    };
    g.types();
    for _ in 0..4 {
        g.helper();
    }
    let mut tests = vec![];
    for i in 0..functions {
        g.function(i);
        for k in 0..6 {
            tests.push(st(&format!("t{i}({k});"), []));
        }
    }
    Program { items: g.items, tests }
}

impl Gen {
    fn fresh(&mut self, prefix: &str) -> String {
        self.n += 1;
        format!("{prefix}{}", self.n)
    }

    fn any_int(&mut self) -> T {
        self.r.pick(&INTS)
    }

    fn any(&mut self) -> T {
        match self.r.below(20) {
            0 => T::Bool,
            1 | 2 => T::F32,
            3 | 4 => T::F64,
            5..=7 => self.r.pick(&[T::I32, T::U32, T::Usize, T::U8]),
            _ => self.any_int(),
        }
    }

    /// The element type of a slice: every vectorizable one often.
    fn elem(&mut self) -> T {
        self.r.pick(&[
            T::I8,
            T::U8,
            T::U8,
            T::I16,
            T::U16,
            T::I32,
            T::I32,
            T::U32,
            T::U32,
            T::I64,
            T::U64,
            T::Usize,
            T::I128,
            T::U128,
            T::F32,
            T::F32,
            T::F64,
            T::F64,
            T::Bool,
        ])
    }

    pub fn literal(r: &mut Rng, t: T) -> String {
        let n = t.name();
        if t == T::Bool {
            return r.pick(&["true", "false"]).into();
        }
        if t.float() {
            let tiny = if t == T::F32 { "1e-45" } else { "5e-324" };
            return match r.below(16) {
                0 => format!("0.0{n}"),
                1 => format!("(-0.0{n})"),
                2 => format!("{n}::INFINITY"),
                3 => format!("{n}::NAN"),
                4 => format!("{n}::MAX"),
                5 => format!("{n}::MIN_POSITIVE"),
                6 => format!("{tiny}{n}"),
                7 => format!("(-1.0{n})"),
                8 => format!("16777217.0{n}"),
                9 => format!("0.1{n}"),
                10 => format!("{n}::EPSILON"),
                k => format!("{}.5{n}", k * 3),
            };
        }
        let b = t.bits() as usize;
        match r.below(14) {
            0 => format!("0{n}"),
            1 | 2 => format!("1{n}"),
            3 => format!("{n}::MAX"),
            4 => format!("{n}::MIN"),
            5 => format!("({n}::MAX - {})", r.below(3)),
            6 if t.signed() => format!("(-{}{n})", 1 + r.below(9)),
            7 => format!("(1{n} << {})", r.below(b)),
            8 => format!("((1{n} << {}) - 1)", r.below(b - 1)),
            9 => format!("0x{:x}{n}", r.next() & ((1u64 << (b - 1).min(62)) - 1)),
            _ => format!("{}{n}", r.below(120)),
        }
    }

    fn lit(&mut self, t: T) -> Node {
        let s = Self::literal(&mut self.r, t);
        e(t, &s, [])
    }

    fn names(&self, f: impl Fn(&V) -> bool) -> Vec<Var> {
        self.vars.iter().filter(|v| f(&v.v)).cloned().collect()
    }

    fn one(&mut self, f: impl Fn(&V) -> bool) -> Option<Var> {
        let of = self.names(f);
        if of.is_empty() { None } else { Some(of[self.r.below(of.len())].clone()) }
    }

    /// Runs `f` with some names taken away.
    fn without<R>(&mut self, name: &str, f: impl FnOnce(&mut Gen) -> R) -> R {
        let (vars, inside) = (self.vars.clone(), self.inside.clone());
        self.vars.retain(|v| v.name != name);
        self.inside.retain(|i| i.1 != name);
        let r = f(self);
        self.vars = vars;
        self.inside = inside;
        r
    }

    /// Runs `f`; what it brought into scope is gone afterwards.
    fn scope<R>(&mut self, f: impl FnOnce(&mut Gen) -> R) -> R {
        let (vars, inside) = (self.vars.len(), self.inside.len());
        let r = f(self);
        self.vars.truncate(vars);
        self.inside.truncate(inside);
        r
    }

    fn push(&mut self, name: &str, v: V) {
        self.vars.push(Var { name: name.into(), v });
    }

    /// An index for slice `s`: mostly inside it.
    fn index(&mut self, s: &str, d: usize) -> Node {
        let near: Vec<String> = self.inside.iter().filter(|i| i.1 == s).map(|i| i.0.clone()).collect();
        if !near.is_empty() && self.r.chance(75) {
            let i = near[self.r.below(near.len())].clone();
            return match self.r.below(40) {
                0 => e(T::Usize, &format!("({i} + 1)"), []),
                1 => e(T::Usize, &format!("({s}.len() - {i})"), []),
                2..=5 => e(T::Usize, &format!("({s}.len() - 1 - {i})"), []),
                6 => e(T::Usize, &format!("({i} ^ 1)"), []),
                7..=9 => e(T::Usize, &format!("{i}.saturating_sub(1)"), []),
                _ => e(T::Usize, &i, []),
            };
        }
        let x = self.ex(T::Usize, d);
        match self.r.below(12) {
            0 => x,
            1 => e(T::Usize, "(@ & 7)", [x]),
            _ => e(T::Usize, &format!("(@ % {s}.len().max(1))"), [x]),
        }
    }

    /// An expression of type `t`, at most `d` operators deep.
    fn ex(&mut self, t: T, d: usize) -> Node {
        if d == 0 || self.r.chance(12) {
            return self.leaf(t);
        }
        if self.r.chance(12) {
            return self.leaf(t);
        }
        let d = d - 1;
        match self.r.below(100) {
            0..=5 => {
                let (c, a, b) = (self.ex(T::Bool, d), self.ex(t, d), self.ex(t, d));
                e(t, "(if @ { @ } else { @ })", [c, a, b])
            }
            6..=8 => {
                let of = self.any_int();
                let x = self.ex(of, d);
                let (a, b, c) = (self.ex(t, d), self.ex(t, d), self.ex(t, d));
                let (p, q) = (self.r.below(5), 5 + self.r.below(90));
                e(t, &format!("(match @ {{ {p} => @, 5..={q} => @, _ => @ }})"), [x, a, b, c])
            }
            9..=11 => self.helper_call(t, d),
            12 => {
                let x = self.ex(t, d);
                e(t, "bb(@)", [x])
            }
            13..=16 => self.fold(t, d),
            17..=18 => self.enum_match(t, d),
            _ if t == T::Bool => self.boolean(d),
            _ if t.float() => self.float(t, d),
            _ => self.integer(t, d),
        }
    }

    fn leaf(&mut self, t: T) -> Node {
        for _ in 0..3 {
            match self.r.below(10) {
                0..=4 => {
                    if let Some(v) = self.one(|v| matches!(v, V::S(u, _) if *u == t)) {
                        return e(t, &v.name, []);
                    }
                }
                5 | 6 => {
                    if let Some(v) = self.one(|v| matches!(v, V::Slice(u, _) if *u == t)) {
                        let s = v.name;
                        let near = self.inside.iter().any(|i| i.1 == s);
                        if near || self.r.chance(30) {
                            let i = self.index(&s, 0);
                            return e(t, &format!("{s}[@]"), [i]);
                        }
                        let (i, x) = (self.r.below(6), self.lit(t));
                        let get = self.r.pick(&["first()", "last()", "get($)", "iter().nth($)"]);
                        return e(t, &format!("{s}.{}.copied().unwrap_or(@)", get.replace('$', &i.to_string())), [x]);
                    }
                }
                7 => {
                    if let Some(v) = self.one(|v| matches!(v, V::Cells(u) if *u == t)) {
                        let i = self.index(&v.name, 0);
                        return e(t, &format!("{}[@].get()", v.name), [i]);
                    }
                    if let Some(v) = self.one(|v| matches!(v, V::Raw(u) if *u == t)) {
                        return e(t, &format!("(unsafe {{ *{}.get() }})", v.name), []);
                    }
                }
                8 => {
                    let have = self.names(|v| matches!(v, V::Struct(..)));
                    let mut places = vec![];
                    for v in have {
                        let V::Struct(k, _) = v.v else { continue };
                        for (i, &(u, len)) in self.structs[k].fields.iter().enumerate() {
                            if u == t {
                                places.push((format!("{}.f{i}", v.name), len));
                            }
                        }
                    }
                    if !places.is_empty() {
                        let (p, len) = places[self.r.below(places.len())].clone();
                        return match len {
                            0 => e(t, &p, []),
                            _ => e(t, &format!("{p}[{}]", self.r.below(len)), []),
                        };
                    }
                }
                _ if t == T::Usize => {
                    if let Some(v) = self.one(|v| matches!(v, V::Slice(..))) {
                        return e(t, &format!("{}.len()", v.name), []);
                    }
                }
                _ => {}
            }
        }
        if self.r.chance(50)
            && let Some(v) = self.one(|v| matches!(v, V::S(u, _) if *u != t))
            && let V::S(u, _) = v.v
        {
            return self.cast(t, u, e(u, &v.name, []));
        }
        self.lit(t)
    }

    fn cast(&mut self, t: T, from: T, x: Node) -> Node {
        let n = t.name();
        if t == T::Bool {
            return if from.float() { e(t, "(@ > 0.5)", [x]) } else { e(t, "(@ as u8 & 1 != 0)", [x]) };
        }
        if from == T::Bool && t.float() {
            e(t, &format!("(@ as u8 as {n})"), [x])
        } else {
            e(t, &format!("(@ as {n})"), [x])
        }
    }

    fn integer(&mut self, t: T, d: usize) -> Node {
        let (n, b) = (t.name(), t.bits());
        let kind = self.r.below(100);
        let two = |g: &mut Gen, s: &str| {
            let (x, y) = (g.ex(t, d), g.ex(t, d));
            e(t, s, [x, y])
        };
        match kind {
            0..=34 => {
                let op = self.r.pick(&[
                    "@.wrapping_add(@)",
                    "@.wrapping_sub(@)",
                    "@.wrapping_mul(@)",
                    "(@ + @)",
                    "(@ + @)",
                    "(@ - @)",
                    "(@ - @)",
                    "(@ * @)",
                    "(@ & @)",
                    "(@ | @)",
                    "(@ ^ @)",
                    "@.max(@)",
                    "@.min(@)",
                    "@.midpoint(@)",
                ]);
                if op.contains("midpoint") && t.bits() == 128 { two(self, "(@ & @)") } else { two(self, op) }
            }
            35..=43 => {
                let op = self.r.pick(&["@.saturating_add(@)", "@.saturating_sub(@)", "@.saturating_mul(@)"]);
                two(self, op)
            }
            44..=52 => {
                let op = self.r.pick(&["add", "sub", "mul", "div", "rem"]);
                let (x, y) = (self.ex(t, d), self.ex(t, d));
                let z = self.leaf(t);
                match self.r.below(3) {
                    0 => e(t, &format!("(match @.checked_{op}(@) {{ Some(x) => x, None => @ }})"), [x, y, z]),
                    1 if op.len() == 3 && !matches!(op, "div" | "rem") => e(
                        t,
                        &format!("(match @.overflowing_{op}(@) {{ (x, false) => x, (x, true) => x ^ @ }})"),
                        [x, y, z],
                    ),
                    _ => e(t, &format!("@.checked_{op}(@).unwrap_or(@)"), [x, y, z]),
                }
            }
            53..=60 => {
                let (x, k) = (self.ex(t, d), 1 + self.r.below(if b == 8 { 100 } else { 1000 }));
                let k = if self.r.chance(40) { 1usize << self.r.below(b as usize - 1).min(60) } else { k };
                match self.r.below(8) {
                    0 | 1 => e(t, &format!("(@ / {k})"), [x]),
                    2 | 3 => e(t, &format!("(@ % {k})"), [x]),
                    4 if t.signed() => e(t, &format!("(@ / -{k})"), [x]),
                    5 => {
                        let y = self.ex(t, d);
                        e(t, "(@ / @)", [x, y])
                    }
                    6 => {
                        let y = self.ex(t, d);
                        let op = self.r.pick(&["wrapping_div", "wrapping_rem", "div_euclid", "rem_euclid"]);
                        e(t, &format!("@.{op}(@ | 1)"), [x, y])
                    }
                    _ => {
                        let y = self.ex(t, d);
                        e(t, "(@ % (@ | 1))", [x, y])
                    }
                }
            }
            61..=72 => {
                let x = self.ex(t, d);
                let k = self.r.below(b as usize);
                match self.r.below(9) {
                    0 => e(t, &format!("(@ << {k})"), [x]),
                    1 | 2 => e(t, &format!("(@ >> {k})"), [x]),
                    k => {
                        let y = self.ex(T::U32, d);
                        match k {
                            3 => e(t, "(@ << (@ % 200))", [x, y]),
                            4 => e(t, "@.wrapping_shr(@)", [x, y]),
                            5 => e(t, "@.rotate_left(@)", [x, y]),
                            6 => e(t, "@.checked_shl(@).unwrap_or(1)", [x, y]),
                            7 => e(t, "@.unbounded_shr(@)", [x, y]),
                            _ => e(t, "(@ >> (@ & 7))", [x, y]),
                        }
                    }
                }
            }
            73..=80 => {
                let x = self.ex(t, d);
                let op = match self.r.below(if t.signed() { 12 } else { 8 }) {
                    0 => "(!@)".into(),
                    1 => "@.wrapping_neg()".into(),
                    2 => "@.swap_bytes()".into(),
                    3 => "@.reverse_bits()".into(),
                    4 => format!("(@.leading_zeros() as {n})"),
                    5 => format!("(@.trailing_zeros() as {n})"),
                    6 => format!("(@.count_ones() as {n})"),
                    7 => format!("@.wrapping_pow({})", self.r.below(6)),
                    8 => "@.wrapping_abs()".into(),
                    9 => "@.signum()".into(),
                    10 => format!("(@.unsigned_abs() as {n})"),
                    _ => "@.saturating_neg()".into(),
                };
                e(t, &op, [x])
            }
            81..=83 => {
                let (x, y) = (self.ex(t, d), self.ex(t, d));
                e(t, &format!("(@.abs_diff(@) as {n})"), [x, y])
            }
            _ => {
                let from = self.any();
                let x = self.ex(from, d);
                self.cast(t, from, x)
            }
        }
    }

    fn float(&mut self, t: T, d: usize) -> Node {
        let n = t.name();
        let x = self.ex(t, d);
        match self.r.below(24) {
            0..=9 => {
                let y = self.ex(t, d);
                let op = self.r.pick(&["(@ + @)", "(@ - @)", "(@ * @)", "(@ / @)", "(@ + @)", "(@ * @)"]);
                e(t, op, [x, y])
            }
            10 => {
                let (y, z) = (self.ex(t, d), self.ex(t, d));
                e(t, "(@ * @ + @)", [x, y, z])
            }
            11 => {
                let (y, z) = (self.ex(t, d), self.ex(t, d));
                e(t, "@.mul_add(@, @)", [x, y, z])
            }
            12 => {
                let y = self.ex(t, d);
                // (Which zero `min` returns is not fixed.)
                let op = self.r.pick(&["(@.min(@) + 0.0)", "(@.max(@) + 0.0)"]);
                e(t, op, [x, y])
            }
            13..=15 => {
                let op =
                    self.r.pick(&["(-@)", "@.abs()", "@.sqrt()", "@.floor()", "@.trunc()", "@.round()", "@.ceil()"]);
                e(t, op, [x])
            }
            16 => {
                let y = self.ex(t, d);
                e(t, "(@ % @)", [x, y])
            }
            17 => {
                let (u, m) = if t == T::F32 { (T::U32, "nf32") } else { (T::U64, "nf64") };
                let y = self.ex(u, d);
                e(t, &format!("{m}({n}::from_bits(@))"), [y])
            }
            18 => {
                let from = if t == T::F32 { T::F64 } else { T::F32 };
                let y = self.ex(from, d);
                self.cast(t, from, y)
            }
            _ => {
                let from = self.any_int();
                let y = self.ex(from, d);
                self.cast(t, from, y)
            }
        }
    }

    fn boolean(&mut self, d: usize) -> Node {
        let t = T::Bool;
        match self.r.below(20) {
            0..=9 => {
                let u = self.any();
                let (x, y) = (self.ex(u, d), self.ex(u, d));
                let op = self.r.pick(&["<", "<=", ">", ">=", "==", "!="]);
                e(t, &format!("(@ {op} @)"), [x, y])
            }
            10..=13 => {
                let (x, y) = (self.ex(t, d), self.ex(t, d));
                let op = self.r.pick(&["&&", "||", "^", "&", "|"]);
                e(t, &format!("(@ {op} @)"), [x, y])
            }
            14 => {
                let x = self.ex(t, d);
                e(t, "(!@)", [x])
            }
            15 => {
                let u = self.any_int();
                let (x, a, b) = (self.ex(u, d), self.leaf(u), self.leaf(u));
                e(t, "(@..@).contains(&@)", [a, b, x])
            }
            16 => {
                let u = self.any_int();
                let (x, y) = (self.ex(u, d), self.ex(u, d));
                let op = self.r.pick(&["add", "sub", "mul"]);
                e(t, &format!("@.checked_{op}(@).is_none()"), [x, y])
            }
            17 => match self.one(|v| matches!(v, V::Slice(..))) {
                Some(Var { name, v: V::Slice(u, _) }) if self.loops.len() < 2 => {
                    let x = self.leaf(u);
                    e(t, &format!("{name}.contains(&@)"), [x])
                }
                _ => self.leaf(t),
            },
            _ => {
                let u = if self.r.chance(50) { T::F32 } else { T::F64 };
                let x = self.ex(u, d);
                let op = self.r.pick(&["@.is_nan()", "(@ > 1.0)", "@.is_finite()", "!(@ <= 2.0)"]);
                e(t, &format!("({op})"), [x])
            }
        }
    }

    fn helper_call(&mut self, t: T, d: usize) -> Node {
        let of: Vec<usize> = (0..self.helpers.len()).filter(|&i| self.helpers[i].ret == t || t.int()).collect();
        if of.is_empty() || self.loops.len() > 1 {
            return self.leaf(t);
        }
        let k = of[self.r.below(of.len())];
        let (name, args, ret) = (self.helpers[k].name.clone(), self.helpers[k].args.clone(), self.helpers[k].ret);
        let parts: Vec<Node> = args.iter().map(|&a| self.ex(a, d.min(1))).collect();
        let call = e(ret, &format!("{name}({})", vec!["@"; args.len()].join(", ")), parts);
        if ret == t { call } else { self.cast(t, ret, call) }
    }

    /// A value from a whole slice by an iterator.
    fn fold(&mut self, t: T, d: usize) -> Node {
        if self.loops.len() > 1 || self.pure {
            return self.leaf(t);
        }
        let Some(Var { name, v: V::Slice(u, _) }) = self.one(|v| matches!(v, V::Slice(..))) else {
            return self.leaf(t);
        };
        let (acc, x) = (self.fresh("a"), self.fresh("x"));
        let from = self.r.pick(&[
            "$.iter().copied()",
            "$.iter().copied()",
            "$.iter().rev().copied()",
            "$.iter().step_by(2).copied()",
            "$.iter().skip(1).copied()",
            "$.iter().take(9).copied()",
            "$.chunks(3).map(|c| c[0])",
            "$.windows(2).map(|w| w[1])",
        ]);
        let from = from.replace('$', &name);
        // (The body reads scalars and the two arguments: no slices, whose indices could fail in every round.)
        let vars = self.vars.clone();
        self.vars.retain(|v| matches!(v.v, V::S(..)));
        self.pure = true;
        let node = match self.r.below(10) {
            0..=5 => {
                self.push(&acc, V::S(t, false));
                self.push(&x, V::S(u, false));
                let body = self.ex(t, d.max(1));
                let init = self.lit(t);
                e(t, &format!("{from}.fold(@, |{acc}, {x}| @)"), [init, body])
            }
            6 | 7 if t.int() => {
                self.push(&x, V::S(u, false));
                let body = self.ex(t, d.max(1));
                let op = self.r.pick(&[
                    "fold(0$, |a, b| a ^ b)",
                    "fold(0$, |a, b| a.wrapping_add(b))",
                    "max().unwrap_or(1)",
                    "min().unwrap_or(1)",
                ]);
                e(t, &format!("{from}.map(|{x}| @).{}", op.replace('$', t.name())), [body])
            }
            8 if t == T::Usize => {
                self.push(&x, V::S(u, false));
                let body = self.ex(T::Bool, d.max(1));
                if self.r.chance(50) {
                    e(t, &format!("{from}.filter(|&{x}| @).count()"), [body])
                } else {
                    e(t, &format!("{from}.position(|{x}| @).unwrap_or(77)"), [body])
                }
            }
            _ if t == T::Bool => {
                self.push(&x, V::S(u, false));
                let body = self.ex(T::Bool, d.max(1));
                let op = self.r.pick(&["any", "all"]);
                e(t, &format!("{{ let mut it = {from}; it.{op}(|{x}| @) }}"), [body])
            }
            _ => self.leaf(t),
        };
        self.pure = false;
        self.vars = vars;
        node
    }

    fn enum_match(&mut self, t: T, d: usize) -> Node {
        let Some(Var { name, v: V::Enum(k) }) = self.one(|v| matches!(v, V::Enum(_))) else {
            return self.leaf(t);
        };
        let (en, variants) = (self.enums[k].name.clone(), self.enums[k].variants.clone());
        let (mut text, mut parts) = (format!("(match {name} {{ "), vec![]);
        for (i, fields) in variants.iter().enumerate() {
            let names: Vec<String> = fields.iter().map(|_| self.fresh("m")).collect();
            let args = if names.is_empty() { String::new() } else { format!("({})", names.join(", ")) };
            text.push_str(&format!("{en}::V{i}{args} => @, "));
            parts.push(self.scope(|g| {
                for (n, &u) in names.iter().zip(fields) {
                    g.push(n, V::S(u, false));
                }
                g.ex(t, d)
            }));
        }
        text.push_str("})");
        e(t, &text, parts)
    }

    // ---- statements ----

    fn stmts(&mut self, n: usize) -> Vec<Node> {
        let mut out = vec![];
        for _ in 0..n {
            if self.left == 0 {
                break;
            }
            self.left -= 1;
            let s = self.stmt();
            out.push(s);
        }
        out
    }

    fn block(&mut self, n: usize) -> Node {
        let s = self.scope(|g| g.stmts(n));
        Node::block(s)
    }

    fn let_scalar(&mut self) -> Node {
        let t = self.any();
        let x = self.ex(t, 3);
        let v = self.fresh("v");
        self.push(&v, V::S(t, true));
        st(&format!("let mut {v}: {} = @;", t.name()), [x])
    }

    fn stmt(&mut self) -> Node {
        let deep = self.loops.len();
        for _ in 0..8 {
            let s = match self.r.below(100) {
                0..=13 => Some(self.let_scalar()),
                14..=29 => self.assign(),
                30..=45 => self.store(),
                46..=54 => {
                    let c = self.ex(T::Bool, 2);
                    let n = 1 + self.r.below(3);
                    let a = self.block(n);
                    if self.r.chance(50) {
                        let b = self.block(n);
                        Some(st("if @ @ else @", [c, a, b]))
                    } else {
                        Some(st("if @ @", [c, a]))
                    }
                }
                55..=62 if deep < 2 => self.dense(),
                63..=74 if deep < 2 => Some(self.a_loop()),
                75..=78 if deep < 2 => self.branch_cfg(),
                79..=82 if deep < 2 => self.library(),
                83..=85 => self.special(),
                86..=89 if deep < 2 => self.sroa_abi(),
                90..=92 if deep < 2 => self.alien_stress(),
                93 | 94 if deep < 2 => self.raw(),
                95 if deep > 0 => {
                    let c = self.ex(T::Bool, 2);
                    let word = if self.loops[deep - 1] && self.r.chance(50) { "continue" } else { "break" };
                    Some(st(&format!("if @ {{ {word}; }}"), [c]))
                }
                96 | 97 if self.ret.is_some() => {
                    let c = self.ex(T::Bool, 2);
                    let x = self.result();
                    Some(st("if @ { return @; }", [c, x]))
                }
                _ => None,
            };
            if let Some(s) = s {
                return s;
            }
        }
        self.let_scalar()
    }

    fn compound(&mut self, place: &str, t: T, d: usize) -> Node {
        let x = self.ex(t, d);
        if t == T::Bool {
            let op = self.r.pick(&["=", "&=", "|=", "^="]);
            return st(&format!("{place} {op} @;"), [x]);
        }
        if t.float() {
            let op = self.r.pick(&["=", "+=", "-=", "*=", "+="]);
            return st(&format!("{place} {op} @;"), [x]);
        }
        match self.r.below(12) {
            0 | 1 => st(&format!("{place} = {place}.wrapping_add(@);"), [x]),
            2 => st(&format!("{place} = {place}.max(@);"), [x]),
            3 => st(&format!("{place} = {place}.saturating_sub(@);"), [x]),
            4 => {
                let k = self.r.below(t.bits() as usize);
                st(&format!("{place} >>= {k};"), [])
            }
            _ => {
                let op = self.r.pick(&["=", "=", "+=", "+=", "-=", "*=", "^=", "|=", "&="]);
                st(&format!("{place} {op} @;"), [x])
            }
        }
    }

    fn assign(&mut self) -> Option<Node> {
        if self.r.chance(15)
            && let Some(Var { name, v: V::Struct(k, _) }) = self.one(|v| matches!(v, V::Struct(_, true)))
        {
            let i = self.r.below(self.structs[k].fields.len());
            let (t, len) = self.structs[k].fields[i];
            let place = if len == 0 { format!("{name}.f{i}") } else { format!("{name}.f{i}[{}]", self.r.below(len)) };
            return Some(self.compound(&place, t, 2));
        }
        let Var { name, v: V::S(t, _) } = self.one(|v| matches!(v, V::S(_, true)))? else { return None };
        Some(self.compound(&name, t, 3))
    }

    fn store(&mut self) -> Option<Node> {
        if self.r.chance(20)
            && let Some(Var { name, v: V::Cells(t) }) = self.one(|v| matches!(v, V::Cells(_)))
        {
            let (i, x) = (self.index(&name, 1), self.ex(t, 2));
            return Some(st(&format!("{name}[@].set(@);"), [i, x]));
        }
        let Var { name, v: V::Slice(t, _) } = self.one(|v| matches!(v, V::Slice(_, true)))? else { return None };
        let near: Vec<String> = self.inside.iter().filter(|i| i.1 == name).map(|i| i.0.clone()).collect();
        if !near.is_empty() && self.r.chance(70) {
            let i = near[self.r.below(near.len())].clone();
            return Some(self.compound(&format!("{name}[{i}]"), t, 3));
        }
        let i = self.index(&name, 1);
        Some(match self.r.below(5) {
            0 => {
                let j = self.index(&name, 1);
                st(&format!("{name}.swap(@, @);"), [i, j])
            }
            1 => {
                let x = self.ex(t, 2);
                st(&format!("{{ let (k, y) = (@, @); if let Some(p) = {name}.get_mut(k) {{ *p = y; }} }}"), [i, x])
            }
            _ => {
                let x = self.ex(t, 2);
                st(&format!("{name}[@] = @;"), [i, x])
            }
        })
    }

    /// A loop body: `head` declares what `vars` and `inside` name.
    fn body(&mut self, can_continue: bool, vars: Vec<(String, V)>, inside: Vec<(String, String)>) -> Vec<Node> {
        self.loops.push(can_continue);
        let n = 1 + self.r.below(4);
        let s = self.scope(|g| {
            for (n, v) in vars {
                g.push(&n, v);
            }
            g.inside.extend(inside);
            g.stmts(n)
        });
        self.loops.pop();
        s
    }

    fn a_loop(&mut self) -> Node {
        let i = self.fresh("i");
        let slices = self.names(|v| matches!(v, V::Slice(..) | V::Cells(_)));
        if slices.is_empty() || self.r.chance(15) {
            return self.counted(&i);
        }
        let s = slices[self.r.below(slices.len())].clone();
        let a = s.name.clone();
        let same: Vec<String> =
            slices.iter().filter(|o| o.name != a).map(|o| o.name.clone()).filter(|_| self.r.chance(60)).collect();
        // `n`: a bound below every length the body indexes.
        let mut bound = format!("{a}.len()");
        let mut inside = vec![(i.clone(), a.clone())];
        for o in &same {
            bound.push_str(&format!(".min({o}.len())"));
            inside.push((i.clone(), o.clone()));
        }
        let iv = vec![(i.clone(), V::S(T::Usize, false))];
        match self.r.below(16) {
            0..=4 => {
                let b = self.body(true, iv, inside);
                st(&format!("for {i} in 0..{bound} @"), [Node::block(b)])
            }
            5 => {
                let b = self.body(true, iv, inside);
                st(&format!("for {i} in (0..{bound}).rev() @"), [Node::block(b)])
            }
            6 => {
                let b = self.body(true, iv, inside);
                let k = 1 + self.r.below(5);
                st(&format!("for {i} in (0..{bound}).step_by({k}) @"), [Node::block(b)])
            }
            7 => {
                // Checked by the slice, not by the loop: panics if the other one is shorter.
                inside.truncate(1);
                if let Some(o) = same.first() {
                    inside.push((i.clone(), o.clone()));
                }
                let b = self.body(true, iv, inside);
                st(&format!("for {i} in 0..{a}.len() @"), [Node::block(b)])
            }
            8 | 9 => {
                let mut b = self.body(false, iv, inside);
                let k = if self.r.chance(70) { 1 } else { 1 + self.r.below(4) };
                b.push(Node::new(Kind::Fixed, &format!("{i} += {k};\n"), []));
                let n = self.fresh("n");
                st(&format!("let {n} = {bound}; let mut {i} = 0; while {i} < {n} @"), [Node::block(b)])
            }
            10 => {
                let mut b = self.body(true, iv, inside);
                b.insert(0, Node::new(Kind::Fixed, &format!("{i} -= 1;\n"), []));
                st(&format!("let mut {i} = {bound}; while {i} > 0 @"), [Node::block(b)])
            }
            11 | 12 => {
                // By reference: the slice itself is out of reach in the body.
                let x = self.fresh("x");
                let (V::Slice(t, w), name) = (s.v.clone(), a.clone()) else { return self.counted(&i) };
                let other = slices.iter().find(|o| o.name != a && matches!(o.v, V::Slice(..))).cloned();
                self.without(&name, |g| {
                    if w && g.r.chance(70) {
                        let place = format!("(*{x})");
                        let zip = other.filter(|_| g.r.chance(60));
                        let (y, mut vars) = (g.fresh("y"), vec![]);
                        let head = match &zip {
                            Some(o) => {
                                let V::Slice(u, _) = o.v else { unreachable!() };
                                vars.push((y.clone(), V::S(u, false)));
                                format!("for ({x}, &{y}) in {name}.iter_mut().zip({}.iter())", o.name)
                            }
                            None => format!("for {x} in {name}.iter_mut()"),
                        };
                        let old = g.fresh("o");
                        vars.push((old.clone(), V::S(t, false)));
                        let hidden = zip.map(|o| o.name).unwrap_or_default();
                        let b = g.without(&hidden, |g| {
                            let mut b = g.body(true, vars.clone(), vec![]);
                            let last = g.scope(|g| {
                                for (n, v) in vars {
                                    g.push(&n, v);
                                }
                                g.compound(&place, t, 3)
                            });
                            b.push(last);
                            b.insert(0, Node::new(Kind::Fixed, &format!("let {old} = *{x};\n"), []));
                            b
                        });
                        st(&format!("{head} @"), [Node::block(b)])
                    } else {
                        let b = g.body(true, vec![(x.clone(), V::S(t, false))], vec![]);
                        let how = g.r.pick(&["iter()", "iter().rev()", "iter().skip(1)", "iter().step_by(3)"]);
                        st(&format!("for &{x} in {name}.{how} @"), [Node::block(b)])
                    }
                })
            }
            13 => {
                let (V::Slice(t, _), name) = (s.v.clone(), a.clone()) else { return self.counted(&i) };
                let (c, k) = (self.fresh("c"), 1 + self.r.below(8));
                let how = self.r.pick(&["chunks", "chunks_exact", "windows", "rchunks"]);
                let write = matches!(s.v, V::Slice(_, true)) && how != "windows" && how != "rchunks";
                self.without(&name, |g| {
                    let b = g.body(true, vec![(c.clone(), V::Slice(t, write))], vec![]);
                    let how = if write { format!("{how}_mut") } else { how.to_string() };
                    st(&format!("for {c} in {name}.{how}({k}) @"), [Node::block(b)])
                })
            }
            14 => {
                // The end is a value the optimizer must bound.
                let end = self.ex(T::Usize, 1);
                let b = self.body(true, iv, inside);
                let k = self.r.below(70);
                st(&format!("for {i} in 0..(@ % {}) @", k + 1), [end, Node::block(b)])
            }
            _ => {
                let mut b = self.body(false, iv, inside);
                b.insert(0, Node::new(Kind::Fixed, &format!("if {i} >= {bound} {{ break; }}\n"), []));
                b.push(Node::new(Kind::Fixed, &format!("{i} += 1;\n"), []));
                st(&format!("let mut {i} = 0; loop @"), [Node::block(b)])
            }
        }
    }

    /// An expression without panics, calls and memory, of names of type `t` and of others: what lanes can compute.
    fn lane(&mut self, t: T, of: &[(String, T)], d: usize) -> Node {
        let same: Vec<&String> = of.iter().filter(|o| o.1 == t).map(|o| &o.0).collect();
        if d == 0 || self.r.chance(15) {
            return match self.r.below(6) {
                0 => self.lit(t),
                1 if !of.is_empty() && t != T::Bool => {
                    let (x, u) = of[self.r.below(of.len())].clone();
                    let x = if u == T::Bool { format!("({x} as u8)") } else { x };
                    e(t, &format!("({x} as {})", t.name()), [])
                }
                _ if !same.is_empty() => {
                    let x = same[self.r.below(same.len())].clone();
                    e(t, &x, [])
                }
                _ => self.lit(t),
            };
        }
        let d = d - 1;
        if self.r.chance(20) {
            let (c, a, b) = (self.lane_test(of, d), self.lane(t, of, d), self.lane(t, of, d));
            return e(t, "(if @ { @ } else { @ })", [c, a, b]);
        }
        if t == T::Bool {
            return self.lane_test(of, d);
        }
        let (a, b) = (self.lane(t, of, d), self.lane(t, of, d));
        if t.float() {
            return match self.r.below(6) {
                0 => e(t, "(@).abs()", [a]),
                1 => e(t, "(-(@))", [a]),
                2 => e(t, "(@ - @)", [a, b]),
                3 => e(t, "(@ * @)", [a, b]),
                4 => e(t, "(@ / @)", [a, b]),
                _ => e(t, "(@ + @)", [a, b]),
            };
        }
        let k = self.r.below(8);
        match self.r.below(17) {
            0 | 1 => e(t, "(@).wrapping_add(@)", [a, b]),
            2 | 3 => e(t, "(@).wrapping_sub(@)", [a, b]),
            4 => e(t, "(@).wrapping_mul(@)", [a, b]),
            5 => e(t, "(@ & @)", [a, b]),
            6 => e(t, "(@ | @)", [a, b]),
            7 => e(t, "(@ ^ @)", [a, b]),
            8 => e(t, "(@).min(@)", [a, b]),
            9 => e(t, "(@).max(@)", [a, b]),
            10 => e(t, &format!("((@).abs_diff(@) as {})", t.name()), [a, b]),
            11 => e(t, "(@).saturating_add(@)", [a, b]),
            12 => e(t, "(@).saturating_sub(@)", [a, b]),
            13 => e(t, &format!("(@ >> {k})"), [a]),
            14 => e(t, &format!("(@ << {k})"), [a]),
            15 => e(t, "(!@)", [a]),
            _ => e(t, &format!("((@).count_ones() as {})", t.name()), [a]),
        }
    }

    fn lane_test(&mut self, of: &[(String, T)], d: usize) -> Node {
        let u = if of.is_empty() { T::I32 } else { of[self.r.below(of.len())].1 };
        let (a, b) = (self.lane(u, of, d), self.lane(u, of, 0));
        let how = if u == T::Bool { "==" } else { self.r.pick(&["<", "<=", ">", ">=", "==", "!="]) };
        e(T::Bool, &format!("(@ {how} @)"), [a, b])
    }

    /// A loop with next to nothing in it: what vectorizers, loop idioms and memory passes take. (The bodies of `a_loop`
    /// have too much in them.) Whatever it finds is printed.
    fn dense(&mut self) -> Option<Node> {
        let Var { name: a, v: V::Slice(t, _) } = self.one(|v| matches!(v, V::Slice(_, true)))? else { return None };
        let others = self.names(|v| matches!(v, V::Slice(..)));
        let others: Vec<Var> = others.into_iter().filter(|o| o.name != a).collect();
        let other = (!others.is_empty()).then(|| others[self.r.below(others.len())].clone());
        let other = other.and_then(|o| if let V::Slice(u, _) = o.v { Some((o.name, u)) } else { None });
        // Values from outside the loop.
        let mut outer = self.names(|v| matches!(v, V::S(..)));
        while outer.len() > 2 {
            let k = self.r.below(outer.len());
            outer.swap_remove(k);
        }
        let outer: Vec<(String, T)> =
            outer.into_iter().filter_map(|o| if let V::S(u, _) = o.v { Some((o.name, u)) } else { None }).collect();
        let (i, x, y, z) = (self.fresh("i"), self.fresh("x"), self.fresh("y"), self.fresh("z"));
        // (Inside a loop it would print too much.)
        let quiet = !self.loops.is_empty();
        let show = |v: &str| if quiet { format!("bb({v});") } else { format!("put(\"{v}\", &{v});") };
        Some(match self.r.below(18) {
            // Stores of which the second hides the first, sometimes.
            0..=2 => {
                let mut of = outer.clone();
                let head = match &other {
                    Some((b, u)) if self.r.chance(70) => {
                        of.push((y.clone(), *u));
                        format!("for ({x}, &{y}) in {a}.iter_mut().zip({b}.iter())")
                    }
                    _ => format!("for {x} in {a}.iter_mut()"),
                };
                let always = if self.r.chance(60) { self.lit(t) } else { self.lane(t, &of, 1) };
                let (c, v) = (self.lane_test(&of, 1), self.lane(t, &of, 1));
                st(&format!("{head} {{ *{x} = @; if @ {{ *{x} = @; }} }}"), [always, c, v])
            }
            // The same by index, with the condition on the counter.
            3 => {
                let of = [&outer[..], &[(i.clone(), T::Usize)]].concat();
                let (v, w, k) = (self.lit(t), self.lane(t, &of, 1), 1 + self.r.below(20));
                let c = self.r.pick(&["% 3 == 1", "> K", "< K", "== K", "& 1 != 0"]).replace('K', &k.to_string());
                st(&format!("for {i} in 0..{a}.len() {{ {a}[{i}] = @; if {i} {c} {{ {a}[{i}] = @; }} }}"), [v, w])
            }
            // Every element from its old value and the other slice's.
            4 | 5 => {
                let mut of = [&outer[..], &[(z.clone(), t)]].concat();
                let head = match &other {
                    Some((b, u)) => {
                        of.push((y.clone(), *u));
                        format!("for ({x}, &{y}) in {a}.iter_mut().zip({b}.iter())")
                    }
                    None => format!("for {x} in {a}.iter_mut()"),
                };
                let (v, c) = (self.lane(t, &of, 3), self.lane_test(&of, 1));
                if self.r.chance(30) {
                    st(&format!("{head} {{ let {z} = *{x}; if @ {{ *{x} = @; }} }}"), [c, v])
                } else {
                    st(&format!("{head} {{ let {z} = *{x}; *{x} = @; }}"), [v])
                }
            }
            // An element from one a few places before or behind, stored and loaded again.
            6 => {
                let of = [&outer[..], &[(z.clone(), t), (i.clone(), T::Usize)]].concat();
                let (v, w, k) =
                    (self.lane(t, &of, 2), self.lane(t, &[(x.clone(), t), (z.clone(), t)], 1), 1 + self.r.below(9));
                let (from, to) = if self.r.chance(50) {
                    (String::new(), format!(" + {k}"))
                } else {
                    (format!(" + {k}"), String::new())
                };
                st(
                    &format!(
                        "for {i} in 0..{a}.len().saturating_sub({k}) {{ let {z} = {a}[{i}{from}]; {a}[{i}{to}] = @; \
                         let {x} = {a}[{i}]; {a}[{i}{to}] = @; }}"
                    ),
                    [v, w],
                )
            }
            // Two views of the same cells, a few places apart.
            7 => {
                let c = self.names(|v| matches!(v, V::Cells(_)));
                let (Some(p), Some(q)) = (c.first(), c.last()) else { return None };
                let V::Cells(u) = p.v else { return None };
                let (p, q) = if self.r.chance(50) { (&p.name, &q.name) } else { (&q.name, &p.name) };
                let of = [&outer[..], &[(z.clone(), u)]].concat();
                let v = self.lane(u, &of, 2);
                st(&format!("for ({x}, {y}) in {p}.iter().zip({q}.iter()) {{ let {z} = {x}.get(); {y}.set(@); }}"), [v])
            }
            // Sums and the like.
            8 | 9 => {
                let u = self.elem();
                let mut of = vec![(x.clone(), t)];
                let head = match &other {
                    Some((b, w)) if self.r.chance(60) => {
                        of.push((y.clone(), *w));
                        format!("for (&{x}, &{y}) in {a}.iter().zip({b}.iter())")
                    }
                    _ => format!("for &{x} in {a}.iter()"),
                };
                let (first, v, c) = (self.lit(u), self.lane(u, &of, 2), self.lane_test(&of, 1));
                let step = match (u.float(), u == T::Bool) {
                    (true, _) => format!("{z} += @;"),
                    (_, true) => format!("{z} ^= @;"),
                    _ => {
                        let how = ["wrapping_add", "wrapping_add", "wrapping_mul", "min", "max", "wrapping_sub"];
                        format!("{z} = {z}.{}(@);", self.r.pick(&how))
                    }
                };
                let (n, shown) = (u.name(), show(&z));
                if self.r.chance(40) {
                    st(&format!("let mut {z}: {n} = @; {head} {{ if @ {{ {step} }} }} {shown}"), [first, c, v])
                } else {
                    st(&format!("let mut {z}: {n} = @; {head} {{ {step} }} {shown}"), [first, v])
                }
            }
            // Searches in a part of the slice; what is looked for often lies right before or behind it.
            10 | 11 => {
                let (from, to) = (self.r.below(3), self.r.below(3));
                let wanted = self.lane(t, &outer, 0);
                let near = self.r.pick(&["to", "from.wrapping_sub(1)", "from", "to.wrapping_sub(1)"]);
                let how = self.r.pick(&[
                    "position(|&v| v == w)",
                    "any(|&v| v == w)",
                    "all(|&v| v != w)",
                    "rposition(|&v| v == w)",
                    "find(|v| **v == w).is_some()",
                    "position(|&v| v > w)",
                    "take_while(|v| **v != w).count()",
                    "filter(|v| **v == w).count()",
                ]);
                st(
                    &format!(
                        "let {z} = {{ let to = {a}.len().saturating_sub({to}); let from = {from}.min(to); \
                         let w = {a}.get({near}).copied().unwrap_or(@); {a}[from..to].iter().{how} as usize }}; {}",
                        show(&z)
                    )
                    .replace("position(|&v| v == w) as usize", "position(|&v| v == w).unwrap_or(999)")
                    .replace("position(|&v| v > w) as usize", "position(|&v| v > w).unwrap_or(999)"),
                    [wanted],
                )
            }
            // Bitwise reductions, 2-slice dot products, and 2-accumulator unrolled reductions (NEON/SSE2/f32/f64).
            12 | 13 => {
                let shown = show(&z);
                if t.float() {
                    let (f0, f1) = (self.lit(t), self.lit(t));
                    let n = t.name();
                    if let Some((b, u)) = &other
                        && *u == t
                    {
                        st(
                            &format!(
                                "let mut {z}: {n} = @; let {i} = {a}.len().min({b}.len()); \
                                 for {x} in 0..{i} {{ {z} += {a}[{x}] * {b}[{x}]; }} \
                                 let mut {y}: {n} = @; for &v in {a}.iter() {{ {y} = ({y} + v).min({y}) + 0.0; }} \
                                 {z} += {y}; {shown}"
                            ),
                            [f0, f1],
                        )
                    } else {
                        st(
                            &format!(
                                "let mut {z}: {n} = @; let mut {y}: {n} = @; \
                                 for {x} in 0..{a}.len() {{ if {x} & 1 == 0 {{ {z} += {a}[{x}]; }} else {{ {y} += {a}[{x}]; }} }} \
                                 {z} += {y}; {shown}"
                            ),
                            [f0, f1],
                        )
                    }
                } else if t != T::Bool {
                    let n = t.name();
                    let init = self.lit(t);
                    if let Some((b, u)) = &other
                        && *u == t
                    {
                        st(
                            &format!(
                                "let mut {z}: {n} = @; let {i} = {a}.len().min({b}.len()); \
                                 for {x} in 0..{i} {{ {z} = {z}.wrapping_add({a}[{x}].wrapping_mul({b}[{x}])); }} {shown}"
                            ),
                            [init],
                        )
                    } else {
                        let op = self.r.pick(&["^=", "|=", "&="]);
                        st(
                            &format!(
                                "let mut {z}: {n} = @; let mut {y}: {n} = {z}; \
                                 for {i} in 0..{a}.len() {{ let v = {a}[{i}]; {z} {op} v; \
                                 if {i} & 1 == 0 {{ {y} = {y}.wrapping_add(v); }} else {{ {y} = {y}.wrapping_sub(v); }} }} \
                                 {z} ^= {y}; {shown}"
                            ),
                            [init],
                        )
                    }
                } else {
                    let init = self.lit(T::Usize);
                    st(
                        &format!(
                            "let mut {z}: usize = @; for &{x} in {a}.iter() {{ if {x} {{ {z} = {z}.wrapping_add(1); }} }} {shown}"
                        ),
                        [init],
                    )
                }
            }
            // Explicit index early-exit scans (memchr / memcmp / range-scan for SIMD umaxv/pmovmskb).
            14 | 15 => {
                let shown = show(&z);
                if let Some((b, u)) = &other
                    && *u == t
                    && self.r.chance(45)
                {
                    st(
                        &format!(
                            "let {i} = {a}.len().min({b}.len()); let mut {z}: usize = {i}; \
                             for {x} in 0..{i} {{ if {a}[{x}] != {b}[{x}] {{ {z} = {x}; break; }} }} {shown}"
                        ),
                        [],
                    )
                } else if !t.float() && t != T::Bool && self.r.chance(40) {
                    let (lo, hi) = (self.lit(t), self.lit(t));
                    st(
                        &format!(
                            "let {z}: usize = {{ let ({x}, {y}) = (@, @); \
                             let (lo, hi) = if {x} <= {y} {{ ({x}, {y}) }} else {{ ({y}, {x}) }}; \
                             let mut hit = {a}.len(); \
                             for {i} in 0..{a}.len() {{ let v = {a}[{i}]; if v >= lo && v <= hi {{ hit = {i}; break; }} }} hit }}; {shown}"
                        ),
                        [lo, hi],
                    )
                } else {
                    let wanted = self.lit(t);
                    let probe = self.r.pick(&["0", "15", "16", "31", "32", "len.saturating_sub(1)", "len / 2", "len"]);
                    st(
                        &format!(
                            "let {z}: usize = {{ let len = {a}.len(); let w = {a}.get({probe}).copied().unwrap_or(@); \
                             let mut hit = usize::MAX; \
                             for {i} in 0..len {{ if {a}[{i}] == w {{ hit = {i}; break; }} }} hit }}; {shown}"
                        ),
                        [wanted],
                    )
                }
            }
            // SLP straight-line 4-lane / 2-lane vectorizable blocks + aliasing dependency-chain hazard.
            _ => {
                let shown = show(&z);
                let slp_t = if t != T::Bool && t.bits() <= 64 {
                    t
                } else {
                    self.r.pick(&[T::U32, T::I32, T::F32, T::U64, T::F64, T::U16, T::U8])
                };
                let sn = slp_t.name();
                let (e0, e1, e2, e3) = (
                    self.lane(slp_t, &outer, 1),
                    self.lane(slp_t, &outer, 1),
                    self.lane(slp_t, &outer, 1),
                    self.lane(slp_t, &outer, 1),
                );
                let k = self.lane(slp_t, &outer, 1);
                if slp_t == t && !t.float() && self.r.chance(50) {
                    // Runtime slice-backed 4-lane SLP load/ALU/store (and 4-lane alias hazard).
                    let op = self.r.pick(&["wrapping_add", "wrapping_sub", "wrapping_mul"]);
                    if self.r.chance(30) {
                        st(
                            &format!(
                                "let {y}: {sn} = @; if {a}.len() >= 5 {{ \
                                 {a}[1] = {a}[0].{op}({y}); {a}[2] = {a}[1].{op}({y}); \
                                 {a}[3] = {a}[2].{op}({y}); {a}[4] = {a}[3].{op}({y}); }}"
                            ),
                            [k],
                        )
                    } else {
                        st(
                            &format!(
                                "let {y}: {sn} = @; let mut {z}: [{sn}; 4] = [0; 4]; \
                                 if {a}.len() >= 4 {{ \
                                 {z}[0] = {a}[0].{op}({y}) ^ 1; {z}[1] = {a}[1].{op}({y}) ^ 2; \
                                 {z}[2] = {a}[2].{op}({y}) ^ 3; {z}[3] = {a}[3].{op}({y}) ^ 4; \
                                 {a}[0] = {z}[0]; {a}[1] = {z}[1]; {a}[2] = {z}[2]; {a}[3] = {z}[3]; }} {shown}"
                            ),
                            [k],
                        )
                    }
                } else if slp_t.float() {
                    if self.r.chance(30) {
                        st(
                            &format!(
                                "let mut {z}: [{sn}; 4] = [bb(@), bb(@), bb(@), bb(@)]; let {y}: {sn} = bb(@); \
                                 {z}[1] = {z}[0] + {y}; {z}[2] = {z}[1] * {y}; {z}[3] = {z}[2] - {y}; {shown}"
                            ),
                            [e0, e1, e2, e3, k],
                        )
                    } else {
                        st(
                            &format!(
                                "let {x}: [{sn}; 4] = [bb(@), bb(@), bb(@), bb(@)]; let {y}: {sn} = bb(@); \
                                 let mut {z}: [{sn}; 4] = [0.0; 4]; \
                                 {z}[0] = {x}[0] * {y} + 1.0; {z}[1] = {x}[1] * {y} + 2.0; \
                                 {z}[2] = {x}[2] * {y} + 3.0; {z}[3] = {x}[3] * {y} + 4.0; {shown}"
                            ),
                            [e0, e1, e2, e3, k],
                        )
                    }
                } else if self.r.chance(30) {
                    st(
                        &format!(
                            "let mut {z}: [{sn}; 4] = [bb(@), bb(@), bb(@), bb(@)]; let {y}: {sn} = bb(@); \
                             {z}[1] = {z}[0].wrapping_add({y}); {z}[2] = {z}[1].wrapping_add({y}); \
                             {z}[3] = {z}[2].wrapping_add({y}); {shown}"
                        ),
                        [e0, e1, e2, e3, k],
                    )
                } else {
                    let op = self.r.pick(&["wrapping_add", "wrapping_sub", "wrapping_mul"]);
                    st(
                        &format!(
                            "let {x}: [{sn}; 4] = [bb(@), bb(@), bb(@), bb(@)]; let {y}: {sn} = bb(@); \
                             let mut {z}: [{sn}; 4] = [0; 4]; \
                             {z}[0] = {x}[0].{op}({y}) ^ 1; {z}[1] = {x}[1].{op}({y}) ^ 2; \
                             {z}[2] = {x}[2].{op}({y}) ^ 3; {z}[3] = {x}[3].{op}({y}) ^ 4; {shown}"
                        ),
                        [e0, e1, e2, e3, k],
                    )
                }
            }
        })
    }

    /// A loop over numbers of any type.
    fn counted(&mut self, i: &str) -> Node {
        let t = self.any_int();
        let n = t.name();
        let most = if self.loops.is_empty() { 60 } else { 12 };
        let (lo, x, k) = (self.ex(t, 1), self.ex(t, 1), 1 + self.r.below(most));
        let iv = vec![(i.to_string(), V::S(t, false))];
        match self.r.below(5) {
            0 | 1 => {
                let b = self.body(true, iv, vec![]);
                st(&format!("for {i} in 0..(@ % {k}) @"), [x, Node::block(b)])
            }
            2 => {
                let b = self.body(true, iv, vec![]);
                st(&format!("for {i} in {n}::MAX - {k}..={n}::MAX @"), [Node::block(b)])
            }
            3 => {
                let b = self.body(true, iv, vec![]);
                let l = self.fresh("l");
                st(&format!("let {l} = @; for {i} in {l}..{l}.saturating_add({k}) @"), [lo, Node::block(b)])
            }
            _ => {
                let step = 1 + self.r.below(3);
                let mut b = self.body(false, iv, vec![]);
                b.push(Node::new(Kind::Fixed, &format!("{i} = {i}.wrapping_add({step});\n"), []));
                let c = self.fresh("c");
                b.push(Node::new(Kind::Fixed, &format!("{c} -= 1;\n"), []));
                st(&format!("let mut {c} = {k}u8; let mut {i}: {n} = @; while {c} != 0 @"), [lo, Node::block(b)])
            }
        }
    }

    /// Whole-slice operations of the library.
    fn library(&mut self) -> Option<Node> {
        let Var { name: a, v: V::Slice(t, _) } = self.one(|v| matches!(v, V::Slice(_, true)))? else { return None };
        Some(match self.r.below(9) {
            0 => {
                let x = self.ex(t, 1);
                st(&format!("{a}.fill(@);"), [x])
            }
            1 => st(&format!("{a}.reverse();"), []),
            2 => {
                let k = self.ex(T::Usize, 1);
                st(&format!("{a}.rotate_left(@ % ({a}.len() + 1));"), [k])
            }
            3 | 4 => {
                let (x, y) = (self.r.below(6), self.r.below(6));
                st(
                    &format!(
                        "if {a}.len() > {} {{ let n = {a}.len() - {}; {a}.copy_within({x}..{x} + n, {y}); }}",
                        x.max(y),
                        x.max(y)
                    ),
                    [],
                )
            }
            5 | 6 => {
                let of = self.names(|v| matches!(v, V::Slice(u, _) if *u == t));
                let b = of.iter().find(|b| b.name != a)?.name.clone();
                st(&format!("{{ let n = {a}.len().min({b}.len()); {a}[..n].copy_from_slice(&{b}[..n]); }}"), [])
            }
            7 if !t.float() => st(&format!("{a}.sort_unstable();"), []),
            _ => {
                // Two disjoint halves of one slice.
                let (l, r) = (self.fresh("l"), self.fresh("r"));
                let k = self.ex(T::Usize, 1);
                let b = self.without(&a, |g| {
                    g.scope(|g| {
                        g.push(&l, V::Slice(t, true));
                        g.push(&r, V::Slice(t, true));
                        g.stmts(3)
                    })
                });
                st(
                    &format!("{{ let k = @ % ({a}.len() + 1); let ({l}, {r}) = {a}.split_at_mut(k); @ }}"),
                    [k, Node::block(b)],
                )
            }
        })
    }

    /// Volatile and atomic accesses, drops, closures, dyn calls, struct copies.
    fn special(&mut self) -> Option<Node> {
        Some(match self.r.below(10) {
            0 => {
                let Var { name, v: V::S(t, _) } = self.one(|v| matches!(v, V::S(_, true)))? else { return None };
                let x = self.ex(t, 2);
                st(&format!("unsafe {{ std::ptr::write_volatile(&mut {name}, @); }}"), [x])
            }
            1 => {
                let Var { name, v: V::S(t, _) } = self.one(|v| matches!(v, V::S(..)))? else { return None };
                let v = self.fresh("v");
                self.push(&v, V::S(t, true));
                st(&format!("let mut {v} = unsafe {{ std::ptr::read_volatile(&{name}) }};"), [])
            }
            2 | 3 => {
                let (s, t) = self.r.pick(&[("A8", T::U8), ("A32", T::U32), ("A64", T::U64)]);
                let x = self.ex(t, 2);
                let op = self.r.pick(&["fetch_add", "fetch_xor", "swap", "fetch_max", "fetch_sub"]);
                let v = self.fresh("v");
                self.push(&v, V::S(t, true));
                st(&format!("let mut {v} = {s}.{op}(@, Relaxed);"), [x])
            }
            4 | 5 => {
                let log = self.one(|v| matches!(v, V::Log))?.name;
                let x = self.ex(T::U64, 1);
                let g = self.fresh("g");
                st(&format!("let {g} = G({log}, @);"), [x])
            }
            6 => {
                let (t, u) = (self.any(), self.any());
                let (f, x, v) = (self.fresh("f"), self.fresh("x"), self.fresh("v"));
                let vars = self.vars.clone();
                self.vars.retain(|v| matches!(v.v, V::S(..)));
                self.pure = true;
                self.push(&x, V::S(u, false));
                let body = self.ex(t, 2);
                self.pure = false;
                self.vars = vars;
                let (a, b) = (self.ex(u, 1), self.ex(u, 1));
                let (c, op) =
                    (self.ex(T::Bool, 1), format!("let {f} = move |{x}: {}| -> {} {{ @ }};", u.name(), t.name()));
                self.push(&v, V::S(t, true));
                st(&format!("{op} let mut {v} = if @ {{ {f}(@) }} else {{ {f}(@) }};"), [body, c, a, b])
            }
            7 => {
                let Var { name, v: V::Dyn(t) } = self.one(|v| matches!(v, V::Dyn(_)))? else { return None };
                let x = self.ex(t, 2);
                let v = self.fresh("v");
                self.push(&v, V::S(t, true));
                st(&format!("let mut {v}: {} = {name}.go(@);", t.name()), [x])
            }
            8 => {
                let Var { name, v: V::Struct(k, _) } = self.one(|v| matches!(v, V::Struct(..)))? else { return None };
                let q = self.fresh("q");
                self.push(&q, V::Struct(k, true));
                let sname = self.structs[k].name.clone();
                st(&format!("let mut {q}: {sname} = {name}.clone();"), [])
            }
            _ => {
                let Var { name, v: V::Raw(t) } = self.one(|v| matches!(v, V::Raw(_)))? else { return None };
                let x = self.ex(t, 2);
                let v = self.fresh("v");
                self.push(&v, V::S(t, true));
                st(
                    &format!("let mut {v} = @; unsafe {{ let old = *{name}.get(); *{name}.get() = {v}; {v} = old; }}"),
                    [x],
                )
            }
        })
    }

    /// Loops over raw pointers: overlapping, unaligned, of another type than the slice.
    fn raw(&mut self) -> Option<Node> {
        let Var { name: a, v: V::Slice(t, _) } = self.one(|v| matches!(v, V::Slice(_, true)))? else { return None };
        let (x, n) = (self.fresh("x"), t.name());
        let offs = [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32];
        let (k1, k2) = if self.r.chance(50) {
            (self.r.below(9), self.r.below(9))
        } else {
            (self.r.pick(&offs), self.r.pick(&offs))
        };
        let most = k1.max(k2).to_string();
        let with = [
            ("$a", a.as_str()),
            ("$x", &x),
            ("$t", n),
            ("$1", &k1.to_string()),
            ("$2", &k2.to_string()),
            ("$m", &most),
        ];
        let scalars = |g: &mut Gen, vars: &[(&str, T)], t: T| {
            let old = g.vars.clone();
            g.vars.retain(|v| matches!(v.v, V::S(..)));
            for (n, u) in vars {
                g.push(n, V::S(*u, false));
            }
            let pure = std::mem::replace(&mut g.pure, true);
            let body = g.ex(t, 2);
            g.pure = pure;
            g.vars = old;
            body
        };
        Some(match self.r.below(8) {
            // One buffer, two pointers into it a few elements apart (tests runtime alias checks).
            0 | 1 => {
                let body = scalars(self, &[(&x, t)], t);
                let walk = self.r.pick(&[
                    "while s != e { let $x = *s; *d = @; s = s.add(1); d = d.add(1); }",
                    "for i in 0..n { let $x = *s.add(i); *d.add(i) = @; }",
                    "let mut i = n; while i > 0 { i -= 1; let $x = *s.add(i); *d.add(i) = @; }",
                    "let mut i = 0isize; while i < n as isize { let $x = *s.offset(i); d.offset(i).write(@); i += 1; }",
                ]);
                let text = format!(
                    "if $a.len() > $m {{ let n = $a.len() - $m; let p = $a.as_mut_ptr(); unsafe {{ \
                     let (mut s, mut d, e) = (p.add($1) as *const $t, p.add($2), p.add($1 + n) as *const $t); {walk} }} }}"
                );
                st(&fill(&text, &with), [body])
            }
            // Three-pointer overlapping binary-op loop (classic SIMD runtime alias disambiguation trap!).
            2 if t != T::Bool => {
                let k3 = self.r.pick(&offs);
                let m3 = k1.max(k2).max(k3);
                let expr = if t.float() {
                    self.r.pick(&["va + vb", "va * vb - va", "va - vb"])
                } else {
                    self.r.pick(&[
                        "va.wrapping_add(vb)",
                        "va.wrapping_sub(vb)",
                        "va.wrapping_mul(vb)",
                        "va ^ vb",
                    ])
                };
                let text = format!(
                    "if {a}.len() > {m3} {{ let n = {a}.len() - {m3}; let p = {a}.as_mut_ptr(); unsafe {{ \
                     let (s1, s2, d) = (p.add({k1}) as *const {n}, p.add({k2}) as *const {n}, p.add({k3})); \
                     for i in 0..n {{ let (va, vb) = (*s1.add(i), *s2.add(i)); *d.add(i) = {expr}; }} }} }}"
                );
                st(&text, [])
            }
            // Its bytes, read as another type at any alignment.
            3 | 4 if t != T::Bool => {
                let u = self.r.pick(&[T::U8, T::U16, T::U32, T::U64, T::I32, T::I64, T::U128]);
                let v = self.fresh("v");
                self.push(&v, V::S(u, true));
                let acc = v.clone();
                let bytes = if t.float() { "" } else { "*(p.add($1) as *mut u8) ^= 1;" };
                let body = scalars(self, &[(&x, u), (&acc, u)], u);
                let text = format!(
                    "let mut $v: $u = 1; {{ let size = std::mem::size_of_val(&$a[..]); let p = $a.as_mut_ptr() as *mut u8; \
                     let mut i = $1; while i + {} <= size {{ unsafe {{ let $x = (p.add(i) as *const $u).read_unaligned(); $v = @; }} \
                     i += {}; }} if size > $1 {{ unsafe {{ {bytes} }} }} }}",
                    u.bits() / 8,
                    1 + self.r.below(9)
                );
                // (Floats: a NaN's bytes could differ, so theirs are not looked at.)
                let text = if t.float() { text.replace("while i +", "while false && i +") } else { text };
                st(&fill(&fill(&text, &[("$v", &v), ("$u", u.name())]), &with), [body])
            }
            // An unaligned store and what it did to the elements.
            5 if t.int() => {
                let u = self.r.pick(&[T::U16, T::U32, T::U64, T::U128]);
                let val = self.ex(u, 1);
                let text = "{ let size = std::mem::size_of_val(&$a[..]); if size >= $1 + 16 { unsafe { \
                            ($a.as_mut_ptr() as *mut u8).add($1).cast::<$u>().write_unaligned(@); } } }";
                st(&fill(&fill(text, &[("$u", u.name())]), &with), [val])
            }
            // memmove and memcpy with lengths known only when run.
            _ => {
                let k = self.ex(T::Usize, 1);
                let text = "if $a.len() > $m { let n = @ % ($a.len() - $m + 1); let p = $a.as_mut_ptr(); \
                            unsafe { std::ptr::copy(p.add($1), p.add($2), n); } }";
                st(&fill(text, &with), [k])
            }
        })
    }

    /// Branch-heavy & CFG-heavy patterns: ccmp/csel/cmov chains, correlated jump-threading,
    /// loop unswitching/peeling, dense+sparse multi-way enum switches, and inner catch_unwind + drops.
    fn branch_cfg(&mut self) -> Option<Node> {
        let quiet = !self.loops.is_empty();
        let show = |v: &str| if quiet { format!("bb({v});") } else { format!("put(\"{v}\", &{v});") };
        Some(match self.r.below(6) {
            // Compound &&/|| nested if-else chain (ccmp + csel/cmov synthesis target).
            0 => {
                let t = self.r.pick(&[T::I32, T::U32, T::I64, T::U64, T::U8, T::I16]);
                let n = t.name();
                let (a, b, c, d, x, y, z) = (
                    self.ex(t, 1),
                    self.ex(t, 1),
                    self.ex(t, 1),
                    self.ex(t, 1),
                    self.ex(t, 1),
                    self.ex(t, 1),
                    self.ex(t, 1),
                );
                let r = self.fresh("bc");
                self.push(&r, V::S(t, true));
                st(
                    &format!(
                        "let mut {r}: {n} = {{ let (ba, bb_, bc_, bd): ({n}, {n}, {n}, {n}) = (@, @, @, @); \
                         if (ba < bb_ && bc_ != bd) || (ba == bc_ && bb_ >= bd) {{ @ }} \
                         else if ba > bb_ && (bc_ & 1) == 0 && bd != 0 {{ @ }} \
                         else if (ba ^ bb_) == 0 || bc_ < bd {{ @ }} \
                         else {{ ba.wrapping_add(bd) }} }};"
                    ),
                    [a, b, c, d, x, y, z],
                )
            }
            // Correlated merge tag -> jump-threading & hot-merge tail-duplication target.
            1 => {
                let (c1, c2) = (self.ex(T::Bool, 2), self.ex(T::Bool, 2));
                let (e1, e2, e3) = (self.ex(T::U64, 1), self.ex(T::U64, 1), self.ex(T::U64, 1));
                let r = self.fresh("jt");
                self.push(&r, V::S(T::U64, true));
                st(
                    &format!(
                        "let mut {r}: u64 = {{ let mut acc: u64 = @; \
                         let tag: u8 = if @ {{ acc = acc.wrapping_add(@); 1 }} \
                         else if @ {{ acc = acc.wrapping_mul(3) ^ (@); 2 }} \
                         else {{ acc = acc.rotate_left(7); 0 }}; \
                         if tag == 1 {{ acc ^= 0x55aa; }} \
                         else if tag == 2 {{ acc = acc.wrapping_sub(19); }} \
                         else {{ acc = acc.wrapping_add(7); }} acc }};"
                    ),
                    [e1, c1, e2, c2, e3],
                )
            }
            // Loop unswitching (loop-invariant condition) + first-iteration loop peeling (i == 0).
            2 => {
                let Var { name: s, v: V::Slice(t, _) } = self.one(|v| matches!(v, V::Slice(_, true)))? else {
                    return None;
                };
                if t == T::Bool {
                    return None;
                }
                let flag = self.ex(T::Bool, 1);
                let (k1, k2) = (self.ex(t, 1), self.ex(t, 1));
                let (i, acc) = (self.fresh("i"), self.fresh("acc"));
                let n = t.name();
                let (op1, op2) = if t.float() {
                    ("{s}[{i}] = {s}[{i}] + fk1; acc += {s}[{i}];", "{s}[{i}] = {s}[{i}] - fk2; acc -= {s}[{i}];")
                } else {
                    (
                        "{s}[{i}] = {s}[{i}].wrapping_add(fk1); acc = acc.wrapping_add({s}[{i}]);",
                        "{s}[{i}] = {s}[{i}].wrapping_sub(fk2); acc = acc ^ {s}[{i}];",
                    )
                };
                let op1 = op1.replace("{s}", &s).replace("{i}", &i);
                let op2 = op2.replace("{s}", &s).replace("{i}", &i);
                let init = if t.float() { "0.0" } else { "0" };
                let shown = show(&acc);
                if self.r.chance(50) {
                    st(
                        &format!(
                            "let {acc}: {n} = {{ let flg = @; let (fk1, fk2): ({n}, {n}) = (@, @); let mut acc: {n} = {init}; \
                             for {i} in 0..{s}.len() {{ if flg {{ {op1} }} else {{ {op2} }} }} acc }}; {shown}"
                        ),
                        [flag, k1, k2],
                    )
                } else {
                    st(
                        &format!(
                            "let {acc}: {n} = {{ let (fk1, fk2): ({n}, {n}) = (@, @); let mut acc: {n} = {init}; \
                             for {i} in 0..{s}.len() {{ if {i} == 0 {{ {op1} }} else {{ {op2} }} }} acc }}; {shown}"
                        ),
                        [k1, k2],
                    )
                }
            }
            // Sparse #[repr(u8)] multi-way discriminant switch (E3) + jump-table switch (E2).
            3 | 4 => {
                let idx = self.ex(T::U64, 1);
                let x = self.ex(T::U64, 1);
                let r = self.fresh("sw");
                self.push(&r, V::S(T::U64, true));
                if self.r.chance(50) {
                    st(
                        &format!(
                            "let mut {r}: u64 = {{ let e3 = E3::from_idx(@); let x0: u64 = @; \
                             match e3 {{ \
                             E3::V0 => x0.wrapping_add(1), \
                             E3::V1 => x0.wrapping_mul(3), \
                             E3::V2 => x0 ^ 0x1234, \
                             E3::V3 => x0.rotate_left(5), \
                             E3::V4 => x0.wrapping_sub(77), \
                             E3::V5 => !x0, \
                             E3::V6 => x0.swap_bytes(), \
                             E3::V7 => x0.wrapping_add(x0 >> 3), \
                             }} }};"
                        ),
                        [idx, x],
                    )
                } else {
                    st(
                        &format!(
                            "let mut {r}: u64 = {{ let e2 = E2::from_idx(@, @); \
                             match e2 {{ \
                             E2::V0 => 11, \
                             E2::V1(a) => (a as u64).wrapping_mul(5), \
                             E2::V2(a, b) => a.wrapping_add(b as u64), \
                             E2::V3(a, b) => ((a as u64) << 16) | (b as u64), \
                             E2::V4(a) => (a as u64) ^ 0xdeadbeef, \
                             E2::V5 => 99, \
                             E2::V6(a) => a.rotate_right(9), \
                             }} }};"
                        ),
                        [idx, x],
                    )
                }
            }
            // Inner catch_unwind + live drop guard G + callee-saved live values across unwind.
            _ => {
                let cond = self.ex(T::Bool, 1);
                let (k1, k2) = (self.ex(T::U64, 1), self.ex(T::U64, 1));
                let r = self.fresh("uw");
                self.push(&r, V::S(T::U64, true));
                st(
                    &format!(
                        "let mut {r}: u64 = {{ let ulog = Cell::new(1u64); let (uk1, uk2): (u64, u64) = (@, @); let ucond = @; \
                         let ures = catch_unwind(AssertUnwindSafe(|| {{ \
                             let _g1 = G(&ulog, 13); \
                             let mut acc = uk1; \
                             for j in 0..5u64 {{ \
                                 let _g2 = G(&ulog, 100 + j); \
                                 acc = acc.wrapping_add(uk2 ^ j); \
                                 if ucond && j == 2 {{ panic!(\"uw\"); }} \
                             }} \
                             acc \
                         }})); \
                         ures.unwrap_or(0xface).wrapping_add(ulog.get()) }};"
                    ),
                    [k1, k2, cond],
                )
            }
        })
    }

    /// Exact Escaped-Interval SROA, 17..=32B struct ABI + PartialEq SIMD,
    /// 1-impl/2-impl/4-impl/const/static/supertrait-upcast dyn Trait devirt, and ArgSpec/IPSCCP.
    fn sroa_abi(&mut self) -> Option<Node> {
        let quiet = !self.loops.is_empty();
        let show = |v: &str| if quiet { format!("bb({v});") } else { format!("put(\"{v}\", &{v});") };
        Some(match self.r.below(6) {
            // Exact Escaped-Interval SROA: local S24/S32 + adjacent local + escaping &mut middle field + MemCpy + volatile + sret!
            0 | 1 => {
                let (a, b, c, d) = (
                    self.ex(T::U64, 1),
                    self.ex(T::U64, 1),
                    self.ex(T::U64, 1),
                    self.ex(T::U64, 1),
                );
                let r = self.fresh("sr");
                self.push(&r, V::S(T::U64, true));
                if self.r.chance(50) {
                    st(
                        &format!(
                            "let mut {r}: u64 = {{ let mut adj: u64 = @; \
                             let mut s32 = S32 {{ f0: @, f1: @, f2: @, f3: adj ^ 7 }}; \
                             let old1 = abi_touch_u64(&mut s32.f1, adj); \
                             s32.f0 = s32.f0.wrapping_add(old1); \
                             let snap = s32; \
                             let vol = unsafe {{ std::ptr::read_volatile(&s32.f2) }}; \
                             let rt = abi_roundtrip_s32(snap, &s32, vol); \
                             let eq = (rt == snap) as u64; \
                             adj.wrapping_add(rt.f0 ^ rt.f1 ^ rt.f2 ^ rt.f3 ^ eq) }};"
                        ),
                        [a, b, c, d],
                    )
                } else {
                    st(
                        &format!(
                            "let mut {r}: u64 = {{ let mut s24 = S24 {{ f0: @, f1: @, f2: @ }}; \
                             let s20 = S20 {{ f0: s24.f0, f1: s24.f1, f2: @ as u32 }}; \
                             let prev = abi_touch_u64(&mut s24.f1, s24.f0); \
                             let c24 = s24; \
                             let r24 = abi_roundtrip_s24(c24, &s24, prev); \
                             let r20 = abi_roundtrip_s20(s20, &s20, r24.f2); \
                             let eq = ((r24 == c24) as u64) | (((r20 == s20) as u64) << 1); \
                             r24.f0 ^ r24.f1 ^ r24.f2 ^ r20.f0 ^ r20.f1 ^ (r20.f2 as u64) ^ eq }};"
                        ),
                        [a, b, c, d],
                    )
                }
            }
            // 1-impl & static vtable devirtualization (DevOne).
            2 => {
                let (x, y) = (self.ex(T::U32, 1), self.ex(T::U32, 1));
                let r = self.fresh("d1");
                self.push(&r, V::S(T::U32, true));
                st(
                    &format!(
                        "let mut {r}: u32 = {{ let v0: u32 = @; let v1: u32 = @; \
                         let loc = DOne(v0); \
                         let d_a: &dyn DevOne = &loc; \
                         let d_b: &dyn DevOne = S_DEV_ONE; \
                         let d_c: Box<dyn DevOne> = mk_dev_one(v1); \
                         d_a.go(v1).wrapping_add(d_b.go(v0)).wrapping_add(d_c.go(v0 ^ v1)) }};"
                    ),
                    [x, y],
                )
            }
            // 2-impl exact closed-world guarded polymorphic devirtualization (DevTwo) + const vtable array in loop!
            3 => {
                let (x, y) = (self.ex(T::U32, 1), self.ex(T::U32, 1));
                let r = self.fresh("d2");
                self.push(&r, V::S(T::U32, true));
                let shown = show(&r);
                st(
                    &format!(
                        "let mut {r}: u32 = {{ let v0: u32 = @; let mut acc: u32 = @; \
                         let bx: Box<dyn DevTwo> = mk_dev_two(v0); \
                         for j in 0..6u32 {{ \
                             let d: &dyn DevTwo = if (j & 1) == 0 {{ C_DEV_TWO[(v0.wrapping_add(j) as usize) & 1] }} else {{ &*bx }}; \
                             acc = acc.wrapping_add(d.go(acc ^ j)); \
                         }} acc }}; {shown}"
                    ),
                    [x, y],
                )
            }
            // 4-impl negative control (DevMany) + Supertrait upcasting (&dyn DevSub as &dyn DevBase).
            4 => {
                let (x, y) = (self.ex(T::U32, 1), self.ex(T::U32, 1));
                let r = self.fresh("ds");
                self.push(&r, V::S(T::U32, true));
                st(
                    &format!(
                        "let mut {r}: u32 = {{ let v0: u32 = @; let v1: u32 = @; \
                         let dm: Box<dyn DevMany> = mk_dev_many(v0); \
                         let sub: Box<dyn DevSub> = mk_dev_sub(v1); \
                         let up: &dyn DevBase = &*sub; \
                         dm.go(v1) ^ sub.ext(v0) ^ dev_call_base(up, v0.wrapping_add(v1)) }};"
                    ),
                    [x, y],
                )
            }
            // Constant-arg specialization (ArgSpec) + IPSCCP + read-only <=16B Freeze &S16 arg promotion.
            _ => {
                let (a, b, c) = (self.ex(T::U64, 1), self.ex(T::U32, 1), self.ex(T::U64, 1));
                let r = self.fresh("sp");
                self.push(&r, V::S(T::U64, true));
                st(
                    &format!(
                        "let mut {r}: u64 = {{ let s16 = S16 {{ f0: @, f1: @, f2: 0x1234, f3: 7, f4: 19 }}; \
                         let sx: u64 = @; \
                         h_spec(true, 0, &s16, sx) \
                             .wrapping_add(h_spec(false, 1, &s16, sx ^ 5)) \
                             .wrapping_add(h_spec(true, 2, &s16, sx.rotate_left(3))) }};"
                    ),
                    [a, b, c],
                )
            }
        })
    }

    /// Alien Wave 106-111 torture generators:
    /// I-05b pointer-tagged enums (clean + Box + negative ref-borrow control),
    /// I-07/I-08/I-09 slab alloc + SBO + guarded atomics + cross-thread MT flip,
    /// I-10 IndexVec<u32> indirect gather + I-12b 256B nibble-LUT byte scan,
    /// I-13/I-14 exotic ISA bit-hacks + Rosetta tzcnt/lzcnt zero-input guard,
    /// I-17 Futamura partial eval (const-&str FNV-1a, 2-arg LUT, stride-1 multi-version),
    /// and const_spec fn-ptr callbacks + single-const-return + 4-term short-circuit &&/||.
    fn alien_stress(&mut self) -> Option<Node> {
        let quiet = !self.loops.is_empty();
        let show = |v: &str| if quiet { format!("bb({v});") } else { format!("put(\"{v}\", &{v});") };
        let arms = if std::env::var_os("OPTFUZZ_SKIP_CLORI").is_some() { 7 } else { 8 };
        Some(match self.r.below(arms) {
            // I-05b: Pointer-tagged enums (clean &T/&U + Option<PtrTagClean> + Box Drop + negative ref-borrow control).
            0 => {
                let (a, b, k) = (self.ex(T::U64, 1), self.ex(T::U32, 1), self.ex(T::U64, 1));
                let r = self.fresh("pt");
                self.push(&r, V::S(T::U64, true));
                st(
                    &format!(
                        "let mut {r}: u64 = {{ let pa: u64 = @; let pb: u32 = @; let pk: u64 = @; \
                         let opt_clean: Option<PtrTagClean<'_>> = match pk & 3 {{ \
                             0 => Some(PtrTagClean::A(&pa)), \
                             1 => Some(PtrTagClean::B(&pb)), \
                             2 => Some(PtrTagClean::Empty), \
                             _ => None, \
                         }}; \
                         let v1 = match opt_clean {{ \
                             Some(PtrTagClean::A(p)) => (*p).wrapping_add(1), \
                             Some(PtrTagClean::B(p)) => (*p as u64).wrapping_mul(3), \
                             Some(PtrTagClean::Empty) => 17, \
                             None => 31, \
                         }}; \
                         let pbox = match (pk >> 2) % 3 {{ \
                             0 => PtrTagBox::L(Box::new(pa ^ 0xaa)), \
                             1 => PtrTagBox::R(Box::new((pa, pb as u64))), \
                             _ => PtrTagBox::Z, \
                         }}; \
                         let v2 = match pbox {{ \
                             PtrTagBox::L(bx) => *bx, \
                             PtrTagBox::R(bx) => bx.0.wrapping_add(bx.1), \
                             PtrTagBox::Z => 55, \
                         }}; \
                         let pbrw = if (pk & 8) == 0 {{ PtrTagBorrowed::A(&pa) }} else {{ PtrTagBorrowed::B(&pb) }}; \
                         let v3 = match pbrw {{ \
                             PtrTagBorrowed::A(ref p) => (**p).wrapping_add((bb(p as *const &u64) as usize & 0) as u64), \
                             PtrTagBorrowed::B(ref p) => (**p as u64).wrapping_add((bb(p as *const &u32) as usize & 0) as u64), \
                         }}; \
                         let s16_p = S16 {{ f0: pa, f1: pb, f2: 7, f3: 3, f4: 1 }}; \
                         let s24_p = S24 {{ f0: pa ^ 5, f1: pk, f2: pb as u64 }}; \
                         let nr4: Option<NodeRef4<'_>> = match (pk >> 4) % 5 {{ \
                             0 => Some(NodeRef4::Leaf(&pa)), \
                             1 => Some(NodeRef4::Branch(&s16_p)), \
                             2 => Some(NodeRef4::Meta(&s24_p)), \
                             3 => Some(NodeRef4::Empty), \
                             _ => None, \
                         }}; \
                         let v4 = match nr4 {{ \
                             Some(NodeRef4::Leaf(p)) => *p, \
                             Some(NodeRef4::Branch(s)) => s.f0.wrapping_add(s.f1 as u64), \
                             Some(NodeRef4::Meta(s)) => s.f0 ^ s.f2, \
                             Some(NodeRef4::Empty) => 71, \
                             None => 83, \
                         }}; \
                         let v5 = catch_unwind(AssertUnwindSafe(|| {{ \
                             let nb4 = match (pk >> 7) & 3 {{ \
                                 0 => NodeBox4::L(Box::new(pa ^ 0x55)), \
                                 1 => NodeBox4::B(Box::new(s16_p)), \
                                 2 => NodeBox4::M(Box::new(s24_p)), \
                                 _ => NodeBox4::E, \
                             }}; \
                             if (pk & 16) != 0 {{ panic!(\"pt4\"); }} \
                             match nb4 {{ NodeBox4::L(b) => *b, NodeBox4::B(b) => b.f0, NodeBox4::M(b) => b.f1, NodeBox4::E => 97 }} \
                         }})).unwrap_or(0x777); \
                         v1 ^ v2 ^ v3 ^ v4 ^ v5 }};"
                    ),
                    [a, b, k],
                )
            }
            // I-07 / I-08 / I-09: Slab alloc (16..2048B) + zeroed + SBO Box/Vec + optional MT thread::scope atomic/slab test.
            1 => {
                let (a, b) = (self.ex(T::U64, 1), self.ex(T::U64, 1));
                let r = self.fresh("al");
                self.push(&r, V::S(T::U64, true));
                if self.loops.is_empty() && self.r.chance(35) {
                    // Deterministic multi-thread atomic + std::thread::spawn + cross-thread Box alloc/free + unwind
                    // (tests MT: 0 -> 1 guard, guarded atomics CAS/RMW, slab spinlock, and unwind drops!).
                    st(
                        &format!(
                            "let mut {r}: u64 = {{ let v0: u64 = @; let v1: u64 = @; \
                             let cnt = std::sync::Arc::new(AtomicU64::new(v0)); \
                             cnt.fetch_add(1, AcqRel); \
                             let b_send = Box::new(v1 ^ 0x1234); \
                             let c1 = std::sync::Arc::clone(&cnt); \
                             let th = std::thread::spawn(move || {{ \
                                 let mut s = *b_send; \
                                 for j in 0..8u64 {{ \
                                     c1.fetch_add(1, AcqRel); \
                                     let _ = c1.compare_exchange(0, 0, SeqCst, Acquire); \
                                     std::sync::atomic::fence(SeqCst); \
                                     let t = Box::new([s, j, s ^ j, s.wrapping_add(j)]); \
                                     s = s.wrapping_add(t[0] ^ t[3]); \
                                 }} \
                                 let _ = catch_unwind(AssertUnwindSafe(|| {{ \
                                     let _live_b = Box::new([s; 8]); \
                                     let _live_v = vec![s; 24]; \
                                     if (s & 1) == 0 {{ panic!(\"mt_uw\"); }} \
                                 }})); \
                                 Box::new(s) \
                             }}); \
                             let got2 = std::thread::scope(|sc| {{ \
                                 let (tx, rx) = std::sync::mpsc::channel(); \
                                 let h_prod = sc.spawn(move || {{ \
                                     let mut acc = 0u64; \
                                     for j in 0..16u64 {{ \
                                         let b16 = Box::new([v0 ^ j, v1.wrapping_add(j)]); \
                                         let b64 = Box::new([v1 ^ j; 8]); \
                                         let b256 = Box::new([v0.wrapping_add(j); 32]); \
                                         acc = acc.wrapping_add(b16[0] ^ b64[7] ^ b256[31]); \
                                         tx.send((b16, b64, b256)).unwrap(); \
                                     }} \
                                     acc \
                                 }}); \
                                 let h_cons = sc.spawn(move || {{ \
                                     let mut s = 0u64; \
                                     for (b16, b64, b256) in rx {{ \
                                         s = s.wrapping_add(b16[1] ^ b64[0] ^ b256[15]); \
                                         drop(b16); drop(b64); drop(b256); \
                                     }} \
                                     s \
                                 }}); \
                                 let h2 = sc.spawn(|| {{ \
                                     for _ in 0..8u64 {{ cnt.fetch_add(2, AcqRel); }} \
                                     let mut v = Vec::with_capacity(2); \
                                     for j in 0..540u64 {{ v.push(v0.wrapping_add(j.wrapping_mul(v1 | 1))); }} \
                                     v[0].wrapping_add(v[539]) \
                                 }}); \
                                 h_prod.join().unwrap().wrapping_add(h_cons.join().unwrap()).wrapping_add(h2.join().unwrap()) \
                             }}); \
                             let got1 = *th.join().unwrap(); \
                             let mut reuse = 0u64; \
                             for j in 0..8u64 {{ let rb = Box::new([got1 ^ j; 8]); reuse = reuse.wrapping_add(rb[3]); }} \
                             cnt.load(Acquire).wrapping_add(got1).wrapping_add(got2).wrapping_add(reuse) }};"
                        ),
                        [a, b],
                    )
                } else {
                    // Single-threaded I-07/I-08: hot direct-class Box alloc/free (16..256B), alloc_zeroed,
                    // NO_CAPTURE callee, aligned 32B/64B, 16..4096B slab classes, and unwind drops.
                    st(
                        &format!(
                            "let mut {r}: u64 = {{ let v0: u64 = @; let v1: u64 = @; \
                             let bx = Box::new((v0, v1)); \
                             let b32 = Box::new(Align32(v0, v1)); \
                             let b64 = Box::new(Align64(v0 ^ 3, v1 ^ 5)); \
                             assert_eq!(((&*b32 as *const Align32 as usize) & 31), 0); \
                             assert_eq!(((&*b64 as *const Align64 as usize) & 63), 0); \
                             let mut zv = vec![0u64; 8]; \
                             zv[0] = bx.0 ^ b32.0; zv[7] = bx.1 ^ b64.1; \
                             let nc = nocap_sum(&zv); \
                             let mut hot = 0u64; \
                             for j in 0..16u64 {{ \
                                 let h16 = Box::new([v0 ^ j, v1.wrapping_add(j)]); \
                                 let h24 = Box::new([v0 ^ j, v1 ^ j, j]); \
                                 let h48 = Box::new([j; 6]); \
                                 let h64 = Box::new([j; 8]); \
                                 let h96 = Box::new([v0.wrapping_add(j); 12]); \
                                 let h192 = Box::new([v1.wrapping_add(j); 24]); \
                                 let h256 = Box::new([v1 ^ j; 32]); \
                                 let opt_b: Option<Box<[u64; 4]>> = if ((v0 ^ j) & 1) == 0 {{ Some(Box::new([j, v0, v1, j ^ 7])) }} else {{ None }}; \
                                 let dyn_n = 1usize + (((v0.wrapping_add(j) as usize) * 13) & 31); \
                                 let mut dv = Vec::with_capacity(dyn_n); dv.resize(dyn_n, v1 ^ j); \
                                 let ov = opt_b.as_ref().map(|b| b[3]).unwrap_or_default(); \
                                 hot = hot.wrapping_add(h16[0] ^ h24[2] ^ h48[5] ^ h64[7] ^ h96[11] ^ h192[23] ^ h256[31] ^ ov ^ dv[dyn_n - 1]); \
                             }} \
                             let bd1 = Box::new([v0 ^ 1; 8]); let bd2 = Box::new([v1 ^ 2; 8]); let bd3 = Box::new([v0 ^ v1; 8]); \
                             let bd_sum = bd1[0] ^ bd2[3] ^ bd3[7]; \
                             drop(bd1); drop(bd2); drop(bd3); \
                             let bd_re = Box::new([bd_sum; 8]); \
                             let mut rv = [v0, v1, v0 ^ v1].to_vec(); \
                             rv.reserve_exact(5); rv.push(bd_re[4]); rv.reserve_exact(16); rv.push(v0.wrapping_add(9)); rv.shrink_to_fit(); \
                             let mut st_s = String::from(\"concorde_slab\"); st_s.push_str(\"_w123\"); \
                             hot = hot.wrapping_add(bd_sum ^ bd_re[7] ^ rv[rv.len() - 1] ^ (st_s.len() as u64)); \
                             let mut fl = [0u8; 40]; fl.fill((v0 as u8) ^ 0x5a); \
                             let z24 = vec![0u8; 24]; let z48 = vec![0u8; 48]; let z128 = vec![0u8; 128]; \
                             let z8k = vec![0u8; 8192]; let z16k = vec![0u8; 16384]; \
                             assert_eq!(z24[23] | z48[47] | z128[127] | z8k[8191] | z16k[16383], 0); \
                             assert_eq!(fl[0] ^ fl[39], 0); \
                             for &zsz in &[1usize, 3, 5, 7, 9, 15, 16, 17, 23, 31, 47, 63, 64, 95, 127, 128, 129] {{ \
                                 let mut dirty = Vec::with_capacity(zsz); dirty.resize(zsz, 0xAAu8); bb(&dirty); drop(dirty); \
                                 let fresh = vec![0u8; zsz]; \
                                 assert!(fresh.iter().all(|&b| b == 0)); \
                             }} \
                             let uw_al = catch_unwind(AssertUnwindSafe(|| {{ \
                                 let _b = Box::new([v0; 16]); \
                                 let _z = vec![0u8; 64]; \
                                 if (v0 & 3) == 1 {{ panic!(\"al_uw\"); }} \
                                 v1 \
                             }})).unwrap_or(0x444); \
                             let mut gv = Vec::with_capacity(4); \
                             for j in 0..1100u64 {{ gv.push(v0.wrapping_add(j.wrapping_mul(v1 | 1))); }} \
                             gv.extend_from_slice(&[v0, v1, v0 ^ v1, v0.wrapping_add(v1)]); \
                             let mut cp = [0u64; 4]; cp.copy_from_slice(&gv[gv.len() - 4..]); \
                             gv.truncate(64); \
                             let mut acc = zv[0] ^ zv[3] ^ zv[7] ^ nc ^ hot ^ uw_al ^ cp[0] ^ cp[3]; \
                             for x in &gv {{ acc = acc.wrapping_add(*x); }} \
                             gv.clear(); assert!(gv.is_empty()); \
                             acc }};"
                        ),
                        [a, b],
                    )
                }
            }
            // I-17: Futamura partial eval (const-&str FNV-1a, 2-arg LUT, static rodata RegLutPlan/VecTbl/Pow2Shift,
            // str_eq/starts_with/ends_with/memchr/is_ascii, stride-1 multi-version, and multi-arg constant-pair const_spec).
            2 => {
                let (a, b, c) = (self.ex(T::U8, 1), self.ex(T::Bool, 1), self.ex(T::U64, 1));
                let r = self.fresh("pe");
                self.push(&r, V::S(T::U64, true));
                st(
                    &format!(
                        "let mut {r}: u64 = {{ let pa: u8 = @; let pb: bool = @; let pc: u64 = @; \
                         let h_str = pe_fnv1a(\"concorde_alien\") ^ pe_fnv1a(\"rustc_hot\"); \
                         let lut = pe_lut2(pa & 15, pb) as u64; \
                         let rl = pe_static_luts(pa) as u64; \
                         let seq = pe_str_eq_probe(pa, pb); \
                         let pfx = pe_prefix_memchr_probe(pa, pb); \
                         let kw30 = pe_kw30_probe(pa); \
                         let mp = pe_pair_spec(1, 0, pc) ^ pe_pair_spec(2, 1, pc) ^ pe_pair_spec(3, 0, pc ^ 5); \
                         let data = [pc, pc ^ 1, pc.wrapping_add(3), pc.wrapping_mul(5), pc ^ 9, pc.wrapping_add(11), pc.rotate_left(4), !pc]; \
                         let s1 = pe_strided(&data, 1); \
                         let s2 = pe_strided(&data, if pb {{ 1 }} else {{ 2 }}); \
                         h_str ^ lut ^ rl ^ seq ^ pfx ^ kw30 ^ mp ^ s1 ^ s2 }};"
                    ),
                    [a, b, c],
                )
            }
            // I-10 IndexVec<u32> indirect gather + I-12b 256B nibble-LUT byte scan + Wave 110-111 SIMD
            // (stride-2 AoS Complex<f32> ZipLo/ZipHi, indexed 4-lane vec4_slp FltBinMem, i32/u32 clamp + min/max reductions).
            3 => {
                let seed = self.ex(T::U64, 1);
                let r = self.fresh("ml");
                self.push(&r, V::S(T::U64, true));
                let shown = show(&r);
                st(
                    &format!(
                        "let mut {r}: u64 = {{ let sd: u64 = @; \
                         let mut vals = [0u64; 32]; let mut idx = [0u32; 40]; \
                         for j in 0..32usize {{ vals[j] = sd.wrapping_mul((j as u64) + 1) ^ ((j as u64) << 7); }} \
                         for j in 0..40usize {{ idx[j] = (((j as u64).wrapping_mul(7).wrapping_add(sd)) & 31) as u32; }} \
                         let mut gacc = 0u64; \
                         for j in 0..idx.len() {{ gacc = gacc.wrapping_add(vals[idx[j] as usize]); }} \
                         let mut buf = [0u8; 67]; \
                         for j in 0..67usize {{ buf[j] = (sd.wrapping_add((j as u64).wrapping_mul(13))) as u8; }} \
                         let mut cls = 0u64; \
                         for &ch in &buf {{ \
                             let ws = matches!(ch, b' ' | b'\\t' | b'\\n' | b'\\r'); \
                             let st_ = matches!(ch, b'{{' | b'}}' | b'[' | b']' | b':' | b','); \
                             if ws {{ cls = cls.wrapping_add(1); }} else if st_ {{ cls = cls.wrapping_add(3); }} \
                         }} \
                         let mut aos_a = [(0.0f32, 0.0f32); 32]; \
                         let mut aos_b = [(0.0f32, 0.0f32); 32]; \
                         let mut aos_out = [(0.0f32, 0.0f32); 32]; \
                         for j in 0..32usize {{ \
                             let t = ((sd.wrapping_add(j as u64) & 15) as i32 - 8) as f32; \
                             let u = ((sd.wrapping_mul(3).wrapping_add(j as u64) & 15) as i32 - 8) as f32; \
                             aos_a[j] = (t, u); aos_b[j] = (u, -t); \
                         }} \
                         for j in 0..32usize {{ \
                             let (ar, ai) = aos_a[j]; let (br, bi) = aos_b[j]; \
                             aos_out[j] = (ar * br - ai * bi, ar * bi + ai * br); \
                         }} \
                         let mut v4 = [[0.0f32; 4]; 32]; \
                         for j in 0..32usize {{ \
                             let k = ((sd.wrapping_add(j as u64) & 7) as i32 - 4) as f32; \
                             v4[j] = [k, k + 1.0, k - 2.0, k + 3.0]; \
                         }} \
                         let mut v4_out = [[0.0f32; 4]; 32]; \
                         for j in 0..32usize {{ \
                             let a4 = v4[j]; let b4 = v4[31 - j]; \
                             v4_out[j] = [a4[0] + b4[0] * 2.0, a4[1] - b4[1], a4[2] * b4[2], a4[3] + b4[3] * 3.0]; \
                         }} \
                         let pick = ((sd as usize) & 31) | 16; \
                         let fsum = (aos_out[pick].0 + aos_out[pick].1 + v4_out[pick][3] * 4.0) as i64 as u64; \
                         let mut iv = [0i32; 35]; \
                         for j in 0..35usize {{ iv[j] = ((sd.wrapping_mul((j as u64) + 3) ^ (j as u64 * 17)) as i32) >> 20; }} \
                         let sub_len = 16 + ((sd as usize) % 20); \
                         let (mut imn, mut imx, mut csum) = (i32::MAX, i32::MIN, 0i64); \
                         for j in 0..sub_len {{ \
                             let c = iv[j].clamp(-120, 140); \
                             iv[j] = c; \
                             imn = imn.min(c); imx = imx.max(c); csum = csum.wrapping_add(c as i64); \
                         }} \
                         let mut c4: [u32; 4] = [sd as u32, (sd >> 32) as u32, (sd as u32) ^ 0x9e37, !((sd >> 16) as u32)]; \
                         c4[0] = c4[0].wrapping_add(c4[1]); c4[3] = (c4[3] ^ c4[0]).rotate_left(16); \
                         c4[2] = c4[2].wrapping_add(c4[3]); c4[1] = (c4[1] ^ c4[2]).rotate_left(12); \
                         let chacha = (c4[0] as u64) ^ ((c4[1] as u64) << 16) ^ ((c4[2] as u64) << 32) ^ (c4[3] as u64); \
                         let mut ptrs: [*const u64; 32] = [std::ptr::null(); 32]; \
                         for j in 0..32usize {{ ptrs[j] = &vals[(j * 7 + 3) & 31] as *const u64; }} \
                         let mut p2hop = 0u64; \
                         let mut rfo_cnt = [0u64; 32]; \
                         for j in 0..idx.len() {{ \
                             let slot = (idx[j] as usize) & 31; \
                             p2hop = p2hop.wrapping_add(unsafe {{ *ptrs[slot] }}); \
                             rfo_cnt[slot] = rfo_cnt[slot].wrapping_add(1); \
                         }} \
                         let mut s24_tbl = [S24 {{ f0: 0, f1: 0, f2: 0 }}; 32]; \
                         for j in 0..32usize {{ s24_tbl[j] = S24 {{ f0: vals[j], f1: vals[j] ^ 3, f2: j as u64 }}; }} \
                         let mut ref_vec: Vec<&u64> = Vec::with_capacity(32); \
                         for j in 0..32usize {{ ref_vec.push(&vals[(j * 5 + 1) & 31]); }} \
                         let mut iter2p = 0u64; \
                         for &len_edge in &[0usize, 1, 2, 7, 15, 16, 17, 32] {{ \
                             for &ix in &idx[..len_edge] {{ iter2p = iter2p.wrapping_add(s24_tbl[ix as usize].f0 ^ s24_tbl[ix as usize].f2); }} \
                             for &rp in &ref_vec[..len_edge] {{ iter2p = iter2p.wrapping_add(*rp); }} \
                         }} \
                         let rfo_sum = rfo_cnt[0].wrapping_add(rfo_cnt[15]).wrapping_add(rfo_cnt[31]); \
                         gacc ^ cls ^ fsum ^ chacha ^ p2hop ^ iter2p ^ rfo_sum ^ (imn as u64) ^ ((imx as u64) << 16) ^ (csum as u64) }}; {shown}"
                    ),
                    [seed],
                )
            }
            // I-13 / I-14: Exotic ISA bit-hacks (prefix-XOR pmull, eor3, bcax, 16B LUT, funnel shift,
            // Lemire exact divisibility, Granlund-Montgomery div/rem 10 & 7, SWAR zero-byte, 4-elem sortnet, Rosetta tzcnt/lzcnt(0)).
            4 => {
                let (a, b, c) = (self.ex(T::U64, 1), self.ex(T::U64, 1), self.ex(T::U64, 1));
                let r = self.fresh("ex");
                self.push(&r, V::S(T::U64, true));
                st(
                    &format!(
                        "let mut {r}: u64 = {{ let mut px: u64 = @; let eb: u64 = @; let ec: u64 = @; \
                         px ^= px << 1; px ^= px << 2; px ^= px << 4; px ^= px << 8; px ^= px << 16; px ^= px << 32; \
                         let e3 = px ^ eb ^ ec; \
                         let bc = px ^ (eb & !ec); \
                         const LUT16: [u8; 16] = [0x0, 0x8, 0x4, 0xc, 0x2, 0xa, 0x6, 0xe, 0x1, 0x9, 0x5, 0xd, 0x3, 0xb, 0x7, 0xf]; \
                         let lu = LUT16[(e3 & 15) as usize] as u64; \
                         let funnel = (eb << 51) | (ec >> 13); \
                         let lem = ((eb % 3 == 0) as u64) | (((eb % 10 == 0) as u64) << 1) | (((ec % 12 == 0) as u64) << 2); \
                         let gm = (eb / 10).wrapping_add(eb % 10).wrapping_add(ec / 7).wrapping_add(ec % 7); \
                         let swar = ((eb.wrapping_sub(0x0101_0101_0101_0101u64)) & !eb) & 0x8080_8080_8080_8080u64; \
                         let (mut s0, mut s1, mut s2, mut s3) = (px as i32, eb as i32, ec as i32, (e3 >> 32) as i32); \
                         let (t0, t1) = (s0.min(s1), s0.max(s1)); s0 = t0; s1 = t1; \
                         let (t2, t3) = (s2.min(s3), s2.max(s3)); s2 = t2; s3 = t3; \
                         let (t0, t2) = (s0.min(s2), s0.max(s2)); s0 = t0; s2 = t2; \
                         let (t1, t3) = (s1.min(s3), s1.max(s3)); s1 = t1; s3 = t3; \
                         let (t1, t2) = (s1.min(s2), s1.max(s2)); s1 = t1; s2 = t2; \
                         let sn = ((s0 as u64) << 1) ^ ((s1 as u64) << 2) ^ ((s2 as u64) << 3) ^ (s3 as u64); \
                         let z0 = bb(0u64).trailing_zeros() as u64; \
                         let z1 = bb(0u32).leading_zeros() as u64; \
                         let z2 = (px & 0xff).trailing_zeros() as u64; \
                         let z3 = (eb as u32).leading_zeros() as u64; \
                         let (c_sum, c_ovf) = px.overflowing_add(eb); \
                         let c_hi = ec.wrapping_add(c_ovf as u64).wrapping_sub((px < eb) as u64); \
                         let w128 = ((px as u128) | ((eb as u128) << 64)).wrapping_add((ec as u128) | ((e3 as u128) << 64)); \
                         let msmall = px.wrapping_mul(3) ^ eb.wrapping_mul(5) ^ ec.wrapping_mul(7) ^ px.wrapping_mul(9) ^ eb.wrapping_mul(15) ^ ec.wrapping_mul(17) ^ e3.wrapping_mul(31); \
                         let mut gray = eb; gray ^= gray >> 1; gray ^= gray >> 2; gray ^= gray >> 4; gray ^= gray >> 8; gray ^= gray >> 16; gray ^= gray >> 32; \
                         let spread = |mut v: u64| -> u64 {{ v &= 0xffff_ffff; v = (v | (v << 16)) & 0x0000_ffff_0000_ffff; v = (v | (v << 8)) & 0x00ff_00ff_00ff_00ff; v = (v | (v << 4)) & 0x0f0f_0f0f_0f0f_0f0f; v = (v | (v << 2)) & 0x3333_3333_3333_3333; (v | (v << 1)) & 0x5555_5555_5555_5555 }}; \
                         let morton = spread(px) | (spread(eb) << 1); \
                         let mid = (px & eb).wrapping_add((px ^ eb) >> 1); \
                         let sat = (px.saturating_add(eb) ^ px.saturating_sub(ec)) ^ (((px as i32).saturating_add(eb as i32)) as u64) ^ (((px as u8).saturating_sub(eb as u8)) as u64); \
                         let zz_in = px as i64; \
                         let zz_enc = ((zz_in << 1) ^ (zz_in >> 63)) as u64; \
                         let zz_dec = ((zz_enc >> 1) ^ (-((zz_enc & 1) as i64) as u64)) as i64; \
                         let sgn = zz_in.signum() as u64 ^ zz_in.abs_diff(eb as i64) ^ px.abs_diff(ec); \
                         let bf = (px & !(0xfffu64 << 8)) | ((eb & 0xfff) << 8); \
                         let hx = ((px as u8).is_ascii_hexdigit() as u64) | (((eb as u8).is_ascii_alphabetic() as u64) << 1); \
                         let il2 = ((px | 1).ilog2() as u64) ^ ((((eb as u32) | 1).ilog2() as u64) << 8) ^ (1u64.ilog2() as u64) ^ (u64::MAX.ilog2() as u64); \
                         let rbits = px.reverse_bits() ^ ((eb as u32).reverse_bits() as u64) ^ ec.swap_bytes(); \
                         let compact = |mut v: u64| -> u64 {{ v &= 0x5555_5555_5555_5555; v = (v | (v >> 1)) & 0x3333_3333_3333_3333; v = (v | (v >> 2)) & 0x0f0f_0f0f_0f0f_0f0f; v = (v | (v >> 4)) & 0x00ff_00ff_00ff_00ff; v = (v | (v >> 8)) & 0x0000_ffff_0000_ffff; (v | (v >> 16)) & 0xffff_ffff }}; \
                         assert_eq!(compact(morton), px & 0xffff_ffff); assert_eq!(compact(morton >> 1), eb & 0xffff_ffff); \
                         let nib = (px & 15) as u8; let hex_c = if nib < 10 {{ b'0' + nib }} else {{ b'a' + (nib - 10) }}; \
                         let asc_c = ((px as u8).to_ascii_lowercase() as u64) ^ (((eb as u8).to_ascii_uppercase() as u64) << 8) ^ (((ec as u8).is_ascii_alphanumeric() as u64) << 16) ^ (((px as u8).is_ascii_whitespace() as u64) << 17); \
                         let ones = (px.leading_ones() as u64) ^ ((eb.trailing_ones() as u64) << 8); \
                         let rk = (ec & 63) as u32; let mrot = (px << rk) | (px >> (rk.wrapping_neg() & 63)); \
                         let sgn_t = (((px as i64) < 0) as u64) ^ (if (eb as i64) < 0 {{ !ec }} else {{ ec }}); \
                         let utf_b = (((px as u8) as i8 >= -64) as u64) | ((px.is_power_of_two() as u64) << 1) | (((eb as u32).is_power_of_two() as u64) << 2); \
                         let gm2 = (px / 3).wrapping_add(px % 3).wrapping_add(eb / 12).wrapping_add(eb % 12).wrapping_add(ec / 100).wrapping_add(ec % 100); \
                         let csm = (if (px & 1) == 0 {{ !0u64 }} else {{ 0u64 }}) ^ (if (eb & 2) != 0 {{ px }} else {{ ec.wrapping_neg() }}); \
                         let p16 = (bb(px) as i16) | 148; \
                         let nsh = ((p16.rotate_left(p16 as u32) / -215) as u64) ^ ((p16.rotate_right(eb as u32)) as u64) ^ (((px as u8).rotate_left(eb as u32)) as u64) ^ (((px as i8).wrapping_shl(ec as u32)) as u64); \
                         let (mut sv0, mut sv1, mut sv2, mut sv3) = (px ^ 0x736f6d6570736575, eb ^ 0x646f72616e646f6d, ec ^ 0x6c7967656e657261, e3 ^ 0x7465646279746573); \
                         sv0 = sv0.wrapping_add(sv1); sv1 = sv1.rotate_left(13) ^ sv0; sv0 = sv0.rotate_left(32); \
                         sv2 = sv2.wrapping_add(sv3); sv3 = sv3.rotate_left(16) ^ sv2; \
                         sv0 = sv0.wrapping_add(sv3); sv3 = sv3.rotate_left(21) ^ sv0; \
                         sv2 = sv2.wrapping_add(sv1); sv1 = sv1.rotate_left(17) ^ sv2; sv2 = sv2.rotate_left(32); \
                         let sip = sv0 ^ sv1 ^ sv2 ^ sv3; \
                         e3 ^ bc ^ lu ^ funnel ^ lem ^ gm ^ gm2 ^ swar ^ sn ^ c_sum ^ c_hi ^ (w128 as u64) ^ ((w128 >> 64) as u64) ^ msmall ^ gray ^ morton ^ mid ^ sat ^ (zz_dec as u64) ^ sgn ^ bf ^ hx ^ il2 ^ rbits ^ (hex_c as u64) ^ asc_c ^ ones ^ mrot ^ sgn_t ^ utf_b ^ csm ^ nsh ^ sip ^ (z0 << 16) ^ (z1 << 8) ^ z2 ^ z3 }};"
                    ),
                    [a, b, c],
                )
            }
            // const_spec fn-ptr callback + LPAD_CATCH + single-const-return + 4-term short-circuit &&/|| with guards.
            5 => {
                let (a, b, flag) = (self.ex(T::U64, 1), self.ex(T::U64, 1), self.ex(T::Bool, 1));
                let r = self.fresh("cs");
                self.push(&r, V::S(T::U64, true));
                st(
                    &format!(
                        "let mut {r}: u64 = {{ let ca: u64 = @; let cb: u64 = @; let flg: bool = @; \
                         let r1 = catch_unwind(AssertUnwindSafe(|| cb_apply(cb_mix1, ca, flg))).unwrap_or(0x1111); \
                         let r2 = cb_apply(cb_mix2, cb, false); \
                         let cr = const_ret_probe(ca ^ cb); \
                         let dirty_b: u8 = (((ca as u32) << 8) | ((cb & 1) as u32)) as u8; \
                         let ip_b = ip_bool_param(dirty_b, ca); \
                         let sc = (ca != 0) && (cb != 0) && ((ca & 7) < 6) && (ca.wrapping_add(cb) != 0); \
                         let sc2 = (ca == 0) || (cb == 0) || ((cb & 3) == 1) || flg; \
                         let mut lacc = ca; \
                         let mut lbuf = [ca, cb, ca ^ cb, ca.wrapping_add(cb), 7, 13, 29, 41]; \
                         promo_accum(&lbuf, &mut lacc); \
                         let mut sp_s32 = S32 {{ f0: ca, f1: cb, f2: ca ^ 7, f3: cb.wrapping_add(11) }}; \
                         let sp_r = sparse_s32_read(&sp_s32, ca); \
                         let n64 = Nested64 {{ pad0: ca ^ 0x11, sub: sp_s32, tail: cb ^ 0x22, flag: (ca as u32) ^ 5, extra: cb as u32 }}; \
                         let raw_dec = [ca as u8, (ca >> 8) as u8, cb as u8, (cb >> 8) as u8, 17, 31, 63, 127]; \
                         let mut dec_acc = 0u64; \
                         for (idx_d, item_d) in (MiniDecodeIter {{ data: &raw_dec, pos: 0, end: raw_dec.len(), ctx: &n64 }}).enumerate() {{ \
                             dec_acc = dec_acc.wrapping_add(item_d ^ (idx_d as u64)); \
                         }} \
                         let cw = CellWrap {{ c: Cell::new(ca), k: cb }}; \
                         let cw_r = cell_wrap_touch(&cw, ca ^ 7).wrapping_add(cw.c.get()); \
                         let ap_r = sparse_ro3(&n64, ca, cb, ca ^ cb, ca.wrapping_add(1)) \
                             ^ sparse_ro2_with_frame(&n64, cb).f1 \
                             ^ sparse_cond_ro2(&n64, flg, ca) \
                             ^ sparse_dead_and_ro(ca ^ 99, &n64, cb) \
                             ^ dec_acc ^ cw_r; \
                         let cp_s24 = S24 {{ f0: ca ^ 3, f1: cb ^ 9, f2: ca.wrapping_add(cb) }}; \
                         let cp_s16 = S16 {{ f0: cb, f1: ca as u32, f2: 19, f3: 5, f4: 2 }}; \
                         let cp_r = ctx_pin_tiny(&sp_s32, ca ^ cb) \
                             ^ ctx_stack_arg(ca, cb, ca ^ 1, cb ^ 2, ca ^ 3, cb ^ 4, ca ^ 5, cb ^ 6, ca ^ cb, &sp_s32) \
                             ^ large_niche_probe(ca, cb, flg) \
                             ^ catch_unwind(AssertUnwindSafe(|| ctx3_root(&sp_s32, &cp_s24, &cp_s16, ca, flg))).unwrap_or(0x3333); \
                         let sw_bm = match (ca as u8) & 63 {{ 1 | 4 | 9 | 16 | 25 | 36 | 49 | 60 => ca ^ 0x33, _ => cb.wrapping_add(9) }}; \
                         let jt16 = match (cb as u8) & 15 {{ \
                             0 => ca ^ 1, 1 => ca.wrapping_add(3), 2 => ca.wrapping_sub(5), 3 => ca.wrapping_mul(7), \
                             4 => ca.rotate_left(4), 5 => !ca, 6 => ca ^ cb, 7 => cb.wrapping_add(11), \
                             8 => ca >> 3, 9 => cb << 2, 10 => ca.wrapping_add(cb), 11 => ca.wrapping_sub(cb), \
                             12 => (ca ^ 0xaa).wrapping_mul(3), 13 => cb.rotate_right(5), 14 => (ca | 1) ^ cb, _ => ca.wrapping_add(99) }}; \
                         let mut rng_acc = 0u64; \
                         for &u in &[ca & 255, 0, 9, 10, 200, 201, u64::MAX] {{ \
                             let in_u = if u >= 10 && u <= 200 {{ 1u64 }} else {{ 0u64 }}; \
                             let out_u = if u < 10 || u > 200 {{ 2u64 }} else {{ 0u64 }}; \
                             rng_acc = rng_acc.wrapping_mul(31).wrapping_add(in_u | out_u); \
                         }} \
                         for &si in &[(ca as i32) >> 24, i32::MIN, -11, -10, 0, 10, 11, i32::MAX] {{ \
                             let in_s = if si >= -10 && si <= 10 {{ 4u64 }} else {{ 0u64 }}; \
                             let out_s = if si < -10 || si > 10 {{ 8u64 }} else {{ 0u64 }}; \
                             rng_acc = rng_acc.wrapping_mul(31).wrapping_add(in_s | out_s); \
                         }} \
                         let mut mf = 0u64; \
                         for j in 0..8u64 {{ \
                             let v = ca.wrapping_add(j.wrapping_mul(19)); \
                             if v != 0 && (v & 15) != 7 && (v & 31) <= 24 && (v ^ cb) != 0 && ((v >> 2) & 7) != 3 && (v & 63) >= 2 {{ \
                                 mf = mf.wrapping_add(v ^ j); \
                             }} \
                         }} \
                         let nsel = if (ca & 1) != 0 {{ if (cb & 2) != 0 {{ ca ^ 0x77 }} else {{ cb }} }} else {{ cb }}; \
                         let arr32 = [sp_s32, S32 {{ f0: ca ^ 1, f1: cb, f2: ca ^ 7, f3: cb.wrapping_add(11) }}, sp_s32, S32 {{ f0: ca, f1: cb ^ 2, f2: ca ^ 7, f3: cb.wrapping_add(11) }}]; \
                         let mut eq32 = 0u64; \
                         for it in &arr32 {{ if *it == sp_s32 {{ eq32 += 1; }} }} \
                         let mut rev_a = [0u64; 16]; \
                         for j in (0..16usize).rev() {{ rev_a[j] = ca.wrapping_add((j as u64).wrapping_mul(cb | 1)); }} \
                         let rev_res = rev_a[0] ^ rev_a[15]; \
                         let coro_r = coro_poll_probe(ca, cb, flg) ^ coro_poll_probe(cb, ca, !flg); \
                         let lnp = lower_niche_probe(&lbuf, ca ^ cb).unwrap_or(0x999); \
                         r1 ^ r2 ^ cr ^ ip_b ^ lacc ^ sp_r ^ ap_r ^ cp_r ^ sw_bm ^ jt16 ^ rng_acc ^ mf ^ nsel ^ eq32 ^ rev_res ^ coro_r ^ lnp ^ (sc as u64) ^ ((sc2 as u64) << 1) }};"
                    ),
                    [a, b, flag],
                )
            }
            // Wave 117: float_math_edge (cbrt/powf/powi/hypot/div_euclid/round_ties_even/mul_add FMA),
            // enum_drop_unwind (multi-variant Drop enum + partial overwrite + unwind drop order),
            // and packed_unaligned_ref (#[repr(packed)] / #[repr(packed(2))] odd-stride array + unaligned read/write + async await).
            6 => {
                let (a, b, flag) = (self.ex(T::U64, 1), self.ex(T::U64, 1), self.ex(T::Bool, 1));
                let r = self.fresh("mp");
                self.push(&r, V::S(T::U64, true));
                st(
                    &format!("let mut {r}: u64 = math_drop_pack_probe(@, @, @);"),
                    [a, b, flag],
                )
            }
            // Clori/Nushell real-world user regression torture (Wave 116):
            // box_move (*x = x.update()), scopes (sibling homonym block consts), layout (size_of::<T::Item>()),
            // const_assert (generic unit inline const), borrowck (filter/members/variants/callback/iterator),
            // typeck/resolve (namespace/bounds/inference/gat/literal/array/enum_key), + Nushell filter+sum SIMD.
            _ => {
                let (a, b, flag) = (self.ex(T::U64, 1), self.ex(T::U64, 1), self.ex(T::Bool, 1));
                let r = self.fresh("cl");
                self.push(&r, V::S(T::U64, true));
                st(
                    &format!("let mut {r}: u64 = clori_probe(@, @, @);"),
                    [a, b, flag],
                )
            }
        })
    }

    // ---- items ----

    fn types(&mut self) {
        for k in 0..3 {
            let n = 1 + self.r.below(5);
            let fields: Vec<(T, usize)> =
                (0..n).map(|_| (self.any(), if self.r.chance(25) { 1 + self.r.below(6) } else { 0 })).collect();
            let name = format!("S{k}");
            let (mut def, mut arb, mut show) = (String::new(), String::new(), String::new());
            for (i, &(t, len)) in fields.iter().enumerate() {
                let ty = if len == 0 { t.name().to_string() } else { format!("[{}; {len}]", t.name()) };
                def.push_str(&format!("f{i}: {ty}, "));
                arb.push_str(&format!("f{i}: Arb::arb(r), "));
                show.push_str(&format!("self.f{i}.show(o); o.push(';'); "));
            }
            let derive = if self.r.chance(50) { "#[repr(C)] " } else { "" };
            let text = format!(
                "#[derive(Clone, Copy)] {derive}struct {name} {{ {def}}}\n\
                 impl Arb for {name} {{ fn arb(r: &mut R) -> {name} {{ {name} {{ {arb}}} }} }}\n\
                 impl Show for {name} {{ fn show(&self, o: &mut String) {{ o.push('{{'); {show}o.push('}}'); }} }}"
            );
            self.items.push(Item { name: name.clone(), node: fixed(&text) });
            self.structs.push(Struct { name, fields });
        }
        for k in 0..2 {
            let n = 2 + self.r.below(4);
            let variants: Vec<Vec<T>> =
                (0..n).map(|_| (0..self.r.below(3)).map(|_| self.any()).collect::<Vec<T>>()).collect();
            let name = format!("E{k}");
            let (mut def, mut arb) = (String::new(), String::new());
            for (i, fields) in variants.iter().enumerate() {
                let tys: Vec<&str> = fields.iter().map(|t| t.name()).collect();
                let args = vec!["Arb::arb(r)"; fields.len()].join(", ");
                let (tys, args) = match fields.len() {
                    0 => (String::new(), String::new()),
                    _ => (format!("({})", tys.join(", ")), format!("({args})")),
                };
                def.push_str(&format!("V{i}{tys}, "));
                let pat = if i + 1 == n { "_".to_string() } else { i.to_string() };
                arb.push_str(&format!("{pat} => {name}::V{i}{args}, "));
            }
            let text = format!(
                "#[derive(Clone, Copy)] enum {name} {{ {def}}}\n\
                 impl Arb for {name} {{ fn arb(r: &mut R) -> {name} {{ match r.next() % {n} {{ {arb}}} }} }}"
            );
            self.items.push(Item { name: name.clone(), node: fixed(&text) });
            self.enums.push(Enum { name, variants });
        }
        for k in 0..2 {
            let t = if k == 0 { T::U32 } else { self.any_int() };
            let n = t.name();
            let name = format!("Tr{}", n);
            if self.items.iter().any(|i| i.name == name) {
                continue;
            }
            let mut text = format!("trait {name} {{ fn go(&self, x: {n}) -> {n}; }}\n");
            let mut parts = vec![];
            for j in 0..3 {
                self.vars.clear();
                self.push("x", V::S(t, false));
                self.push("self.0", V::S(t, false));
                let hint = self.r.pick(&["", "#[inline(never)] ", ""]);
                text.push_str(&format!(
                    "struct D{n}{j}({n});\nimpl {name} for D{n}{j} {{ {hint}fn go(&self, x: {n}) -> {n} {{ @ }} }}\n"
                ));
                parts.push(self.ex(t, 3));
            }
            text.push_str(&format!(
                "fn mk{n}(r: &mut R) -> Box<dyn {name}> {{ let x = Arb::arb(r); match r.next() % 3 {{ \
                 0 => Box::new(D{n}0(x)), 1 => Box::new(D{n}1(x)), _ => Box::new(D{n}2(x)) }} }}"
            ));
            self.items.push(Item { name: format!("mk{n}"), node: Node::new(Kind::Fixed, &text, parts) });
            self.items.push(Item { name, node: fixed("") });
            self.vars.clear();
        }
        self.abi_and_devirt_types();
    }

    fn abi_and_devirt_types(&mut self) {
        // Exact ABI boundary structs: 16B (<=16B Freeze &T promo + SIMD PartialEq), 20B/24B/32B (17..=32B ABI + sret + SROA).
        let s16 = "#[derive(Clone, Copy, PartialEq)] #[repr(C)] struct S16 { f0: u64, f1: u32, f2: u16, f3: u8, f4: u8 }\n\
            impl Arb for S16 { fn arb(r: &mut R) -> S16 { S16 { f0: Arb::arb(r), f1: Arb::arb(r), f2: Arb::arb(r), f3: Arb::arb(r), f4: Arb::arb(r) } } }\n\
            impl Show for S16 { fn show(&self, o: &mut String) { o.push('{'); self.f0.show(o); o.push(';'); self.f1.show(o); o.push(';'); self.f2.show(o); o.push(';'); self.f3.show(o); o.push(';'); self.f4.show(o); o.push('}'); } }";
        self.items.push(Item { name: "S16".into(), node: fixed(s16) });
        self.structs.push(Struct {
            name: "S16".into(),
            fields: vec![(T::U64, 0), (T::U32, 0), (T::U16, 0), (T::U8, 0), (T::U8, 0)],
        });

        let s20 = "#[derive(Clone, Copy, PartialEq)] #[repr(C)] struct S20 { f0: u64, f1: u64, f2: u32 }\n\
            impl Arb for S20 { fn arb(r: &mut R) -> S20 { S20 { f0: Arb::arb(r), f1: Arb::arb(r), f2: Arb::arb(r) } } }\n\
            impl Show for S20 { fn show(&self, o: &mut String) { o.push('{'); self.f0.show(o); o.push(';'); self.f1.show(o); o.push(';'); self.f2.show(o); o.push('}'); } }";
        self.items.push(Item { name: "S20".into(), node: fixed(s20) });
        self.structs.push(Struct { name: "S20".into(), fields: vec![(T::U64, 0), (T::U64, 0), (T::U32, 0)] });

        let s24 = "#[derive(Clone, Copy, PartialEq)] #[repr(C)] struct S24 { f0: u64, f1: u64, f2: u64 }\n\
            impl Arb for S24 { fn arb(r: &mut R) -> S24 { S24 { f0: Arb::arb(r), f1: Arb::arb(r), f2: Arb::arb(r) } } }\n\
            impl Show for S24 { fn show(&self, o: &mut String) { o.push('{'); self.f0.show(o); o.push(';'); self.f1.show(o); o.push(';'); self.f2.show(o); o.push('}'); } }";
        self.items.push(Item { name: "S24".into(), node: fixed(s24) });
        self.structs.push(Struct { name: "S24".into(), fields: vec![(T::U64, 0), (T::U64, 0), (T::U64, 0)] });

        let s32 = "#[derive(Clone, Copy, PartialEq)] #[repr(C)] struct S32 { f0: u64, f1: u64, f2: u64, f3: u64 }\n\
            impl Arb for S32 { fn arb(r: &mut R) -> S32 { S32 { f0: Arb::arb(r), f1: Arb::arb(r), f2: Arb::arb(r), f3: Arb::arb(r) } } }\n\
            impl Show for S32 { fn show(&self, o: &mut String) { o.push('{'); self.f0.show(o); o.push(';'); self.f1.show(o); o.push(';'); self.f2.show(o); o.push(';'); self.f3.show(o); o.push('}'); } }";
        self.items.push(Item { name: "S32".into(), node: fixed(s32) });
        self.structs
            .push(Struct { name: "S32".into(), fields: vec![(T::U64, 0), (T::U64, 0), (T::U64, 0), (T::U64, 0)] });

        // ABI & SROA escape helpers (sret + by-value 20B/24B/32B + escaping &mut field + constant-arg specialization).
        self.items.push(Item {
            name: "abi_touch_u64".into(),
            node: fixed(
                "#[inline(never)] fn abi_touch_u64(p: &mut u64, k: u64) -> u64 { \
                 let o = *p; *p = o.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(k ^ 1); o }",
            ),
        });
        self.items.push(Item {
            name: "abi_roundtrip_s20".into(),
            node: fixed(
                "#[inline(never)] fn abi_roundtrip_s20(mut a: S20, b: &S20, k: u64) -> S20 { \
                 a.f0 = a.f0.wrapping_add(b.f1 ^ k); a.f1 = a.f1.wrapping_sub(b.f0); a.f2 = a.f2.wrapping_add(b.f2 ^ (k as u32)); a }",
            ),
        });
        self.items.push(Item {
            name: "abi_roundtrip_s24".into(),
            node: fixed(
                "#[inline(never)] fn abi_roundtrip_s24(mut a: S24, b: &S24, k: u64) -> S24 { \
                 a.f0 = a.f0.wrapping_add(b.f2 ^ k); a.f1 = a.f1 ^ b.f0; a.f2 = a.f2.wrapping_add(b.f1); a }",
            ),
        });
        self.items.push(Item {
            name: "abi_roundtrip_s32".into(),
            node: fixed(
                "#[inline(never)] fn abi_roundtrip_s32(mut a: S32, b: &S32, k: u64) -> S32 { \
                 a.f0 = a.f0.wrapping_add(b.f3 ^ k); a.f1 = a.f1.wrapping_sub(b.f2); a.f2 = a.f2 ^ b.f1; a.f3 = a.f3.wrapping_add(b.f0); a }",
            ),
        });
        let spec_hint = self.r.pick(&["", "#[inline(never)] "]);
        self.items.push(Item {
            name: "h_spec".into(),
            node: fixed(&format!(
                "{spec_hint}fn h_spec(flag: bool, mode: u8, st: &S16, x: u64) -> u64 {{ \
                 let base = st.f0.wrapping_add(st.f1 as u64).wrapping_add((st.f2 as u64) << 8).wrapping_add(st.f3 as u64); \
                 if flag {{ match mode {{ 0 => base.wrapping_add(x), 1 => base ^ x.rotate_left(7), _ => base.wrapping_mul(x | 1) }} }} \
                 else {{ base.wrapping_sub(x).wrapping_add(st.f4 as u64) }} }}"
            )),
        });

        // Multi-way dense (7-variant E2) & sparse #[repr(u8)] (8-variant E3) enums.
        let e2 = "#[derive(Clone, Copy)] enum E2 { V0, V1(u32), V2(u64, u8), V3(u16, u16), V4(i32), V5, V6(u64) }\n\
            impl E2 { fn from_idx(k: u64, x: u64) -> E2 { match k % 7 { \
            0 => E2::V0, 1 => E2::V1(x as u32), 2 => E2::V2(x, (x >> 8) as u8), 3 => E2::V3(x as u16, (x >> 16) as u16), \
            4 => E2::V4(x as i32), 5 => E2::V5, _ => E2::V6(x) } } }\n\
            impl Arb for E2 { fn arb(r: &mut R) -> E2 { let k = r.next(); let x = r.next(); E2::from_idx(k, x) } }";
        self.items.push(Item { name: "E2".into(), node: fixed(e2) });
        self.enums.push(Enum {
            name: "E2".into(),
            variants: vec![
                vec![],
                vec![T::U32],
                vec![T::U64, T::U8],
                vec![T::U16, T::U16],
                vec![T::I32],
                vec![],
                vec![T::U64],
            ],
        });

        let e3 = "#[derive(Clone, Copy)] #[repr(u8)] enum E3 { V0 = 0, V1 = 1, V2 = 2, V3 = 5, V4 = 11, V5 = 23, V6 = 64, V7 = 200 }\n\
            impl E3 { fn from_idx(k: u64) -> E3 { match k % 8 { \
            0 => E3::V0, 1 => E3::V1, 2 => E3::V2, 3 => E3::V3, 4 => E3::V4, 5 => E3::V5, 6 => E3::V6, _ => E3::V7 } } }\n\
            impl Arb for E3 { fn arb(r: &mut R) -> E3 { E3::from_idx(r.next()) } }";
        self.items.push(Item { name: "E3".into(), node: fixed(e3) });
        self.enums.push(Enum {
            name: "E3".into(),
            variants: vec![vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]],
        });

        // 1-impl trait (DevOne) + static vtable, 2-impl trait (DevTwo) + const vtable array,
        // 4-impl trait (DevMany), and supertrait upcast pair (DevBase / DevSub).
        let h1 = self.r.pick(&["", "#[inline(never)] "]);
        let dev_one = format!(
            "trait DevOne: Sync {{ fn go(&self, x: u32) -> u32; }}\n\
             struct DOne(u32);\n\
             impl DevOne for DOne {{ {h1}fn go(&self, x: u32) -> u32 {{ x.wrapping_mul(3).wrapping_add(self.0 ^ 0x55) }} }}\n\
             static S_DEV_ONE: &dyn DevOne = &DOne(17);\n\
             fn mk_dev_one(x: u32) -> Box<dyn DevOne> {{ Box::new(DOne(x)) }}"
        );
        self.items.push(Item { name: "DevOne".into(), node: fixed(&dev_one) });

        let (h2a, h2b) = (self.r.pick(&["", "#[inline(never)] "]), self.r.pick(&["", "#[inline(never)] "]));
        let dev_two = format!(
            "trait DevTwo {{ fn go(&self, x: u32) -> u32; }}\n\
             struct DTwo0(u32); struct DTwo1(u32);\n\
             impl DevTwo for DTwo0 {{ {h2a}fn go(&self, x: u32) -> u32 {{ x.wrapping_add(self.0).rotate_left(3) }} }}\n\
             impl DevTwo for DTwo1 {{ {h2b}fn go(&self, x: u32) -> u32 {{ (x ^ self.0).wrapping_mul(5).wrapping_add(1) }} }}\n\
             const C_DEV_TWO: [&dyn DevTwo; 2] = [&DTwo0(3), &DTwo1(9)];\n\
             fn mk_dev_two(x: u32) -> Box<dyn DevTwo> {{ if (x & 1) == 0 {{ Box::new(DTwo0(x)) }} else {{ Box::new(DTwo1(x)) }} }}"
        );
        self.items.push(Item { name: "DevTwo".into(), node: fixed(&dev_two) });

        let dev_many = "trait DevMany { fn go(&self, x: u32) -> u32; }\n\
            struct DMany0(u32); struct DMany1(u32); struct DMany2(u32); struct DMany3(u32);\n\
            impl DevMany for DMany0 { fn go(&self, x: u32) -> u32 { x.wrapping_add(self.0) } }\n\
            impl DevMany for DMany1 { fn go(&self, x: u32) -> u32 { x.wrapping_sub(self.0) } }\n\
            impl DevMany for DMany2 { fn go(&self, x: u32) -> u32 { x ^ self.0.rotate_left(5) } }\n\
            impl DevMany for DMany3 { #[inline(never)] fn go(&self, x: u32) -> u32 { x.wrapping_mul(self.0 | 1) } }\n\
            fn mk_dev_many(x: u32) -> Box<dyn DevMany> { match x & 3 { \
            0 => Box::new(DMany0(x)), 1 => Box::new(DMany1(x)), 2 => Box::new(DMany2(x)), _ => Box::new(DMany3(x)) } }";
        self.items.push(Item { name: "DevMany".into(), node: fixed(dev_many) });

        let dev_sub = "trait DevBase { fn base(&self, x: u32) -> u32; }\n\
            trait DevSub: DevBase { fn ext(&self, x: u32) -> u32; }\n\
            struct DSub0(u32); struct DSub1(u32);\n\
            impl DevBase for DSub0 { fn base(&self, x: u32) -> u32 { x.wrapping_add(self.0 ^ 11) } }\n\
            impl DevSub for DSub0 { fn ext(&self, x: u32) -> u32 { x.wrapping_mul(7).wrapping_add(self.0) } }\n\
            impl DevBase for DSub1 { #[inline(never)] fn base(&self, x: u32) -> u32 { x.wrapping_sub(self.0).rotate_right(4) } }\n\
            impl DevSub for DSub1 { fn ext(&self, x: u32) -> u32 { (x ^ self.0).wrapping_add(29) } }\n\
            #[inline(never)] fn dev_call_base(b: &dyn DevBase, x: u32) -> u32 { b.base(x) }\n\
            fn mk_dev_sub(x: u32) -> Box<dyn DevSub> { if (x & 2) == 0 { Box::new(DSub0(x)) } else { Box::new(DSub1(x)) } }";
        self.items.push(Item { name: "DevSub".into(), node: fixed(dev_sub) });

        // Alien Wave 106-111 helper items (I-05b ptr-tagged enums, I-07 aligned structs, I-17 Futamura partial eval, const_spec callbacks, arg_promo const-ret).
        self.items.push(Item {
            name: "Align32".into(),
            node: fixed(
                "#[repr(align(32))] struct Align32(u64, u64);\n\
                 #[repr(align(64))] struct Align64(u64, u64);\n\
                 #[inline(never)] fn nocap_sum(xs: &[u64]) -> u64 { let mut s = 0u64; for &x in xs { s = s.wrapping_add(x ^ 0x55); } s }",
            ),
        });
        self.items.push(Item {
            name: "PtrTagClean".into(),
            node: fixed(
                "enum PtrTagClean<'a> { A(&'a u64), B(&'a u32), Empty }\n\
                 enum PtrTagBox { L(Box<u64>), R(Box<(u64, u64)>), Z }\n\
                 enum PtrTagBorrowed<'a> { A(&'a u64), B(&'a u32) }\n\
                 enum NodeRef4<'a> { Leaf(&'a u64), Branch(&'a S16), Meta(&'a S24), Empty }\n\
                 enum NodeBox4 { L(Box<u64>), B(Box<S16>), M(Box<S24>), E }",
            ),
        });
        self.items.push(Item {
            name: "pe_fnv1a".into(),
            node: fixed(
                "static PE_LUT_BOOL: [u8; 32] = [1,0,1,1,0,0,1,0, 1,1,0,1,0,1,0,0, 0,1,1,0,1,0,0,1, 1,0,0,1,0,1,1,0];\n\
                 static PE_LUT_NIB: [u8; 16] = [3,7,1,14,9,0,12,5, 2,15,8,4,11,6,13,10];\n\
                 static PE_LUT_FULL: [u8; 16] = [0x91,0xa2,0x33,0x44,0xf5,0x66,0x17,0x88, 0x29,0xba,0x0b,0xcc,0x7d,0xee,0x5f,0xd0];\n\
                 static PE_LUT32: [u8; 32] = [11,22,33,44,55,66,77,88, 99,110,121,132,143,154,165,176, 187,198,209,220,231,242,253,5, 16,27,38,49,60,71,82,93];\n\
                 static PE_POW2_LUT: [u64; 16] = [1<<0,1<<1,1<<2,1<<3,1<<4,1<<5,1<<6,1<<7, 1<<8,1<<9,1<<10,1<<11,1<<12,1<<13,1<<14,1<<15];\n\
                 fn pe_static_luts(x: u8) -> u64 { \
                 let a = PE_LUT_BOOL[(x & 31) as usize] as u64; \
                 let b = PE_LUT_NIB[(x & 15) as usize] as u64; \
                 let c = (if (x as usize) < 16 { PE_LUT_FULL[x as usize] } else { PE_LUT_FULL[(x & 15) as usize] }) as u64; \
                 let e = PE_LUT32[(x & 31) as usize] as u64; \
                 let d = PE_POW2_LUT[(x & 15) as usize]; \
                 let mut hit5 = 0u64; for &m in &[3u8, 17, 42, 99, 201] { if x == m { hit5 = 1; break; } } \
                 let ct = (PE_LUT32.contains(&x) as u64) | (([3u8, 17, 42, 99, 201, 250].contains(&x) as u64) << 1); \
                 let idc = (matches!(x, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_') as u64) << 2; \
                 a.wrapping_add(b).wrapping_add(c).wrapping_add(e) ^ d ^ (hit5 << 20) ^ ((ct | idc) << 24) }\n\
                 #[inline(never)] fn pe_kw30_probe(k: u8) -> u64 { \
                 const TABS: [&str; 36] = [ \
                     \"as\", \"fn\", \"if\", \"in\", \"do\", \"for\", \"let\", \"mod\", \"mut\", \"pub\", \"ref\", \"use\", \
                     \"else\", \"enum\", \"impl\", \"loop\", \"move\", \"self\", \"true\", \"type\", \
                     \"async\", \"await\", \"break\", \"const\", \"crate\", \"false\", \"match\", \"trait\", \"where\", \"while\", \
                     \"continue\", \"return\", \"\", \"\\0\", \"\\x01\", \"zzzz\"]; \
                 let s = TABS[(k as usize) % TABS.len()]; \
                 let v1: u64 = match s { \
                     \"as\" => 1, \"fn\" => 2, \"if\" => 3, \"in\" => 4, \"do\" => 5, \
                     \"for\" => 6, \"let\" => 7, \"mod\" => 8, \"mut\" => 9, \"pub\" => 10, \"ref\" => 11, \"use\" => 12, \
                     \"else\" => 13, \"enum\" => 14, \"impl\" => 15, \"loop\" => 16, \"move\" => 17, \"self\" => 18, \"true\" => 19, \"type\" => 20, \
                     \"async\" => 21, \"await\" => 22, \"break\" => 23, \"const\" => 24, \"crate\" => 25, \"false\" => 26, \"match\" => 27, \"trait\" => 28, \"where\" => 29, \"while\" => 30, \
                     \"continue\" => 31, \"return\" => 32, \"\" => 33, _ => 99 }; \
                 const METHODS: [&str; 12] = [\"get\", \"POST\", \"Put\", \"DELETE\", \"patch\", \"HEAD\", \"g@t\", \"P[ST\", \"`et\", \"Content-Type\", \"Content-Security-Policy-27B\", \"Content-Security-Policy-27@\"]; \
                 let m = METHODS[(k as usize) % METHODS.len()]; \
                 let v2: u64 = if m.eq_ignore_ascii_case(\"GET\") { 1 } else if m.eq_ignore_ascii_case(\"POST\") { 2 } \
                     else if m.eq_ignore_ascii_case(\"PUT\") { 3 } else if m.eq_ignore_ascii_case(\"DELETE\") { 4 } \
                     else if m.eq_ignore_ascii_case(\"PATCH\") { 5 } else if m.eq_ignore_ascii_case(\"content-type\") { 6 } \
                     else if m.eq_ignore_ascii_case(\"content-security-policy-27b\") { 7 } \
                     else if m.eq_ignore_ascii_case(\"g`t\") { 8 } else if m.eq_ignore_ascii_case(\"p{st\") { 9 } else { 10 }; \
                 v1 ^ (v2 << 8) }\n\
                 fn pe_fnv1a(s: &str) -> u64 { \
                 let mut h = 0xcbf29ce484222325u64; \
                 for &b in s.as_bytes() { h = (h ^ (b as u64)).wrapping_mul(0x100000001b3); } h }\n\
                 fn pe_lut2(a: u8, b: bool) -> u8 { \
                 let k = a & 15; \
                 if b { match k { 0 | 3 | 6 | 9 => 11, 1 | 4 | 7 => 22, 2 | 5 => 33, _ => k.wrapping_mul(3) } } \
                 else { match k { 0..=4 => k + 7, 5..=10 => k ^ 0x2a, _ => 99 } } }\n\
                 fn pe_strided(s: &[u64], stride: usize) -> u64 { \
                 let mut acc = 0u64; let mut i = 0usize; \
                 while i < s.len() { acc = acc.wrapping_add(s[i]); i += stride; } acc }\n\
                 fn pe_str_eq_probe(k: u8, flip: bool) -> u64 { \
                 let mut b = *b\"rustc_span_symbol_concorde_32byt\"; \
                 if flip { b[(k as usize) & 31] ^= 1; } \
                 let s = std::str::from_utf8(&b).unwrap_or(\"\"); \
                 let sub = &s[..(k as usize % 33)]; \
                 ((sub == \"r\") as u64) \
                 | (((sub == \"rus\") as u64) << 1) \
                 | (((sub == \"rustc_s\") as u64) << 2) \
                 | (((sub == \"rustc_sp\") as u64) << 3) \
                 | (((sub == \"rustc_span_s\") as u64) << 4) \
                 | (((sub == \"rustc_span_symbo\") as u64) << 5) \
                 | (((sub == \"rustc_span_symbol_concorde_32byt\") as u64) << 6) \
                 | (((s == \"rustc_span_symbol_concorde_32byt\") as u64) << 7) \
                 | (((b[..7].cmp(b\"rustc_s\") as i8) as u64) << 8) }\n\
                 fn pe_prefix_memchr_probe(k: u8, flip: bool) -> u64 { \
                 let mut b = *b\"concorde_simd_memchr_prefix_32by\"; \
                 if flip { b[(k as usize) & 31] ^= 0x80; } \
                 let ascii = b.is_ascii() as u64; \
                 let pos = b.iter().position(|&c| c == b'_').unwrap_or(99) as u64; \
                 let sw = (b.starts_with(b\"c\") as u64) | ((b.starts_with(b\"concorde\") as u64) << 1) | ((b.starts_with(b\"concorde_simd_me\") as u64) << 2); \
                 let ew = (b.ends_with(b\"y\") as u64) | ((b.ends_with(b\"_32by\") as u64) << 1) | ((b.ends_with(b\"memchr_prefix_32by\") as u64) << 2); \
                 let st = std::str::from_utf8(&b).unwrap_or(\"a::b->c/d\"); \
                 let sp_c = (st.contains(\"::\") as u64) | ((st.find(\"->\").unwrap_or(0) as u64) << 1) | ((st.strip_prefix(\"concorde_\").is_some() as u64) << 6) | ((st.strip_suffix(\"_32by\").is_some() as u64) << 7); \
                 let (so_l, so_r) = st.split_once('_').unwrap_or((\"\", \"\")); \
                 let (rso_l, rso_r) = st.rsplit_once('_').unwrap_or((\"\", \"\")); \
                 let pad_s = format!(\"{:>8}|{:<6}|{:^7}|{:.3}|{:8.3}\", \"hi\", \"abc\", \"x\", \"abcdef\", \"abcdef\"); \
                 let prs = \"12345\".parse::<u64>().unwrap_or(0); \
                 ascii | (pos << 4) | (sw << 12) | (ew << 16) ^ (sp_c << 20) ^ ((so_l.len() ^ so_r.len() ^ rso_l.len() ^ rso_r.len() ^ pad_s.len()) as u64) ^ (pad_s.as_bytes()[0] as u64) ^ prs }\n\
                 #[inline(never)] fn pe_pair_spec(mode: u8, sel: u8, x: u64) -> u64 { \
                 match (mode, sel) { (1, 0) => x.wrapping_mul(3) ^ 0x11, (2, 1) => x.rotate_left(9).wrapping_add(7), (3, 0) => !x ^ (x >> 5), _ => x.wrapping_add(mode as u64) } }",
            ),
        });
        self.items.push(Item {
            name: "cb_apply".into(),
            node: fixed(
                "#[inline(never)] fn cb_mix1(x: u64) -> u64 { x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(13) }\n\
                 #[inline(never)] fn cb_mix2(x: u64) -> u64 { (x ^ 0x55aa_55aa).wrapping_add(x >> 7) }\n\
                 fn cb_apply(f: fn(u64) -> u64, x: u64, do_panic: bool) -> u64 { \
                 let a = f(x); if do_panic && (x & 3) == 3 { panic!(\"cb\"); } f(a ^ 7) }\n\
                 fn const_ret_probe(x: u64) -> u64 { \
                 if (x & 1) == 0 { 0x5a5a_1234 } else if (x & 2) == 0 { 0x5a5a_1234 } else { 0x5a5a_1234 } }\n\
                 #[inline(never)] fn ip_bool_param(b: u8, x: u64) -> u64 { \
                 let ext = b as u64; if b != 0 { x.wrapping_add(ext) } else { x ^ ext ^ 0x1234 } }\n\
                 #[inline(never)] fn promo_accum(xs: &[u64], acc: &mut u64) { \
                 for &x in xs { *acc = acc.wrapping_add(x); if (x & 3) == 1 { *acc ^= 0x55; } } }\n\
                 #[inline(never)] fn sparse_s32_read(s: &S32, k: u64) -> u64 { s.f0.wrapping_add(s.f3 ^ k) }\n\
                 #[repr(C)] struct Nested64 { pad0: u64, sub: S32, tail: u64, flag: u32, extra: u32 }\n\
                 #[inline(never)] fn sparse_ro3(n: &Nested64, k: u64, m: u64, p: u64, q: u64) -> u64 { \
                 n.pad0.wrapping_add(n.sub.f2 ^ k).wrapping_add((n.flag as u64).wrapping_mul(m | 1)) ^ p ^ q }\n\
                 #[inline(never)] fn sparse_ro2_with_frame(n: &Nested64, k: u64) -> S24 { \
                 let mut loc = [k, n.sub.f1, n.tail, k ^ 7, n.sub.f1 ^ n.tail, k.wrapping_add(3)]; \
                 for j in 0..6 { loc[j] = loc[j].wrapping_add(j as u64); } \
                 S24 { f0: loc[0] ^ loc[1], f1: loc[2].wrapping_add(loc[3]), f2: loc[4] ^ loc[5] } }\n\
                 #[inline(never)] fn sparse_cond_ro2(n: &Nested64, cond: bool, k: u64) -> u64 { \
                 if cond { n.sub.f1.wrapping_add(n.tail ^ k) } else { n.pad0 ^ k.rotate_left(3) } }\n\
                 #[inline(never)] fn sparse_dead_and_ro(_dead: u64, n: &Nested64, k: u64) -> u64 { \
                 n.sub.f0.wrapping_add(n.sub.f3 ^ k) }\n\
                 struct MiniDecodeIter<'a> { data: &'a [u8], pos: usize, end: usize, ctx: &'a Nested64 }\n\
                 impl<'a> Iterator for MiniDecodeIter<'a> { type Item = u64; \
                 #[inline(never)] fn next(&mut self) -> Option<u64> { \
                 if self.pos >= self.end { return None; } \
                 let b = self.data[self.pos] as u64; self.pos += 1; \
                 Some(b.wrapping_add(self.ctx.pad0 ^ self.ctx.sub.f2).wrapping_add(self.ctx.tail ^ (self.ctx.flag as u64))) } }\n\
                 struct CellWrap { c: Cell<u64>, k: u64 }\n\
                 #[inline(never)] fn cell_wrap_touch(w: &CellWrap, x: u64) -> u64 { \
                 let o = w.c.get(); w.c.set(o.wrapping_add(x ^ w.k)); o }\n\
                 #[inline(never)] fn ctx_pin_leaf(ctx: &S32, x: u64) -> u64 { ctx.f0.wrapping_add(ctx.f2).wrapping_add(x ^ ctx.f1) }\n\
                 #[inline(never)] fn ctx_pin_mid(x: u64, ctx: &S32) -> u64 { ctx_pin_leaf(ctx, x.wrapping_mul(3) ^ ctx.f3) }\n\
                 #[inline(never)] fn ctx_pin_root(ctx: &S32, x: u64) -> u64 { let a = ctx_pin_mid(x, ctx); ctx_pin_leaf(ctx, a ^ 7) }\n\
                 #[inline(never)] fn ctx_pin_tiny(ctx: &S32, x: u64) -> u64 { ctx_pin_root(ctx, x) }\n\
                 #[inline(never)] fn ctx_stack_arg(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64, ctx: &S32) -> u64 { \
                 ctx_pin_leaf(ctx, a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7 ^ a8) }\n\
                 struct LargeNiche48 { nz: std::num::NonZeroU64, data: [u64; 5] }\n\
                 #[inline(never)] fn large_niche_probe(a: u64, b: u64, flag: bool) -> u64 { \
                 let opt: Option<LargeNiche48> = if flag { std::num::NonZeroU64::new(a | 1).map(|nz| LargeNiche48 { nz, data: [a, b, a ^ b, a.wrapping_add(b), b ^ 0x55] }) } else { None }; \
                 match opt { Some(v) => v.nz.get() ^ v.data[0] ^ v.data[4], None => b ^ 0xaa } }\n\
                 #[inline(never)] fn ctx3_leaf(c0: &S32, c1: &S24, c2: &S16, x: u64, pan: bool) -> u64 { \
                 if pan && (x & 7) == 5 { panic!(\"ctx3\"); } \
                 c0.f0.wrapping_add(c1.f1).wrapping_add(c2.f0) ^ x.wrapping_add(c1.f2) }\n\
                 #[inline(never)] fn ctx3_mid(x: u64, c0: &S32, c1: &S24, c2: &S16, pan: bool) -> u64 { \
                 ctx3_leaf(c0, c1, c2, x.wrapping_mul(5) ^ c0.f3 ^ (c2.f1 as u64), pan) }\n\
                 #[inline(never)] fn ctx3_root(c0: &S32, c1: &S24, c2: &S16, x: u64, pan: bool) -> u64 { \
                 let a = ctx3_mid(x, c0, c1, c2, pan); ctx3_leaf(c0, c1, c2, a ^ 13, false) }\n\
                 struct YieldOnce(bool);\n\
                 impl std::future::Future for YieldOnce { type Output = (); \
                 fn poll(mut self: std::pin::Pin<&mut Self>, _cx: &mut std::task::Context<'_>) -> std::task::Poll<()> { \
                 if self.0 { std::task::Poll::Ready(()) } else { self.0 = true; std::task::Poll::Pending } } }\n\
                 #[inline(never)] fn coro_clobber_stack(k: u64) -> u64 { \
                 let mut junk = [k ^ 0xdead_beef_cafe_babe; 64]; bb(&mut junk); junk[(k as usize) & 63] }\n\
                 fn coro_run<F: std::future::Future<Output = u64>>(fut: F) -> u64 { \
                 let mut fut = Box::pin(fut); let w = std::task::Waker::noop(); let mut cx = std::task::Context::from_waker(w); \
                 let mut step = 1u64; \
                 loop { match fut.as_mut().poll(&mut cx) { \
                     std::task::Poll::Ready(v) => return v, \
                     std::task::Poll::Pending => { bb(coro_clobber_stack(step)); step += 1; } \
                 } } }\n\
                 #[inline(never)] fn coro_poll_probe(a: u64, b: u64, cond: bool) -> u64 { \
                 coro_run(async move { \
                 let mut arr = [a, b, a ^ b, a.wrapping_add(b)]; let mut acc = a ^ 0x55aa; \
                 if cond { for j in 0..4usize { YieldOnce(false).await; arr[j] = arr[j].wrapping_add(acc ^ (j as u64)); acc = acc.wrapping_mul(3).wrapping_add(arr[j]); } } \
                 else if (a & 1) == 0 && (b & 2) != 0 { let saved = S24 { f0: a ^ 7, f1: b ^ 11, f2: acc }; YieldOnce(false).await; acc = acc.wrapping_add(saved.f0 ^ saved.f1 ^ saved.f2); } \
                 acc ^ arr[0] ^ arr[3] }) }\n\
                 #[inline(never)] fn lower_niche_res(xs: &[u64], k: u64) -> Result<u64, ()> { \
                 let p = xs.get((k as usize) & 15).ok_or(())?; Ok((*p).wrapping_add(k)) }\n\
                 #[inline(never)] fn lower_cf_probe(xs: &[u64], ys: &[u64], k: u64) -> std::ops::ControlFlow<u64, u64> { \
                 let mut acc = k; \
                 for (&a, &b) in xs.iter().zip(ys.iter()) { \
                     acc = acc.wrapping_add(a ^ b); \
                     if (acc & 31) == 13 { return std::ops::ControlFlow::Break(acc ^ 0xaa); } \
                 } \
                 for ch in xs.chunks_exact(4) { acc = acc.wrapping_add(ch[0] ^ ch[1] ^ ch[2] ^ ch[3]); } \
                 std::ops::ControlFlow::Continue(acc) }\n\
                 #[inline(never)] fn kw_match_probe(k: u8) -> u64 { \
                 const KWS: [&str; 9] = [\"fn\", \"let\", \"pub\", \"struct\", \"impl\", \"match\", \"return\", \"where\", \"other\"]; \
                 match KWS[(k as usize) % KWS.len()] { \
                     \"fn\" => 11, \"let\" => 22, \"pub\" => 33, \"struct\" => 44, \
                     \"impl\" => 55, \"match\" => 66, \"return\" => 77, \"where\" => 88, _ => 99 } }\n\
                 #[inline(never)] fn lower_niche_probe(xs: &[u64], k: u64) -> Option<u64> { \
                 let g = *xs.get((k as usize) & 7)?; \
                 let nz = std::num::NonZeroU64::new(g).or(std::num::NonZeroU64::new(k | 1)); \
                 let a = nz.and(std::num::NonZeroU64::new(g ^ 3)).map(|v| v.get().wrapping_add(1)).unwrap_or(77); \
                 let b = lower_niche_res(xs, k).unwrap_or(55); \
                 let cf = match lower_cf_probe(xs, xs, k) { std::ops::ControlFlow::Break(v) | std::ops::ControlFlow::Continue(v) => v }; \
                 let mut s = g ^ a ^ b ^ cf ^ kw_match_probe(k as u8); \
                 for (i, &x) in xs.iter().enumerate() { s = s.wrapping_add(x ^ (i as u64)); } \
                 for &x in xs.iter().rev() { s = s.rotate_left(3) ^ x; } \
                 let mut pv: Vec<u64> = Vec::with_capacity(4); \
                 for &x in xs { pv.push(x ^ k); } \
                 let sr_v = if pv.len() >= 3 { pv.swap_remove(1) ^ pv.remove(0) } else { 0 }; \
                 pv.retain(|&x| (x & 3) != 0); \
                 if pv.is_empty() { pv.push(g ^ k); } \
                 let (sp_l, sp_r) = xs.split_at(xs.len() / 2); \
                 let sp_sum = (sp_l.iter().count() as u64) ^ ((sp_r.iter().count() as u64) << 4) ^ xs.get(0).copied().unwrap_or(0); \
                 let ox = std::num::NonZeroU64::new(g).xor(std::num::NonZeroU64::new(k)).map(|v| v.get()).unwrap_or(11); \
                 let rerr = lower_niche_res(xs, k).map_err(|_| 37u64).err().unwrap_or(19); \
                 let arc_v = *std::sync::Arc::new([g, k, g ^ k]); \
                 let col_v: Vec<u64> = xs.iter().copied().collect(); \
                 let map_v: Vec<u64> = xs.iter().map(|&x| x ^ k).collect(); \
                 let it_sum: u64 = xs.iter().map(|&x| x & 0xffff).sum(); \
                 let it_mn = xs.iter().copied().min().unwrap_or(0); \
                 let it_mx = xs.iter().copied().max().unwrap_or(0); \
                 let it_prod: u64 = xs.iter().take(4).map(|&x| (x & 7) + 1).product(); \
                 let pairs = [(1u8, g & 0xffff), (2u8, k & 0xffff), (3u8, (g ^ k) & 0xffff)]; \
                 let sum_ref: u64 = pairs.iter().map(|(_, s)| s).sum(); \
                 let prod_ref: u64 = [(1u8, (g & 7) + 1), (2u8, (k & 7) + 1)].iter().map(|(_, s)| s).product(); \
                 let flt_c = xs.iter().filter(|&&x| (x & 3) == 1).count() as u64; \
                 let mut win_s = 0u64; for w in xs.windows(2) { win_s = win_s.wrapping_add(w[0] ^ w[1]); } \
                 let rng_v: Vec<u64> = (0u64..12).map(|j| j.wrapping_mul(3) ^ k).collect(); \
                 let mut dr_v = rng_v.clone(); dr_v.drain(..); assert!(dr_v.is_empty()); \
                 let rng_s: u64 = (0u64..12).filter(|&j| (j & 1) == 0).sum(); \
                 let sb_c = \"concorde::fast->simd/bytes\".bytes().filter(|&b| b == b':').count() as u64; \
                 let sb_p = \"concorde::fast->simd/bytes\".bytes().position(|b| b == b'>').unwrap_or(99) as u64; \
                 let sk_s: u64 = xs.iter().skip(1).take(5).map(|&x| x & 0xffff).sum(); \
                 let mut app_a = vec![g, k]; let mut app_b = vec![g ^ k, g.wrapping_add(1)]; app_a.append(&mut app_b); assert!(app_b.is_empty()); \
                 let mut rch_s = 0u64; for ch in xs.rchunks_exact(2) { rch_s = rch_s.wrapping_add(ch[0] ^ ch[1]); } \
                 let mut best_v = 0u64; let mut best_i = 0usize; \
                 for (idx_a, &xv) in xs.iter().enumerate() { if xv > best_v { best_v = xv; best_i = idx_a; } } \
                 let col_s = col_v.last().copied().unwrap_or(0) ^ map_v.first().copied().unwrap_or(0) ^ it_sum ^ it_mn ^ it_mx ^ it_prod ^ sum_ref ^ prod_ref ^ (flt_c << 16) ^ win_s ^ rng_v[11] ^ rng_s ^ sb_c ^ (sb_p << 8) ^ sk_s ^ app_a[3] ^ rch_s ^ best_v ^ (best_i as u64); \
                 let mut cnt_if = 0usize; \
                 for &x in &pv { cnt_if += ((x & 3) == 1) as usize; } \
                 let mut sorted = [0u64; 16]; \
                 for j in 0..16usize { sorted[j] = (j as u64).wrapping_mul(7).wrapping_add(3); } \
                 let bs = sorted.binary_search(&((k & 127))).unwrap_or_else(|e| e) as u64; \
                 let mut it = xs.iter(); \
                 let any_h = it.any(|&x| (x & 3) == 1) as u64; \
                 let rem_c = it.count() as u64; \
                 let all_h = xs.iter().all(|&x| x != u64::MAX) as u64; \
                 let pos_h = xs.iter().position(|&x| (x & 7) == 5).unwrap_or(99) as u64; \
                 let fnd_h = xs.iter().find(|&&x| (x & 3) == 2).copied().unwrap_or(13); \
                 let fld_h = xs.iter().fold(k, |acc, &x| acc.wrapping_add(x ^ 0x33)); \
                 let mut fe_h = 0u64; xs.iter().for_each(|&x| fe_h = fe_h.wrapping_add(x.rotate_right(1))); \
                 let okr = std::num::NonZeroU64::new(g).ok_or(7u64).map(|v| v.get()).unwrap_or_else(|e| e); \
                 let okr2 = std::num::NonZeroU64::new(g ^ 1).ok_or_else(|| k ^ 3).map(|v| v.get()).unwrap_or_else(|e| e); \
                 let d = (k | 3).min(97); let (q, rm) = (g / d, g % d); \
                 let wmul = (g as u128).wrapping_mul(k as u128); \
                 Some(s ^ sr_v ^ sp_sum ^ ox ^ rerr ^ arc_v[2] ^ col_s ^ (cnt_if as u64) ^ bs ^ pv[pv.len() - 1] ^ any_h ^ (rem_c << 4) ^ (all_h << 8) ^ (pos_h << 12) ^ fnd_h ^ fld_h ^ fe_h ^ okr ^ okr2 ^ q ^ rm ^ (wmul as u64) ^ ((wmul >> 64) as u64)) }",
            ),
        });
        // Clori/Nushell 30-case regression & Nushell filter+sum SIMD torture suite (Wave 116).
        self.items.push(Item {
            name: "clori_probe".into(),
            node: fixed(
                "struct CloriOwned<'a>(&'a Cell<u64>, u64);\n\
                 impl Drop for CloriOwned<'_> { fn drop(&mut self) { self.0.set(self.0.get().wrapping_mul(31).wrapping_add(self.1)); } }\n\
                 impl<'a> CloriOwned<'a> { #[inline(never)] fn update(mut self, d: u64) -> Self { self.1 = self.1.wrapping_add(d); self } }\n\
                 const fn clori_make<const N: usize>() -> [u8; N] { [0; N] }\n\
                 trait CloriConv { type Item; }\n\
                 trait CloriHas { type X; }\n\
                 impl CloriHas for () { type X = u32; }\n\
                 impl CloriConv for u32 { type Item = [u8; 64]; }\n\
                 impl CloriConv for usize { type Item = usize; }\n\
                 fn clori_width<T: CloriConv>() -> usize where <() as CloriHas>::X: CloriConv<Item = [u8; 64]> { std::mem::size_of::<T::Item>() }\n\
                 fn clori_nonempty<T>() { const { assert!(std::mem::size_of::<T>() != 0) }; }\n\
                 fn clori_select<'a>(it: &mut dyn Iterator<Item = &'a u8>) -> Option<&'a u8> { it.next() }\n\
                 fn clori_probe_filter(xs: &[u8]) -> Option<&u8> { \
                     let mut seen = false; \
                     let mut iter = xs.iter().filter(|_| { let take = seen; seen = true; take }); \
                     let value = clori_select(&mut iter); \
                     if seen { value } else { None } }\n\
                 fn clori_probe_members<'a>(mut members: &mut [Option<&'a u8>]) -> Option<&'a u8> { \
                     loop { \
                         while let Some(None) = members.first() { members = &mut members[1..]; } \
                         let member = members.iter_mut().find(|x| **x == Some(&2)).and_then(Option::take); \
                         let found = member.or_else(|| members.first_mut().and_then(Option::take))?; \
                         if *found != 2 { return Some(found); } } }\n\
                 enum CloriEither<'a, 'b, T> where 'a: 'b { First(&'a T), Second(&'b T) }\n\
                 fn clori_probe_store<'a>(input: &'a u8, mut n: u8) -> Option<&'a u8> { \
                     let mut slot; let mut state: CloriEither<'a, '_, u8> = CloriEither::First(input); \
                     while n != 0 { n -= 1; state = match state { \
                         CloriEither::First(x) => { slot = *x; CloriEither::Second(&slot) } \
                         CloriEither::Second(x) => { slot = x.wrapping_add(1); CloriEither::Second(&slot) } }; } \
                     match state { CloriEither::First(x) => Some(x), CloriEither::Second(_) => None } }\n\
                 struct CloriNode(i32);\n\
                 trait CloriVisit { fn visit<'a, T, F>(&'a self, fallback: &'a CloriNode, f: &F) -> Option<T> where F: Fn(&'a CloriNode) -> std::ops::ControlFlow<Option<T>>; }\n\
                 impl CloriVisit for CloriNode { \
                     fn visit<'a, T, F>(&'a self, fallback: &'a CloriNode, f: &F) -> Option<T> where F: Fn(&'a CloriNode) -> std::ops::ControlFlow<Option<T>> { \
                         match f(self) { std::ops::ControlFlow::Break(x) => x, std::ops::ControlFlow::Continue(()) => f(fallback).break_value().flatten() } } }\n\
                 fn clori_choose<'a>(n: &'a CloriNode, fb: &'a CloriNode, cut: i32) -> std::ops::ControlFlow<Option<&'a CloriNode>> { \
                     std::ops::ControlFlow::Break(Some(if n.0 >= cut { n } else { fb })) }\n\
                 fn clori_cb_inline<'a>(x: &'a CloriNode, y: &'a CloriNode, c: i32) -> Option<&'a CloriNode> { x.visit(y, &|n| clori_choose(n, y, c)) }\n\
                 fn clori_cb_saved<'a>(x: &'a CloriNode, y: &'a CloriNode, c: i32) -> Option<&'a CloriNode> { x.visit(y, &|n: &CloriNode| clori_choose(n, y, c)).or_else(|| Some(x)) }\n\
                 fn clori_cb_nested<'a>(xs: &'a [CloriNode], y: &'a CloriNode, c: i32) -> Option<&'a CloriNode> { \
                     let cb = |n| clori_choose(n, y, c); xs.iter().find_map(|x| Some(x).and_then(|n| n.visit(y, &cb))) }\n\
                 struct CloriFrame(Vec<i32>);\n\
                 impl CloriFrame { \
                     fn visible<'s, 'f>(&'f self, scratch: &'s mut Vec<i32>) -> impl DoubleEndedIterator<Item = &'f i32> + 's where 'f: 's { \
                         scratch.push(0); self.0.iter().filter(move |x| !scratch.contains(x)) } \
                     fn base<'s, 'f>(&'f self, scratch: &'s [i32]) -> impl DoubleEndedIterator<Item = &'f i32> + 's where 'f: 's { \
                         self.0.iter().filter(move |x| !scratch.contains(x)) } }\n\
                 fn clori_iter_last(f: &CloriFrame) -> Option<&i32> { let mut s = vec![]; f.visible(&mut s).next_back() }\n\
                 fn clori_iter_find(fs: &[CloriFrame]) -> Option<&i32> { \
                     let mut s = vec![]; for f in fs { let r = f.visible(&mut s).rev().find_map(Some); if r.is_some() { return r; } } \
                     fs[0].base(&s).rev().find_map(Some) }\n\
                 fn clori_iter_gather(fs: &[CloriFrame]) -> Vec<&i32> { \
                     let mut s = vec![]; let mut o = vec![]; \
                     for f in fs { for it in f.visible(&mut s).rev() { o.push(it); } } \
                     for it in fs[0].base(&s).rev() { o.push(it); } o }\n\
                 trait CloriMark {}\n\
                 struct CloriWrap<T>(T);\n\
                 impl<T: CloriMark> CloriWrap<T> { fn pick(self) -> u8 { 0 } }\n\
                 trait CloriFallback { fn pick(self) -> bool; }\n\
                 impl<T> CloriFallback for &CloriWrap<T> { fn pick(self) -> bool { false } }\n\
                 struct CloriPair<A, B>(A, B);\n\
                 impl<T> CloriPair<T, T> { fn pick(self) -> u8 { 1 } }\n\
                 trait CloriPick { fn pick(self) -> bool; }\n\
                 impl<A, B> CloriPick for CloriPair<A, B> { fn pick(self) -> bool { true } }\n\
                 trait CloriRun<T> { fn run(v: T) -> u8; }\n\
                 trait CloriBuilder { type Item<T>: CloriRun<T>; fn make<T>(v: T) -> Self::Item<T>; }\n\
                 struct CloriFamily;\n\
                 struct CloriWrapper<T> { value: T }\n\
                 impl CloriBuilder for CloriFamily { type Item<T> = CloriWrapper<T>; fn make<T>(value: T) -> Self::Item<T> { Self::Item { value } } }\n\
                 impl<T> CloriRun<T> for CloriWrapper<T> { fn run(_: T) -> u8 { 17 } }\n\
                 fn clori_gat_call<B: CloriBuilder>() -> u8 { B::Item::<bool>::run(true) }\n\
                 const CLORI_ARR_N: usize = 7;\n\
                 type CloriReader<'a> = dyn FnMut(&mut [u8; CLORI_ARR_N]) -> usize + 'a;\n\
                 fn clori_call_reader(f: &mut CloriReader<'_>) -> usize { f(&mut [0; CLORI_ARR_N]) }\n\
                 fn clori_slice_len(buf: &mut [u8]) -> usize { buf.len() }\n\
                 #[repr(u8)] enum CloriLang { A = 3, B, C = 1 << 4 }\n\
                 struct CloriParser<const ID: u8>;\n\
                 trait CloriGrammar { const TAG: u8; }\n\
                 impl<const ID: u8> CloriParser<ID> where Self: CloriGrammar { fn ws(&mut self) -> u8 { Self::TAG } }\n\
                 macro_rules! clori_language { ($name:ident, $tag:literal) => { \
                     impl CloriGrammar for CloriParser<{CloriLang::$name as u8}> { const TAG: u8 = $tag; } \
                     impl CloriParser<{CloriLang::$name as u8}> { fn decl(&mut self) -> u8 { self.ws() } } }; }\n\
                 clori_language!(A, 11); clori_language!(B, 12); clori_language!(C, 13);\n\
                 trait CloriLeft<T> { type Output: CloriDim; }\n\
                 trait CloriRight<T> { type Output: CloriDim; }\n\
                 trait CloriDim: Sized + std::ops::Sub<Self, Output = Self> + CloriLeft<CloriD, Output = CloriD> + CloriRight<CloriD, Output = CloriD> + CloriRight<Self::Other, Output = Self> { type Other: CloriDim; }\n\
                 struct CloriD;\n\
                 impl CloriDim for CloriD { type Other = CloriD; }\n\
                 impl CloriLeft<CloriD> for CloriD { type Output = CloriD; }\n\
                 impl CloriRight<CloriD> for CloriD { type Output = CloriD; }\n\
                 impl std::ops::Sub for CloriD { type Output = CloriD; fn sub(self, _: CloriD) -> CloriD { self } }\n\
                 fn clori_at<T: CloriDim>(p: &std::ptr::NonNull<u8>) -> *mut u8 { unsafe { p.sub(0).as_ptr() } }\n\
                 struct CloriProjPair<S: Iterator, T = <S as Iterator>::Item>(S, T);\n\
                 type CloriDuo<T> = CloriProjPair<std::iter::Once<T>>;\n\
                 impl<S: Iterator> CloriProjPair<S> { fn make(s: S, t: S::Item) -> Self { CloriProjPair(s, t) } }\n\
                 fn clori_proj_get(x: f64) -> CloriDuo<f64> { CloriDuo::make(std::iter::once(x), x) }\n\
                 macro_rules! clori_builder { () => { clori_builder!(clori_inner); }; ($name:ident) => { fn $name() -> u8 { 42 } }; }\n\
                 macro_rules! clori_display { ($body:expr) => { fn clori_fmt() -> u8 { $body; clori_inner() } }; }\n\
                 clori_display!(clori_builder!());\n\
                 macro_rules! clori_choose_m { ($e:expr) => { 1u8 }; (tag: $e:expr) => { true }; }\n\
                 struct CloriStep { next: u8 }\n\
                 impl CloriStep { fn parse() -> CloriStep { CloriStep { next: 3 } } }\n\
                 macro_rules! clori_peel { () => { CloriStep }; (_ $($rest:tt)*) => { clori_peel!($($rest)*) }; }\n\
                 type CloriRules = clori_peel!(_ _ _ _ _ _ _ _ _);\n\
                 #[inline(never)] fn clori_probe(a: u64, b: u64, cond: bool) -> u64 { \
                     let dlog = Cell::new(1u64); \
                     let mut bx = Box::new(CloriOwned(&dlog, (a & 0xff) | 1)); \
                     *bx = bx.update(1); \
                     let mid_log = dlog.get(); \
                     assert_eq!(mid_log, 1); \
                     let v_bx = bx.1; drop(bx); \
                     let mut bx2 = Box::new(CloriOwned(&dlog, (b & 0xff) | 2)); \
                     if cond { *bx2 = bx2.update(3); } \
                     *bx2 = bx2.update(5).update(7); \
                     let v_bx2 = bx2.1; drop(bx2); \
                     let uw_bx = catch_unwind(AssertUnwindSafe(|| { \
                         let mut bx3 = Box::new(CloriOwned(&dlog, 41)); \
                         *bx3 = bx3.update(1); \
                         if cond { panic!(\"clori_bx\"); } \
                         bx3.1 \
                     })).unwrap_or(99); \
                     let sc_a = { const N: usize = 1; const BUF: [u8; N] = clori_make(); BUF.len() }; \
                     let sc_b = { const N: usize = 2; const BUF: [u8; N] = clori_make(); BUF.len() }; \
                     let sc_c = { const N: usize = 5; const BUF: [u8; N] = clori_make(); BUF.len() }; \
                     assert_eq!((sc_a, sc_b, sc_c), (1, 2, 5)); \
                     let w32 = clori_width::<u32>(); let wus = clori_width::<usize>(); \
                     assert_eq!(w32, 64); assert_eq!(wus, std::mem::size_of::<usize>()); \
                     clori_nonempty::<u8>(); clori_nonempty::<S24>(); \
                     let f_r = (*clori_probe_filter(&[3, 4]).unwrap_or(&0) as u64) ^ (clori_probe_filter(&[]).is_some() as u64); \
                     let (m1, m2) = (1u8, 2u8); \
                     let mem_r = (*clori_probe_members(&mut [None, Some(&m1), Some(&m2)]).unwrap_or(&0) as u64) ^ (clori_probe_members(&mut [Some(&m2)]).is_some() as u64); \
                     let st_r = (*clori_probe_store(&3, if cond { 0 } else { 2 }).unwrap_or(&9) as u64); \
                     let cxs = [CloriNode(4)]; let cy = CloriNode(9); \
                     let cb_r = (clori_cb_inline(&cxs[0], &cy, 0).unwrap().0 as u64) ^ ((clori_cb_saved(&cxs[0], &cy, 5).unwrap().0 as u64) << 4) ^ ((clori_cb_nested(&cxs, &cy, 0).unwrap().0 as u64) << 8); \
                     let fs = [CloriFrame(vec![1, 0, 2]), CloriFrame(vec![3])]; \
                     let it_r = (*clori_iter_last(&fs[0]).unwrap_or(&0) as u64) ^ ((*clori_iter_find(&fs).unwrap_or(&0) as u64) << 4) ^ ((clori_iter_gather(&fs).len() as u64) << 8); \
                     fn char() {} char(); let cid = |c: char| c; let ns_r = cid('z') as u64; \
                     let bnd_r: bool = CloriWrap::<u8>(1).pick(); \
                     let inf_r: bool = CloriPair(0u8, false).pick(); \
                     let gat_r = clori_gat_call::<CloriFamily>() as u64 ^ (CloriFamily::make(a & 15).value); \
                     let arr_r = clori_call_reader(&mut |buf| clori_slice_len(buf)) as u64; \
                     let ek_r = (CloriParser::<{CloriLang::A as u8}>.decl() as u64) ^ ((CloriParser::<4>.decl() as u64) << 8) ^ ((CloriParser::<{CloriLang::C as u8}>.decl() as u64) << 16); \
                     let rb0 = (a as u8) | 1; let rnn = std::ptr::NonNull::from(&rb0); \
                     let rcv_r = unsafe { *clori_at::<CloriD>(&rnn) } as u64; \
                     let prj_r = clori_proj_get((b & 15) as f64).1 as u64; \
                     let st_m: u64 = clori_fmt() as u64; \
                     let fr_b: bool = clori_choose_m!(tag: 3); \
                     let fr_1: u8 = clori_choose_m!('lbl: loop { break 'lbl; }); \
                     let fr_2: u8 = clori_choose_m!(|x: u8| x); \
                     let fr_3: u8 = clori_choose_m!(std::mem::size_of::<u8>()); \
                     let hdr_r: u64 = CloriRules::parse().next as u64; \
                     let mut nbuf = [0i64; 67]; \
                     for j in 0..67usize { nbuf[j] = ((a.wrapping_mul(j as u64 + 1) ^ b) as i64) >> 40; } \
                     let nlen = 1 + ((a as usize) % 67); \
                     let nu_fsum: i64 = nbuf[..nlen].iter().copied().filter(|&x| (x & 3) != 0).sum(); \
                     let thresh = ((b as i64) >> 42); \
                     let mut nu_cacc = 0i64; \
                     for &x in &nbuf[..nlen] { if x > thresh { nu_cacc = nu_cacc.wrapping_add(x); } } \
                     let nu_has = nbuf[..nlen].contains(&nbuf[nlen / 2]) as u64; \
                     let nu_enum = nu_value_enum_probe(a, b, cond); \
                     let ftlc_r = ftlc_probe(a, b, cond); \
                     dlog.get() ^ v_bx ^ v_bx2 ^ uw_bx ^ (w32 as u64) ^ (wus as u64) ^ f_r ^ mem_r ^ st_r ^ cb_r ^ it_r ^ ns_r ^ (bnd_r as u64) ^ ((inf_r as u64) << 1) ^ gat_r ^ arr_r ^ ek_r ^ rcv_r ^ prj_r ^ st_m ^ (fr_b as u64) ^ (fr_1 as u64) ^ (fr_2 as u64) ^ (fr_3 as u64) ^ hdr_r ^ (nu_fsum as u64) ^ (nu_cacc as u64) ^ nu_has ^ nu_enum ^ ftlc_r }",
            ),
        });
        // Wave 118: 48-byte Nushell Value enum + filter/map/sum/collect + Box reassignment + dyn FnMut(&mut [u8; 16]) + ARM64 crc32/udot asm.
        self.items.push(Item {
            name: "nu_value_enum_probe".into(),
            node: fixed(
                "enum NuVal { Int(i64, [u64; 4]), Float(f64, [u64; 4]), Bool(bool, [u64; 4]), Str(String), Pair(Box<(i64, i64)>, [u64; 3]) }\n\
                 #[inline(never)] fn nu_val_update(v: NuVal, k: u64) -> NuVal { \
                     match v { \
                         NuVal::Int(x, meta) => NuVal::Int(x.wrapping_add((k & 0xff) as i64), meta), \
                         NuVal::Str(mut s) => { s.push_str(\"_ok\"); NuVal::Str(s) } \
                         NuVal::Pair(mut p, meta) => { p.0 = p.0.wrapping_add(1); NuVal::Pair(p, meta) } \
                         other => other, } }\n\
                 const NU_FN_N: usize = 16;\n\
                 type NuBufFn<'a> = dyn FnMut(&mut [u8; NU_FN_N]) -> u64 + 'a;\n\
                 fn nu_call_buf(f: &mut NuBufFn<'_>, seed: u8) -> u64 { let mut buf = [seed; NU_FN_N]; f(&mut buf) }\n\
                 fn nu_slice_hash(buf: &mut [u8]) -> u64 { let mut h = 0u64; for (i, b) in buf.iter_mut().enumerate() { *b = b.wrapping_add(i as u8); h = h.wrapping_mul(31).wrapping_add(*b as u64); } h }\n\
                 #[cfg(target_arch = \"aarch64\")] fn nu_sw_crc32(mut crc: u32, mut v: u64, nbytes: u32, poly: u32) -> u32 { \
                     for _ in 0..nbytes { crc ^= (v & 0xff) as u32; v >>= 8; for _ in 0..8 { crc = if (crc & 1) != 0 { (crc >> 1) ^ poly } else { crc >> 1 }; } } crc }\n\
                 #[inline(never)] fn nu_value_enum_probe(a: u64, b: u64, cond: bool) -> u64 { \
                     assert_eq!(std::mem::size_of::<NuVal>(), 48); \
                     let n = 1 + ((a as usize) & 63); \
                     let mut vals: Vec<NuVal> = Vec::with_capacity(n); \
                     for j in 0..n { \
                         let k = a.wrapping_mul((j as u64) + 1) ^ b; \
                         let v = match j % 5 { \
                             0 => NuVal::Int(((k as i64) >> 40), [k, j as u64, 0, 1]), \
                             1 => NuVal::Float(((k & 255) as f64) * 0.5, [k, 2, 3, 4]), \
                             2 => NuVal::Bool((k & 1) != 0, [k, 5, 6, 7]), \
                             3 => NuVal::Str(String::from(if (k & 2) != 0 { \"nu_a\" } else { \"nu_bb\" })), \
                             _ => NuVal::Pair(Box::new((((k as i64) >> 44), ((b as i64) >> 44))), [k, 8, 9]), \
                         }; \
                         vals.push(v); \
                     } \
                     let thresh = (b as i64) >> 42; \
                     let fsum: i64 = vals.iter().filter(|v| matches!(v, NuVal::Int(x, _) if *x > thresh)) \
                         .map(|v| if let NuVal::Int(x, _) = v { *x } else { 0 }).sum(); \
                     let col: Vec<i64> = vals.iter().filter_map(|v| match v { \
                         NuVal::Int(x, _) if (*x & 1) == 0 => Some(*x), \
                         NuVal::Pair(p, _) => Some(p.0.wrapping_add(p.1)), \
                         NuVal::Str(s) => Some(s.len() as i64), \
                         _ => None, }).collect(); \
                     let col_sum: i64 = col.iter().copied().fold(0i64, |acc, x| acc.wrapping_add(x)); \
                     let mut bv = Box::new(if cond { NuVal::Str(String::from(\"box_nu\")) } else { NuVal::Pair(Box::new((a as i64, b as i64)), [1, 2, 3]) }); \
                     *bv = nu_val_update(*bv, a); \
                     let bv_h: u64 = match &*bv { NuVal::Str(s) => s.len() as u64, NuVal::Pair(p, _) => (p.0 ^ p.1) as u64, NuVal::Int(x, _) => *x as u64, _ => 7 }; \
                     drop(bv); \
                     let fn_h = nu_call_buf(&mut |buf| nu_slice_hash(buf), a as u8); \
                     #[cfg(target_arch = \"aarch64\")] { \
                         let st = (a as u32) ^ 0x1234_5678; let dt = b ^ 0xfedc_ba98_7654_3210; \
                         let mut c_b: u32; let mut c_cx: u32; \
                         unsafe { \
                             core::arch::asm!(\"crc32b {0:w}, {1:w}, {2:w}\", out(reg) c_b, in(reg) st, in(reg) dt); \
                             core::arch::asm!(\"crc32cx {0:w}, {1:w}, {2:x}\", out(reg) c_cx, in(reg) st, in(reg) dt); \
                             let va = core::arch::aarch64::vdupq_n_u8((a & 255) as u8); \
                             let vb = core::arch::aarch64::vdupq_n_u8(3); \
                             let vacc = core::arch::aarch64::vdupq_n_u32(7); \
                             let vdots: core::arch::aarch64::uint32x4_t; \
                             core::arch::asm!(\"udot {d:v}.4s, {a:v}.16b, {b:v}.16b\", d = inlateout(vreg) vacc => vdots, a = in(vreg) va, b = in(vreg) vb); \
                             assert_eq!(core::arch::aarch64::vmaxvq_u32(vdots), 7u32 + 4u32 * 3u32 * ((a & 255) as u32)); \
                         } \
                         assert_eq!(c_b, nu_sw_crc32(st, dt, 1, 0xedb8_8320)); \
                         assert_eq!(c_cx, nu_sw_crc32(st, dt, 8, 0x82f6_3b78)); \
                     } \
                     (fsum as u64) ^ (col_sum as u64) ^ (col.len() as u64) ^ bv_h ^ fn_h }",
            ),
        });
        // Wave 119: FTLC Wave 120 adversarial torture (Safe-ICF tail-thunks & distinct fn-ptr identity,
        // 40B/48B/64B internal reg-return vs extern "C" ABI, mixed nounwind/unwind chains,
        // SLP straight-line 4/8-lane scalar ALU + overlapping alias negative control + NaN/-0.0,
        // and const-pool suffix tail-merging + fn-ptr table compression).
        self.items.push(Item {
            name: "ftlc_probe".into(),
            node: fixed(
                "#[derive(Clone, Copy, PartialEq, Debug)] #[repr(C)] struct S40(u64, u64, u64, u64, u64);\n\
                 #[derive(Clone, Copy, PartialEq, Debug)] #[repr(C)] struct S48(u64, u64, u64, u64, u64, u64);\n\
                 #[derive(Clone, Copy, PartialEq, Debug)] #[repr(C)] struct S64(u64, u64, u64, u64, u64, u64, u64, u64);\n\
                 #[inline(never)] fn ftlc_icf_body<T>(x: u64, pan: bool, log: &Cell<u64>) -> u64 { \
                     let _g = G(log, 7); \
                     let mut v = x.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x55aa; \
                     v = v.rotate_left(11).wrapping_add(3); \
                     if pan && (x & 3) == 2 { panic!(\"icf\"); } \
                     v ^ (v >> 17) }\n\
                 #[inline(never)] fn ftlc_rec_icf<T>(n: u32, acc: u64) -> u64 { \
                     if n == 0 { acc } else { ftlc_rec_icf::<T>(n - 1, acc.wrapping_mul(3).wrapping_add(n as u64)) } }\n\
                 #[inline(never)] fn ftlc_ret_s40(a: u64, b: u64) -> S40 { S40(a, b, a ^ b, a.wrapping_add(b), a.rotate_left(5)) }\n\
                 #[inline(never)] fn ftlc_ret_s48(s: S48, k: u64) -> S48 { S48(s.0 ^ k, s.1.wrapping_add(k), s.2 ^ s.5, s.3.wrapping_sub(s.0), s.4.rotate_left(3), s.5 ^ 0xaa) }\n\
                 #[inline(never)] fn ftlc_ret_s64(a: u64, b: u64) -> S64 { S64(a, b, a ^ 1, b ^ 2, a.wrapping_add(3), b.wrapping_add(4), a ^ b, !a) }\n\
                 #[inline(never)] extern \"C\" fn ftlc_extc_s48(s: S48, k: u64) -> S48 { S48(s.0.wrapping_add(k), s.1 ^ k, s.2, s.3, s.4, s.5.wrapping_add(1)) }\n\
                 #[inline(never)] fn ftlc_ret_res48(s: S48, ok: bool) -> Result<S48, u64> { if ok { Ok(ftlc_ret_s48(s, 9)) } else { Err(s.0 ^ s.5) } }\n\
                 #[inline(never)] fn ftlc_ret_drop48(a: u64) -> (String, Vec<u64>) { (String::from(\"ftlc48\"), vec![a, a ^ 1, a.wrapping_add(2)]) }\n\
                 #[inline(never)] fn ftlc_tbl0(x: u64) -> u64 { x.wrapping_add(11) }\n\
                 #[inline(never)] fn ftlc_tbl1(x: u64) -> u64 { x.wrapping_mul(3) ^ 7 }\n\
                 #[inline(never)] fn ftlc_tbl2(x: u64) -> u64 { x.rotate_left(7) ^ 0x55 }\n\
                 #[inline(never)] fn ftlc_tbl3(x: u64) -> u64 { !x.wrapping_add(19) }\n\
                 static FTLC_FNS: [fn(u64) -> u64; 4] = [ftlc_tbl0, ftlc_tbl1, ftlc_tbl2, ftlc_tbl3];\n\
                 enum FtlcMultiNiche { Heap(Vec<u8>), Inline(u64, u64) }\n\
                 enum FtlcTailPad { A(u64, u32), B(u64, u16), C(u32) }\n\
                 #[inline(never)] fn ftlc_probe(a: u64, b: u64, cond: bool) -> u64 { \
                     let ilog = Cell::new(1u64); \
                     let fa: fn(u64, bool, &Cell<u64>) -> u64 = bb(ftlc_icf_body::<u64>); \
                     let fb: fn(u64, bool, &Cell<u64>) -> u64 = bb(ftlc_icf_body::<usize>); \
                     let ia = catch_unwind(AssertUnwindSafe(|| fa(a, cond, &ilog))).unwrap_or(0x111); \
                     let ib = catch_unwind(AssertUnwindSafe(|| fb(a, cond, &ilog))).unwrap_or(0x111); \
                     assert_eq!(ia, ib); \
                     let ir = ftlc_rec_icf::<u32>(5, a) ^ ftlc_rec_icf::<i32>(5, a); \
                     assert_eq!(ir, 0); \
                     let s40 = ftlc_ret_s40(a, b); \
                     let s48_in = S48(a, b, a ^ 1, b ^ 2, a.wrapping_add(b), a ^ b); \
                     let s48_int = ftlc_ret_s48(s48_in, b); \
                     let s48_c = ftlc_extc_s48(s48_in, b); \
                     let fp48: fn(S48, u64) -> S48 = bb(ftlc_ret_s48); \
                     assert_eq!(fp48(s48_in, b), s48_int); \
                     let s64 = ftlc_ret_s64(a, b); \
                     let r48 = match ftlc_ret_res48(s48_in, cond) { Ok(v) => v.0 ^ v.4, Err(e) => e }; \
                     let (ds, dv) = ftlc_ret_drop48(a); \
                     let drop48_h = (ds.len() as u64) ^ dv[0] ^ dv[2]; \
                     let mut slp_f32 = [((a & 15) as f32) - 8.0, -0.0f32, f32::NAN, ((b & 15) as f32) + 0.5]; \
                     let slp_fb = [1.5f32, 0.0f32, 2.0f32, -3.5f32]; \
                     let slp_fo = [slp_f32[0] + slp_fb[0], slp_f32[1] + slp_fb[1], slp_f32[2] * slp_fb[2], slp_f32[3] - slp_fb[3]]; \
                     slp_f32[0] = slp_fo[3]; slp_f32[1] = slp_fo[2]; slp_f32[2] = slp_fo[1]; slp_f32[3] = slp_fo[0]; \
                     let slp_fh = (nf32(slp_f32[0]).to_bits() as u64) ^ ((nf32(slp_f32[1]).to_bits() as u64) << 1) ^ ((nf32(slp_f32[2]).to_bits() as u64) << 2) ^ (nf32(slp_f32[3]).to_bits() as u64); \
                     let mut ov = [a as i32, (a >> 16) as i32, b as i32, (b >> 16) as i32, (a ^ b) as i32, 7i32]; \
                     ov[1] = ov[0].wrapping_add(3); ov[2] = ov[1].wrapping_add(3); ov[3] = ov[2].wrapping_add(3); ov[4] = ov[3].wrapping_add(3); \
                     let slp_i = [a as i32, b as i32, (a ^ b) as i32, a.wrapping_add(b) as i32]; \
                     let slp_j = [3i32, 5, 7, 11]; \
                     let mut slp_io = [0i32; 4]; \
                     slp_io[0] = slp_i[0].wrapping_add(slp_j[0]) ^ 1; slp_io[1] = slp_i[1].wrapping_add(slp_j[1]) ^ 2; \
                     slp_io[2] = slp_i[2].wrapping_add(slp_j[2]) ^ 3; slp_io[3] = slp_i[3].wrapping_add(slp_j[3]) ^ 4; \
                     let ov_h = (ov[1] as u64) ^ ((ov[2] as u64) << 8) ^ ((ov[3] as u64) << 16) ^ ((ov[4] as u64) << 24) ^ (slp_io[0] as u64) ^ ((slp_io[3] as u64) << 32); \
                     let s_a = \"concorde_ftlc_tail_merge\"; let s_b = \"ftlc_tail_merge\"; let s_c = \"tail_merge\"; let s_d = \"merge\"; let s_e = \"merge\\0\"; \
                     assert!(s_a.ends_with(s_b) && s_b.ends_with(s_c) && s_c.ends_with(s_d) && s_d != s_e); \
                     let fn_h = FTLC_FNS[(a as usize) & 3](b) ^ FTLC_FNS[(b as usize) & 3](a); \
                     let mn = if cond { FtlcMultiNiche::Heap(vec![a as u8, b as u8, (a ^ b) as u8]) } else { FtlcMultiNiche::Inline(a, b) }; \
                     let mn_h = match mn { FtlcMultiNiche::Heap(v) => (v.len() as u64) ^ (v[2] as u64), FtlcMultiNiche::Inline(x, y) => x ^ y }; \
                     let tp = match a % 3 { 0 => FtlcTailPad::A(a, b as u32), 1 => FtlcTailPad::B(b, a as u16), _ => FtlcTailPad::C((a ^ b) as u32) }; \
                     let tp_h = match tp { FtlcTailPad::A(x, y) => x ^ (y as u64), FtlcTailPad::B(x, y) => x.wrapping_add(y as u64), FtlcTailPad::C(z) => z as u64 }; \
                     ilog.get() ^ ia ^ s40.0 ^ s40.4 ^ s48_int.1 ^ s48_int.5 ^ s48_c.0 ^ s48_c.5 ^ s64.0 ^ s64.7 ^ r48 ^ drop48_h ^ slp_fh ^ ov_h ^ (s_a.len() as u64) ^ (s_e.len() as u64) ^ fn_h ^ mn_h ^ tp_h }",
            ),
        });
        // Wave 117: float_math_edge + enum_drop_unwind + packed_unaligned_ref torture probe.
        self.items.push(Item {
            name: "math_drop_pack_probe".into(),
            node: fixed(
                "enum DropEnum<'a> { Boxed(Box<G<'a>>, u64), VecG(Vec<G<'a>>), Opt(Option<G<'a>>, G<'a>), Plain(u64) }\n\
                 struct DropPair<'a> { e: DropEnum<'a>, tail: G<'a> }\n\
                 #[repr(packed)] #[derive(Clone, Copy)] struct PackA { tag: u8, v64: u64, v32: u32, tail: u16 }\n\
                 #[repr(packed(2))] #[derive(Clone, Copy)] struct PackB { a: u16, b: u64, c: [u8; 5] }\n\
                 #[inline(never)] fn pack_roundtrip(mut p: PackA, k: u64) -> PackA { \
                     let v = { p.v64 }; let w = { p.v32 }; \
                     p.v64 = v.wrapping_add(k ^ (w as u64)); p.tail = p.tail.wrapping_add(p.tag as u16); p }\n\
                 #[inline(never)] fn math_drop_pack_probe(a: u64, b: u64, cond: bool) -> u64 { \
                     let mut mh = 0u64; \
                     for &x in &[-27.0_f64, 27.0, -8.0, -0.0, 0.0, 1e-300, 1e300, f64::INFINITY, f64::NAN] { \
                         let r = bb(x).cbrt(); \
                         mh = mh.wrapping_mul(31).wrapping_add(nf64(r).to_bits()); \
                     } \
                     for &x in &[-27.0_f32, -8.0, -0.0, 0.0, 1e-30, 1e30, f32::NAN] { \
                         mh = mh.wrapping_mul(31).wrapping_add(nf32(bb(x).cbrt()).to_bits() as u64); \
                     } \
                     let pf = nf64(bb(-2.0_f64).powf(bb(3.0))).to_bits() ^ nf64(bb(1.0_f64).powf(bb(f64::NAN))).to_bits(); \
                     let pi = nf64(bb(2.0_f64).powi(bb(-3))).to_bits() ^ nf64(bb(-1.0_f64).powi(bb(i32::MIN))).to_bits() ^ nf64(bb(0.5_f64).powi(bb(i32::MIN))).to_bits(); \
                     let hy = nf64(bb(1e200_f64).hypot(bb(1e200))).to_bits() ^ nf64(bb(1e-200_f64).hypot(bb(1e-200))).to_bits() ^ nf64(bb(f64::INFINITY).hypot(bb(f64::NAN))).to_bits(); \
                     let eu = nf64(bb(-7.5_f64).div_euclid(bb(2.0))).to_bits() ^ nf64(bb(-7.5_f64).rem_euclid(bb(2.0))).to_bits() ^ nf64(bb(7.5_f64).rem_euclid(bb(-2.0))).to_bits(); \
                     for &x in &[-2.5_f64, -1.5, -0.5, -0.0, 0.5, 1.5, 2.5, 4503599627370495.5] { \
                         let r = bb(x).round_ties_even(); \
                         mh = mh.wrapping_mul(31).wrapping_add(nf64(r).to_bits() ^ nf64(bb(x).round()).to_bits() ^ nf64(bb(x).floor()).to_bits() ^ nf64(bb(x).ceil()).to_bits() ^ nf64(bb(x).trunc()).to_bits()); \
                     } \
                     let fma64 = bb(1.0_f64 + f64::EPSILON).mul_add(bb(1.0_f64 - f64::EPSILON), bb(-1.0_f64)).to_bits(); \
                     let fma32 = bb(1.0_f32 + f32::EPSILON).mul_add(bb(1.0_f32 - f32::EPSILON), bb(-1.0_f32)).to_bits() as u64; \
                     let ie = (bb(-7i64).div_euclid(bb(4)) as u64) ^ (bb(-7i64).rem_euclid(bb(4)) as u64) ^ (bb(i64::MIN).div_euclid(bb(3)) as u64) ^ (bb(i64::MIN).rem_euclid(bb(3)) as u64); \
                     let dlog = Cell::new(1u64); \
                     let uw_r = catch_unwind(AssertUnwindSafe(|| { \
                         let mut dp = DropPair { e: DropEnum::Boxed(Box::new(G(&dlog, 11)), a), tail: G(&dlog, 99) }; \
                         for step in 0..4u64 { \
                             dp.e = match (a.wrapping_add(step)) & 3 { \
                                 0 => DropEnum::Boxed(Box::new(G(&dlog, 20 + step)), b ^ step), \
                                 1 => DropEnum::VecG(vec![G(&dlog, 30 + step), G(&dlog, 40 + step)]), \
                                 2 => DropEnum::Opt(if cond { Some(G(&dlog, 50 + step)) } else { None }, G(&dlog, 60 + step)), \
                                 _ => DropEnum::Plain(a ^ b ^ step), \
                             }; \
                             if cond && step == 2 { panic!(\"edrop\"); } \
                         } \
                         match &dp.e { DropEnum::Boxed(_, v) | DropEnum::Plain(v) => *v, DropEnum::VecG(v) => v.len() as u64, DropEnum::Opt(o, _) => o.is_some() as u64 } \
                     })).unwrap_or(0xdead); \
                     let mut parr = [PackA { tag: 1, v64: a, v32: b as u32, tail: 7 }; 5]; \
                     for j in 0..5usize { \
                         parr[j] = PackA { tag: (j as u8).wrapping_add(a as u8), v64: a.wrapping_mul(j as u64 + 1) ^ b, v32: (b >> (j * 5)) as u32, tail: (j as u16) * 13 }; \
                         parr[j] = pack_roundtrip(parr[j], b ^ (j as u64)); \
                     } \
                     let mut psum = 0u64; \
                     for j in 0..5usize { \
                         let u64v = unsafe { std::ptr::addr_of!(parr[j].v64).read_unaligned() }; \
                         let u32v = unsafe { std::ptr::addr_of!(parr[j].v32).read_unaligned() }; \
                         unsafe { std::ptr::addr_of_mut!(parr[j].v64).write_unaligned(u64v ^ (u32v as u64)) }; \
                         let nv = unsafe { std::ptr::addr_of!(parr[j].v64).read_unaligned() }; \
                         psum = psum.wrapping_add(nv ^ ({ parr[j].tail } as u64)); \
                     } \
                     let pb = PackB { a: a as u16, b: a ^ b, c: [1, 2, 3, 4, (b as u8)] }; \
                     let pb_v = unsafe { std::ptr::addr_of!(pb.b).read_unaligned() } ^ ({ pb.a } as u64) ^ (pb.c[4] as u64); \
                     mh ^ pf ^ pi ^ hy ^ eu ^ fma64 ^ fma32 ^ ie ^ dlog.get() ^ uw_r ^ psum ^ pb_v }",
            ),
        });
    }

    fn helper(&mut self) {
        let args: Vec<T> = (0..1 + self.r.below(3)).map(|_| self.any()).collect();
        let ret = self.any();
        let name = format!("h{}", self.helpers.len());
        self.vars.clear();
        let mut params = vec![];
        for (i, &t) in args.iter().enumerate() {
            let p = format!("p{i}");
            params.push(format!("mut {p}: {}", t.name()));
            self.push(&p, V::S(t, true));
        }
        self.left = 4;
        self.loops = vec![false];
        self.ret = Some(Ret::S(ret));
        let hint = self.r.pick(&["", "#[inline(never)]\n", "#[inline]\n", "#[inline(always)]\n"]);
        let n = self.r.below(4);
        // (Inside a loop of its caller, its own loops would multiply.)
        self.loops = vec![false, false];
        let mut b: Vec<Node> = self.stmts(n).into_iter().filter(|s| !s.text().contains("break;")).collect();
        self.loops.clear();
        let x = self.ex(ret, 3);
        if self.r.chance(30) && args[0].int() {
            // Recursion that ends: the first argument shrinks.
            let again: Vec<Node> = args.iter().skip(1).map(|&t| self.ex(t, 1)).collect();
            let call = format!("{name}(less{})", ", @".repeat(again.len()));
            let y = e(ret, &call, again);
            b.insert(0, Node::new(Kind::Fixed, "let less = p0 / 3;\n", []));
            b.push(Node::new(Kind::Fixed, "if less != 0 { let r = @; return bb(r); }\n", [y]));
        }
        b.push(Node::new(Kind::Fixed, "@\n", [x]));
        let head = format!("{hint}fn {name}({}) -> {} @", params.join(", "), ret.name());
        self.items.push(Item { name: name.clone(), node: Node::new(Kind::Fixed, &head, [Node::block(b)]) });
        self.helpers.push(Helper { name, args, ret });
        self.vars.clear();
    }

    fn result(&mut self) -> Node {
        let f = |t: &str, parts: Vec<Node>| Node::new(Kind::Fixed, t, parts);
        match self.ret.clone().expect("in a function") {
            Ret::S(t) => self.ex(t, 2),
            Ret::Opt(t) => {
                let (c, x) = (self.ex(T::Bool, 1), self.ex(t, 2));
                f("(if @ { Some(@) } else { None })", vec![c, x])
            }
            Ret::Pair(t, u) => {
                let p = vec![self.ex(t, 2), self.ex(u, 2)];
                f("(@, @)", p)
            }
            Ret::Res(t, u) => {
                let p = vec![self.ex(T::Bool, 1), self.ex(t, 2), self.ex(u, 2)];
                f("(if @ { Ok(@) } else { Err(@) })", p)
            }
            Ret::Struct(k) => match self.one(|v| matches!(v, V::Struct(i, _) if *i == k)) {
                Some(v) => f(&format!("{}.clone()", v.name), vec![]),
                None => {
                    let name = self.structs[k].name.clone();
                    let (mut text, mut parts) = (format!("({name} {{ "), vec![]);
                    for (i, (t, len)) in self.structs[k].fields.clone().into_iter().enumerate() {
                        text.push_str(&if len == 0 { format!("f{i}: @, ") } else { format!("f{i}: [@; {len}], ") });
                        parts.push(self.ex(t, 1));
                    }
                    f(&format!("{text}}})"), parts)
                }
            },
            Ret::Arr(t, n) => {
                let p = (0..n).map(|_| self.ex(t, 1)).collect();
                f(&format!("[{}]", vec!["@"; n].join(", ")), p)
            }
            Ret::Unit => f("()", vec![]),
        }
    }

    /// Function `i` and `t{i}`, which calls it with arguments from a seed and prints everything it can change.
    fn function(&mut self, i: usize) {
        self.vars.clear();
        self.inside.clear();
        let (mut params, mut args, mut make, mut print) = (vec![], vec![], String::new(), String::new());
        let main = self.elem();
        let slices = 1 + self.r.below(3);
        for k in 0..slices {
            let t = if self.r.chance(65) { main } else { self.elem() };
            let (p, n) = (format!("s{k}"), t.name());
            let write = k == 0 || self.r.chance(35);
            let off = self.r.below(4);
            make.push_str(&format!("let mut {p}: Vec<{n}> = r.vec(); let o{k} = {off}.min({p}.len());\n"));
            print.push_str(&format!("put(\"{p}\", &{p});\n"));
            if write {
                params.push(format!("{p}: &mut [{n}]"));
                args.push(format!("&mut {p}[o{k}..]"));
            } else {
                params.push(format!("{p}: &[{n}]"));
                args.push(format!("&{p}[o{k}..]"));
            }
            self.push(&p, V::Slice(t, write));
        }
        if self.r.chance(25) {
            // Two views of the same cells.
            let (t, k1, k2) = (self.elem(), self.r.below(3), self.r.below(3));
            let n = t.name();
            make.push_str(&format!(
                "let mut cs: Vec<{n}> = r.vec(); let (oc, od) = ({k1}.min(cs.len()), {k2}.min(cs.len()));\n\
                 let cells = Cell::from_mut(&mut cs[..]).as_slice_of_cells();\n"
            ));
            print.push_str("put(\"cs\", &cs);\n");
            for (p, o) in [("c0", "oc"), ("c1", "od")] {
                params.push(format!("{p}: &[Cell<{n}>]"));
                args.push(format!("&cells[{o}..]"));
                self.push(p, V::Cells(t));
            }
        }
        for k in 0..self.r.below(4) {
            let t = self.any();
            let (p, n) = (format!("p{k}"), t.name());
            params.push(format!("mut {p}: {n}"));
            if self.r.chance(20) {
                args.push(Self::literal(&mut self.r, t));
            } else {
                make.push_str(&format!("let {p}: {n} = Arb::arb(&mut r);\n"));
                args.push(p.clone());
            }
            self.push(&p, V::S(t, true));
        }
        if self.r.chance(40) {
            let k = self.r.below(self.structs.len());
            let n = self.structs[k].name.clone();
            make.push_str(&format!("let mut st: {n} = Arb::arb(&mut r);\n"));
            match self.r.below(3) {
                0 => {
                    params.push(format!("mut st: {n}"));
                    args.push("st".into());
                }
                1 => {
                    params.push(format!("st: &mut {n}"));
                    args.push("&mut st".into());
                }
                _ => {
                    params.push(format!("st: &{n}"));
                    args.push("&st".into());
                }
            }
            self.push("st", V::Struct(k, !args.last().is_some_and(|a| a == "&st")));
            print.push_str("put(\"st\", &st);\n");
        }
        if self.r.chance(35) {
            let k = self.r.below(self.enums.len());
            let n = self.enums[k].name.clone();
            make.push_str(&format!("let en: {n} = Arb::arb(&mut r);\n"));
            params.push(format!("en: {n}"));
            args.push("en".into());
            self.push("en", V::Enum(k));
        }
        if self.r.chance(25) {
            let t = self.r.pick(&[T::U8, T::I32, T::U64, T::F64, T::U128]);
            let n = t.name();
            make.push_str(&format!(
                "let (u0, u1) = (UnsafeCell::new(<{n} as Arb>::arb(&mut r)), UnsafeCell::new(<{n} as Arb>::arb(&mut r)));\n\
                 let ur = if r.next() & 8 != 0 {{ &u0 }} else {{ &u1 }};\n"
            ));
            for (p, a) in [("u0", "&u0"), ("u1", "ur")] {
                params.push(format!("{p}: &UnsafeCell<{n}>"));
                args.push(a.into());
                self.push(p, V::Raw(t));
            }
            print.push_str("put(\"u\", &(u0.into_inner(), u1.into_inner()));\n");
        }
        let traits: Vec<String> =
            self.items.iter().filter_map(|i| i.name.strip_prefix("Tr").map(String::from)).collect();
        if self.r.chance(25) {
            let n = traits[self.r.below(traits.len())].clone();
            let t = *INTS.iter().find(|t| t.name() == n).expect("an integer");
            make.push_str(&format!("let dy = mk{n}(&mut r);\n"));
            params.push(format!("dy: &dyn Tr{n}"));
            args.push("&*dy".into());
            self.push("dy", V::Dyn(t));
        }
        if self.r.chance(30) {
            make.push_str("let log = Cell::new(1u64);\n");
            params.push("log: &Cell<u64>".into());
            args.push("&log".into());
            self.push("log", V::Log);
            print.push_str("put(\"log\", &log.get());\n");
        }
        let ret = match self.r.below(12) {
            0 => Ret::Opt(self.any()),
            1 => Ret::Pair(self.any(), self.any()),
            2 => Ret::Res(self.any(), self.any()),
            3 => Ret::Struct(self.r.below(self.structs.len())),
            4 => Ret::Arr(self.any(), 1 + self.r.below(5)),
            5 | 6 => Ret::Unit,
            _ => Ret::S(self.any()),
        };
        let ty = match &ret {
            Ret::S(t) => t.name().into(),
            Ret::Opt(t) => format!("Option<{}>", t.name()),
            Ret::Pair(t, u) => format!("({}, {})", t.name(), u.name()),
            Ret::Res(t, u) => format!("Result<{}, {}>", t.name(), u.name()),
            Ret::Struct(k) => self.structs[*k].name.clone(),
            Ret::Arr(t, n) => format!("[{}; {n}]", t.name()),
            Ret::Unit => "()".into(),
        };
        self.ret = Some(ret);
        self.left = 5 + self.r.below(22);
        let mut b = vec![];
        // Entry shrink-wrap fast-path early return guards (before heavy calls/loops).
        if self.r.chance(30) {
            let guards = 1 + self.r.below(2);
            for _ in 0..guards {
                let c = self.ex(T::Bool, 1);
                let x = self.result();
                b.push(st("if @ { return @; }", [c, x]));
            }
        }
        for _ in 0..self.r.below(3) {
            b.push(self.let_scalar());
        }
        if self.r.chance(20) {
            let (t, n) = (self.elem(), 1 + self.r.below(20));
            let x = self.ex(t, 1);
            b.push(st(&format!("let mut arr = [@; {n}]; let arr = &mut arr[..];"), [x]));
            self.push("arr", V::Slice(t, true));
        }
        while self.left > 0 {
            b.extend(self.stmts(3));
        }
        let x = self.result();
        b.push(Node::new(Kind::Fixed, "@\n", [x]));
        let hint = self.r.pick(&["#[inline(never)]\n", "#[inline(never)]\n", "", "#[inline(always)]\n"]);
        let name = format!("f{i}");
        let head = format!("{hint}fn {name}({}) -> {ty} @", params.join(", "));
        self.items.push(Item { name: name.clone(), node: Node::new(Kind::Fixed, &head, [Node::block(b)]) });
        let seed = self.r.next() >> 16;
        let test = format!(
            "fn t{i}(k: u64) {{\nlet mut r = R({seed}u64.wrapping_add(k << 40));\n{make}\
             call(&format!(\"{name}.{{k}}\"), || {name}({}));\n{print}}}",
            args.join(", ")
        );
        self.items.push(Item { name: format!("t{i}"), node: fixed(&test) });
        self.ret = None;
        self.vars.clear();
    }
}
