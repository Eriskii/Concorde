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
                63..=78 if deep < 2 => Some(self.a_loop()),
                79..=82 if deep < 2 => self.library(),
                83..=86 => self.special(),
                87..=90 if deep < 2 => self.raw(),
                91 | 92 if deep > 0 => {
                    let c = self.ex(T::Bool, 2);
                    let word = if self.loops[deep - 1] && self.r.chance(50) { "continue" } else { "break" };
                    Some(st(&format!("if @ {{ {word}; }}"), [c]))
                }
                93 if self.ret.is_some() => {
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
        Some(match self.r.below(12) {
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
            _ => {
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
        let (k1, k2) = (self.r.below(9), self.r.below(9));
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
        Some(match self.r.below(6) {
            // One buffer, two pointers into it a few elements apart.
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
            // Its bytes, read as another type at any alignment.
            2 | 3 if t != T::Bool => {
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
            4 if t.int() => {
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
