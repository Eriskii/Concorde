#!/usr/bin/env python3
"""gen.py: random, deterministic, well-typed, terminating Rust programs for differential testing (rustc 1.99.1 against
Concorde; `fuzz.py` drives it).

usage: gen.py SEED [--profile all|safe] [--edition 2021|2024]   (prints the program)

A program is a seeded random walk over a small model of the language: user structs and enums (some with printing
`Drop` impls), a trait `Tr` with `&self`, `&mut self` and `self: Box<Self>` methods, and functions whose bodies are
statements over typed variables. The model tracks what rustc's borrow checker needs to accept the program: which
places are moved (whole or partly, also conditionally: a maybe-moved place counts as moved), which are borrowed for
the rest of the statement, which variables a loop or a closure may not move, and which places a closure captures by
value (edition 2021's precise captures: truncated at the first deref and at a field of a `Drop` type). Borrows never
outlive a statement except in blocks made for them (a reference, a raw pointer, a closure), where the borrowed
variable is locked. The program prints its state (`{:?}` of places) and every drop, so a wrong move, drop or layout
shows in stdout. Where the generator is unsure rustc accepts something, rustc decides: `fuzz.py` discards programs
rustc rejects.

The areas aimed at are those where Concorde's miscompiles were (docs/LOWER.md, "mc1"): moves and partial moves
(fields, boxes, method receivers, struct update syntax, closure captures, patterns), drops and their order, coercions
(unsizing to slices and `dyn`, deref coercions of generic arguments decided by the expected type, reborrows, raw
pointers, `NonNull`, fn items and closures to fn pointers), generic functions whose parameters the checker infers
(`Default::default()`, `Clone::clone`, `mem::take/replace/swap`, `Into/From`, iterator chains, `collect`), nested
aggregates, `match` with bindings and guards, `?` and early returns, and panics caught with `catch_unwind`.

Python's `random.Random(seed)` is deterministic across runs; no set or hash order is iterated.
"""
import random
import sys

INTS = ('u32', 'i64', 'u8', 'usize', 'i32', 'u64', 'u128', 'i128')
LIT_RANGE = {'u32': (0, 999), 'i64': (-500, 500), 'u8': (0, 200), 'usize': (0, 9), 'i32': (-99, 99),
             'u64': (0, 9999), 'u128': (0, 10 ** 30), 'i128': (-10 ** 25, 10 ** 25)}
FLOATS = ['0.5', '1.25', '-2.75', '3.0', '1e10', '0.1', '100.125', '-0.0', '6.02e23', '1e-7', '2.5']
SCALARS = ('bool', 'String', 'f64', 'char')
WORDS = ['ab', 'cd', 'xyz', 'q', 'hello', 'k9', 'zz', 'mn', 'rust', 'w']

# Feature families; `safe` turns off those Concorde does not support yet (fill in as gaps are found).
FEATURES = ['closures', 'dyn', 'rc', 'catch_unwind', 'raw', 'iter', 'match', 'loops', 'struct_update', 'helpers',
            'patterns', 'fnptr', 'deref_expect', 'labeled', 'arrays_fn', 'panic_main', 'generic_helpers']
SAFE_OFF = []


class Adt:
    """A user struct or enum."""

    def __init__(self, kind, name):
        self.kind = kind  # 'S' or 'E'
        self.name = name
        self.fields = []  # struct: [(name, ty)]; tuple structs name fields '0', '1', ..
        self.tuple = False
        self.variants = []  # enum: [(vname, 'unit'|'tuple'|'struct', [(fname, ty)])]
        self.drop = False
        self.copy = False
        self.clone = False
        self.default = False


class Var:
    __slots__ = ('name', 'ty', 'mut', 'moved', 'scope', 'lock')

    def __init__(self, name, ty, mut, scope):
        self.name, self.ty, self.mut, self.scope = name, ty, mut, scope
        self.moved = []  # paths (tuples of steps) moved out, maybe-moved included; () = all of it
        self.lock = None  # None, 'shr' (only reads) or 'mut' (not usable): borrowed by a block's reference


class Scope:
    __slots__ = ('kind', 'vars', 'uses')

    def __init__(self, kind):
        # 'fn', 'block', 'loop', 'cl_ref' (reads only), 'cl_mut' (reads, assigns), 'cl_move' (reads; captured by
        # value), 'cl_once' (moves, assigns: a closure called once)
        self.kind = kind
        self.vars = []
        self.uses = []  # closures: (var, path, kind) of the variables declared outside it


def norm(path):
    return tuple(('idx',) if s[0] == 'idx' else s for s in path)


def overlaps(p, q):
    p, q = norm(p), norm(q)
    n = min(len(p), len(q))
    return p[:n] == q[:n]


def is_prefix(p, q):
    p, q = norm(p), norm(q)
    return len(p) <= len(q) and q[:len(p)] == p


class Gen:
    def __init__(self, seed, profile='all', edition=None):
        self.r = random.Random(seed)
        self.seed = seed
        self.feat = {f: True for f in FEATURES}
        if profile == 'safe':
            for f in SAFE_OFF:
                self.feat[f] = False
        self.edition = edition or self.r.choice(['2021', '2021', '2024'])
        self.adts = []
        self.did = 0
        self.nobs = 0
        self.nvar = 0
        self.scopes = []
        self.uses_stack = [[]]  # per statement: (var, path, kind) borrowed or moved during it
        self.helpers = []  # (name, [(pname, ty, mode)], ret, kind)
        self.lines = []
        self.depth = 0  # statement nesting
        self.fn_ret = None  # (ty, kind) of the function being generated: kind 'plain', 'opt', 'res'
        self.ret_typed = True  # whether a `return` value has the return type as its expected type (an annotated closure)
        self.in_loop = 0
        self.pure = 0  # >0: expressions use no places (closure call arguments while captures are borrowed)
        self.gparam = False  # in a generic helper: its type parameter `T: Clone + Debug + Default` is a leaf type
        self.budget = 0

    # ---------------------------------------------------------------- types
    def rs(self, t):
        k = t[0]
        if k in INTS or k in SCALARS:
            return k
        if k == 'D':
            return 'D'
        if k == 'Box':
            return 'Box<%s>' % self.rs(t[1])
        if k == 'Vec':
            return 'Vec<%s>' % self.rs(t[1])
        if k == 'Opt':
            return 'Option<%s>' % self.rs(t[1])
        if k == 'Res':
            return 'Result<%s, String>' % self.rs(t[1])
        if k == 'Rc':
            return 'Rc<%s>' % self.rs(t[1])
        if k == 'Tup':
            if len(t[1]) == 1:
                return '(%s,)' % self.rs(t[1][0])
            return '(%s)' % ', '.join(self.rs(x) for x in t[1])
        if k == 'Arr':
            return '[%s; %d]' % (self.rs(t[1]), t[2])
        if k in ('S', 'E'):
            return self.adts[t[1]].name
        if k == 'Dyn':
            return 'Box<dyn Tr>'
        if k == 'Ref':
            return '&%s' % self.rs(t[1])
        if k == 'RefMut':
            return '&mut %s' % self.rs(t[1])
        if k == 'Slice':
            return '[%s]' % self.rs(t[1])
        if k == 'P':
            return 'T'
        raise ValueError(t)

    def copy(self, t):
        k = t[0]
        if k in INTS or k in ('bool', 'f64', 'char', 'Ref'):
            return True
        if k in ('Tup',):
            return all(self.copy(x) for x in t[1])
        if k in ('Arr', 'Opt'):
            return self.copy(t[1])
        if k == 'Res':
            return False
        if k in ('S', 'E'):
            return self.adts[t[1]].copy
        return False

    def clone(self, t):
        k = t[0]
        if k in ('Dyn', 'RefMut', 'Slice'):
            return False
        if k in ('Box', 'Vec', 'Opt', 'Arr', 'Res'):
            return self.clone(t[1])
        if k == 'Tup':
            return all(self.clone(x) for x in t[1])
        if k in ('S', 'E'):
            return self.adts[t[1]].clone
        return True

    def default(self, t):
        k = t[0]
        if k in INTS or k in ('bool', 'String', 'D', 'Vec', 'Opt', 'f64', 'char', 'P'):
            return True
        if k in ('Box', 'Rc'):
            return self.default(t[1])
        if k == 'Tup':
            return all(self.default(x) for x in t[1])
        if k == 'Arr':
            return self.default(t[1])
        if k in ('S', 'E'):
            return self.adts[t[1]].default
        return False

    def tr(self, t):
        """Whether `t: Tr`."""
        return t[0] in ('D', 'u32', 'String', 'S', 'E')

    def has_dyn(self, t):
        k = t[0]
        if k == 'Dyn':
            return True
        if k in ('Box', 'Vec', 'Opt', 'Res', 'Rc', 'Arr', 'Ref', 'RefMut'):
            return self.has_dyn(t[1])
        if k == 'Tup':
            return any(self.has_dyn(x) for x in t[1])
        return False

    def size(self, t):
        """A rough count of nodes (keeps printed values short)."""
        k = t[0]
        if k in ('Box', 'Vec', 'Opt', 'Res', 'Rc', 'Ref', 'RefMut'):
            return 1 + self.size(t[1])
        if k == 'Arr':
            return 1 + t[2] * self.size(t[1])
        if k == 'Tup':
            return 1 + sum(self.size(x) for x in t[1])
        if k in ('S', 'E'):
            return 3
        return 1

    def leaf(self):
        r = self.r
        if self.gparam and r.random() < 0.35:
            return ('P',)
        return r.choice([('u32',), ('i64',), ('u8',), ('usize',), ('bool',), ('String',), ('String',), ('D',), ('D',),
                         ('D',), ('i32',), ('u64',), ('f64',), ('char',), ('u128',), ('i128',)])

    def rtype(self, d, adts=None):
        r = self.r
        if adts is None:
            adts = len(self.adts)
        if d <= 0 or r.random() < 0.3:
            if adts and r.random() < 0.3:
                i = r.randrange(adts)
                return (self.adts[i].kind, i)
            return self.leaf()
        c = r.choices(['Box', 'Vec', 'Opt', 'Tup', 'Arr', 'ADT', 'Dyn', 'Rc', 'Res'],
                      weights=[14, 10, 10, 10, 6, 14, 5 if self.feat['dyn'] else 0, 3 if self.feat['rc'] else 0, 3])[0]
        if c == 'ADT':
            if adts:
                i = r.randrange(adts)
                return (self.adts[i].kind, i)
            c = 'Box'
        if c == 'Dyn':
            return ('Dyn',)
        if c == 'Tup':
            return ('Tup', tuple(self.rtype(d - 1, adts) for _ in range(r.choice([1, 2, 2, 2, 3]))))
        if c == 'Arr':
            return ('Arr', self.rtype(d - 2, adts), r.choice([1, 2, 3]))
        return (c, self.rtype(d - 1, adts))

    # ---------------------------------------------------------------- items
    def gen_adts(self):
        r = self.r
        n = r.randint(2, 5)
        for i in range(n):
            if r.random() < 0.65:
                a = Adt('S', 'S%d' % i)
                a.tuple = r.random() < 0.25
                nf = r.randint(1, 4)
                for j in range(nf):
                    ft = self.rtype(2, i)
                    a.fields.append((str(j) if a.tuple else 'abcdefg'[j], ft))
                a.drop = r.random() < 0.3
                tys = [ft for _, ft in a.fields]
            else:
                a = Adt('E', 'E%d' % i)
                nv = r.randint(2, 4)
                for j in range(nv):
                    vk = r.choice(['unit', 'tuple', 'tuple', 'struct'])
                    if vk == 'unit':
                        fs = []
                    elif vk == 'tuple':
                        fs = [(str(x), self.rtype(1, i)) for x in range(r.randint(1, 2))]
                    else:
                        fs = [(n_, self.rtype(1, i)) for n_ in ['x', 'y'][:r.randint(1, 2)]]
                    a.variants.append(('V%d' % j, vk, fs))
                tys = [ft for v in a.variants for _, ft in v[2]]
            self.adts.append(a)
            a.clone = all(self.clone(t) for t in tys)
            a.copy = a.clone and not a.drop and all(self.copy(t) for t in tys) and r.random() < 0.6
            if a.kind == 'S':
                a.default = all(self.default(t) for t in tys) and r.random() < 0.7
            else:
                a.default = any(v[1] == 'unit' for v in a.variants) and r.random() < 0.6

    def emit_adts(self):
        out = []
        for i, a in enumerate(self.adts):
            derives = ['Debug']
            if a.clone:
                derives.append('Clone')
            if a.copy:
                derives.append('Copy')
            if a.default:
                derives.append('Default')
            out.append('#[derive(%s)]' % ', '.join(derives))
            if a.kind == 'S':
                if a.tuple:
                    out.append('struct %s(%s);' % (a.name, ', '.join(self.rs(t) for _, t in a.fields)))
                else:
                    out.append('struct %s {' % a.name)
                    for f, t in a.fields:
                        out.append('    %s: %s,' % (f, self.rs(t)))
                    out.append('}')
                if a.drop:
                    out.append('impl Drop for %s {' % a.name)
                    out.append('    fn drop(&mut self) {')
                    out.append('        println!("drop %s {:?}", self);' % a.name)
                    out.append('    }')
                    out.append('}')
            else:
                out.append('enum %s {' % a.name)
                first_unit = True
                for vn, vk, fs in a.variants:
                    attr = ''
                    if vk == 'unit' and a.default and first_unit:
                        attr = '#[default] '
                        first_unit = False
                    if vk == 'unit':
                        out.append('    %s%s,' % (attr, vn))
                    elif vk == 'tuple':
                        out.append('    %s(%s),' % (vn, ', '.join(self.rs(t) for _, t in fs)))
                    else:
                        out.append('    %s { %s },' % (vn, ', '.join('%s: %s' % (f, self.rs(t)) for f, t in fs)))
                out.append('}')
            # Tr
            out.append('impl Tr for %s {' % a.name)
            out.append('    fn name(&self) -> String {')
            out.append('        format!("%s {:?}", self)' % a.name)
            out.append('    }')
            out.append('    fn poke(&mut self, k: u32) -> u32 {')
            intf = None
            if a.kind == 'S':
                for f, t in a.fields:
                    if t == ('u32',):
                        intf = f
                        break
            if intf is not None:
                out.append('        self.%s = self.%s.wrapping_add(k);' % (intf, intf))
                out.append('        self.%s' % intf)
            else:
                out.append('        k.wrapping_mul(3)')
            out.append('    }')
            out.append('    fn eat(self: Box<Self>) -> String {')
            out.append('        format!("ate %s {:?}", self)' % a.name)
            out.append('    }')
            out.append('}')
            # inherent methods (by-value receivers, the mc1 pattern)
            if a.kind == 'S':
                out.append('impl %s {' % a.name)
                for f, t in a.fields:
                    out.append('    fn with_%s(mut self, v: %s) -> Self {' % (f, self.rs(t)))
                    out.append('        self.%s = v;' % f)
                    out.append('        self')
                    out.append('    }')
                    out.append('    fn swap_%s(&mut self, v: %s) -> %s {' % (f, self.rs(t), self.rs(t)))
                    out.append('        std::mem::replace(&mut self.%s, v)' % f)
                    out.append('    }')
                    if not a.drop:
                        out.append('    fn take_%s(self) -> %s {' % (f, self.rs(t)))
                        out.append('        self.%s' % f)
                        out.append('    }')
                out.append('    fn peek(&self) -> String {')
                out.append('        format!("{:?}", self)')
                out.append('    }')
                out.append('}')
        return out

    # ---------------------------------------------------------------- places
    def visible(self):
        for s in self.scopes:
            for v in s.vars:
                yield v

    def barrier(self, var):
        """Scope kinds between `var`'s scope (exclusive) and the innermost one."""
        kinds = []
        seen = False
        for s in self.scopes:
            if seen:
                kinds.append(s.kind)
            if s is var.scope:
                seen = True
        return kinds

    def can_move_var(self, var):
        return not any(k in ('loop', 'cl_ref', 'cl_mut', 'cl_move') for k in self.barrier(var))

    def can_assign_var(self, var):
        return not any(k in ('cl_ref', 'cl_move') for k in self.barrier(var))

    def places(self, var, maxd=3):
        """(path, type, info) of the places rooted at `var`. info: movable, assignable (ignoring the root's `mut`),
        root_mut_needed, trunc (index where a by-value capture truncates)."""
        out = []
        r = self.r

        def walk(path, t, d, movable, assignable, need_mut, trunc, drop_trunc):
            out.append((path, t, {'movable': movable, 'assignable': assignable, 'need_mut': need_mut,
                                  'trunc': trunc, 'drop_trunc': drop_trunc}))
            if d >= maxd:
                return
            k = t[0]
            n = len(path)
            if k == 'S':
                a = self.adts[t[1]]
                for f, ft in a.fields:
                    walk(path + (('f', f),), ft, d + 1, movable and not a.drop, assignable, need_mut, trunc,
                         drop_trunc if drop_trunc is not None or not a.drop else n)
            elif k == 'Tup':
                for i, et in enumerate(t[1]):
                    walk(path + (('t', i),), et, d + 1, movable, assignable, need_mut, trunc, drop_trunc)
            elif k == 'Box':
                walk(path + (('box',),), t[1], d + 1, movable, assignable, need_mut, n if trunc is None else trunc,
                     drop_trunc)
            elif k == 'Rc':
                walk(path + (('rc',),), t[1], d + 1, False, False, need_mut, n if trunc is None else trunc,
                     drop_trunc)
            elif k == 'Arr':
                walk(path + (('idx', r.randrange(t[2])),), t[1], d + 1, False, assignable, need_mut,
                     n if trunc is None else trunc, drop_trunc)
            elif k in ('Ref', 'RefMut'):
                walk(path + (('ref', k == 'RefMut'),), t[1], d + 1, False, k == 'RefMut' and assignable,
                     False if k == 'RefMut' else need_mut, n if trunc is None else trunc, drop_trunc)

        walk((), var.ty, 0, True, True, True, None, None)
        return out

    def render(self, var, path):
        s = var.name
        r = self.r
        for i, st in enumerate(path):
            last = i == len(path) - 1
            if st[0] in ('f', 't'):
                s = '%s.%s' % (s, st[1])
            elif st[0] == 'idx':
                s = '%s[%d]' % (s, st[1])
            else:
                if last:
                    s = '*%s' % s
                elif r.random() < 0.4 or path[i + 1][0] not in ('f', 't', 'idx') or \
                        (st[0] == 'ref' and path[i + 1][0] == 'idx'):
                    s = '(*%s)' % s
        return s

    def readable(self, var, path):
        if var.lock == 'mut':
            return False
        return not any(overlaps(m, path) for m in var.moved)

    def stmt_conflict(self, var, path, kind):
        for (v, p, k) in self.uses_stack[-1]:
            if v is var and overlaps(p, path):
                if k == 'mut' or kind == 'mut' or kind == 'move' or k == 'move':
                    return True
        return False

    def note_use(self, var, path, kind):
        """Record a use (kind: 'copy', 'shr', 'mut', 'move') for the statement and the enclosing closures."""
        self.uses_stack[-1].append((var, path, kind))
        seen = False
        for s in self.scopes:
            if seen and s.kind.startswith('cl_'):
                s.uses.append((var, path, kind))
            if s is var.scope:
                seen = True
        if kind == 'move':
            var.moved.append(path)

    def find(self, t, need):
        """A usable place of type `t`: need in 'copy', 'clone', 'move', 'ref', 'assign', 'mutref'."""
        if self.pure:
            return None
        cands = []
        for v in self.visible():
            if v.lock == 'mut':
                continue
            for path, pt, info in self.places(v):
                if pt != t:
                    continue
                if need in ('copy', 'clone', 'ref'):
                    if need == 'copy' and not self.copy(t):
                        continue
                    if need == 'clone' and not self.clone(t):
                        continue
                    if not self.readable(v, path) or self.stmt_conflict(v, path, 'shr'):
                        continue
                elif need == 'move':
                    if self.copy(t) or not info['movable'] or v.lock or not self.can_move_var(v):
                        continue
                    if not self.readable(v, path) or self.stmt_conflict(v, path, 'move'):
                        continue
                elif need in ('assign', 'mutref'):
                    if not info['assignable'] or v.lock or not self.can_assign_var(v):
                        continue
                    if info['need_mut'] and not v.mut:
                        continue
                    if any(is_prefix(m, path) and len(m) < len(path) for m in v.moved):
                        continue
                    if need == 'mutref' and not self.readable(v, path):
                        continue
                    if self.stmt_conflict(v, path, 'mut'):
                        continue
                    if need == 'assign' and any(k.startswith('cl_') for k in self.barrier(v)) and \
                            not self.readable(v, path):
                        continue
                if not self.capture_ok(v, path, need):
                    continue
                cands.append((v, path, info))
        if not cands:
            return None
        return self.r.choice(cands)

    def trunc_capture(self, v, path):
        """The place a by-value capture of `path` takes (edition 2021): cut at the first deref or index, then, for a
        non-Copy place, at the first field of a `Drop` type."""
        cut = len(path)
        for i, st in enumerate(path):
            if st[0] in ('box', 'rc', 'ref', 'idx'):
                cut = i
                break
        q = path[:cut]
        if not self.copy(self.path_ty(v, q)):
            tt = v.ty
            for i, st in enumerate(q):
                if tt[0] == 'S' and self.adts[tt[1]].drop:
                    return q[:i]
                tt = self.step_ty(tt, st)
        return q

    def capture_ok(self, v, path, need):
        """A use inside a closure that captures by value: the captured place must be whole, and movable from where
        the closure is made."""
        kinds = self.barrier(v)
        if 'cl_move' in kinds:
            outside = kinds[:kinds.index('cl_move')]
            q = self.trunc_capture(v, path)
            if not self.readable(v, q):
                return False
            if not self.copy(self.path_ty(v, q)):
                if v.lock or any(k in ('loop', 'cl_ref', 'cl_mut', 'cl_move') for k in outside):
                    return False
        if need == 'move' and 'cl_once' in kinds:
            if not self.readable(v, self.trunc_capture(v, path)):
                return False
        return True

    def closure_kind(self, kind):
        """Inside an `Fn` / `FnMut` closure, a nested closure may not take captures by value."""
        if kind in ('cl_move', 'cl_once') and any(s.kind in ('cl_ref', 'cl_mut', 'cl_move') for s in self.scopes):
            return 'cl_ref'
        return kind

    def find_deref(self, t, need):
        """A place of type Box<t> (or &t / &mut t / Rc<t> for reads) for a deref coercion to `t`."""
        if self.pure:
            return None
        wrappers = [('Box', t)]
        if need in ('ref', 'clone'):
            wrappers += [('Ref', t), ('RefMut', t), ('Rc', t)]
        if need == 'mutref':
            wrappers += [('RefMut', t)]
        r = self.r
        w = r.choice(wrappers)
        if w[0] in ('Ref', 'RefMut') and need in ('ref', 'clone'):
            return self.find(w, 'ref')
        if w[0] == 'RefMut':
            return self.find(w, 'ref')
        return self.find(w, 'mutref' if need == 'mutref' else 'ref')

    # ---------------------------------------------------------------- expressions
    def fresh_var(self, prefix='v'):
        self.nvar += 1
        return '%s%d' % (prefix, self.nvar)

    def lit_int(self, k, typed):
        lo, hi = LIT_RANGE[k]
        n = self.r.randint(lo, hi)
        s = str(n)
        if not typed or self.r.random() < 0.3:
            s = s + k
        if n < 0:
            s = '(%s)' % s
        return s

    def expr(self, t, d, typed=True):
        """An expression of type `t`. `typed`: the context gives the expected type (a `let` annotation, a field, an
        argument of a non-generic parameter...)."""
        r = self.r
        self.budget -= 1
        if self.budget < 0:
            d = 0
        k = t[0]
        # places first: copy, clone, move
        roll = r.random()
        if roll < 0.35 and not self.pure:
            e = self.place_value(t, typed)
            if e is not None:
                return e
        if d > 0 and roll < 0.55:
            e = self.generic_wrap(t, d, typed)
            if e is not None:
                return e
        return self.construct(t, d, typed)

    def place_value(self, t, typed):
        r = self.r
        modes = []
        if self.copy(t):
            modes = ['copy']
        else:
            modes = ['move', 'move', 'clone']
        r.shuffle(modes)
        for m in modes:
            got = self.find(t, m)
            if got is None:
                continue
            v, path, info = got
            s = self.render(v, path)
            if m == 'copy':
                self.note_use(v, path, 'copy')
                return s
            if m == 'clone':
                self.note_use(v, path, 'shr')
                c = r.random()
                if c < 0.5:
                    return '%s.clone()' % self.paren(s)
                if c < 0.8:
                    return 'Clone::clone(&%s)' % s
                return '<%s as Clone>::clone(&%s)' % (self.rs(t), s)
            self.note_use(v, path, 'move')
            return s
        # deref coercion of a generic argument, decided by the expected type (TYPES.md rules 600-602)
        if typed and self.feat['deref_expect'] and self.clone(t) and r.random() < 0.5:
            got = self.find_deref(t, 'clone')
            if got is not None:
                v, path, info = got
                self.note_use(v, path, 'shr')
                return 'Clone::clone(&%s)' % self.render(v, path)
        return None

    def paren(self, s):
        if s.startswith('*') or s.startswith('-') or ' ' in s:
            return '(%s)' % s
        return s

    def int_expr(self, t, d, typed):
        r = self.r
        k = t[0]
        if d <= 0 or r.random() < 0.35:
            return self.lit_int(k, typed)
        c = r.randrange(9)
        if c in (2, 4):
            # a binary operator's left operand has no expected type
            a = self.expr(t, d - 1, False)
            if c == 2:
                return '(%s ^ %s)' % (a, self.expr(t, d - 1, False))
            return '(%s %% %s)' % (a, str(r.randint(1, 9)) + ('' if typed else k))
        # a method receiver needs its type: no unsuffixed literal
        a = self.paren(self.expr(t, d - 1, False))
        if c == 0:
            return '%s.wrapping_add(%s)' % (a, self.expr(t, d - 1, True))
        if c == 1:
            return '%s.wrapping_mul(%s)' % (a, self.lit_int(k, True))
        if c == 3:
            return '%s.min(%s)' % (a, self.expr(t, d - 1, True))
        if c == 5:
            # a usize / u32 from a collection
            src = r.choice([('Vec', self.leaf()), ('String',)])
            got = self.find(src, 'ref')
            if got is not None:
                v, path, info = got
                self.note_use(v, path, 'shr')
                return '(%s.len() as %s)' % (self.paren(self.render(v, path)), k)
            return a
        if c == 6:
            return '%s.wrapping_sub(%s)' % (a, self.expr(t, d - 1, True))
        if c == 7:
            o = r.choice([x for x in INTS if x != k])
            return '(%s as %s)' % (self.expr((o,), d - 1, False), k)
        c2 = r.randrange(6)
        if c2 == 0:
            return '%s.checked_add(%s).unwrap_or(%s)' % (a, self.expr(t, d - 1, True), self.lit_int(k, True))
        if c2 == 1:
            return '%s.saturating_sub(%s)' % (a, self.expr(t, d - 1, True))
        if c2 == 2:
            return '(%s.leading_zeros() as %s)' % (a, k)
        if c2 == 3:
            return '%s.wrapping_pow(%d)' % (a, r.randint(0, 5))
        if c2 == 4:
            return '%s.rotate_left(%d)' % (a, r.randint(0, 9))
        return '%s.max(%s)' % (a, self.expr(t, d - 1, True))

    def bool_expr(self, d):
        r = self.r
        if d <= 0 or r.random() < 0.3:
            return r.choice(['true', 'false'])
        c = r.randrange(6)
        if c == 0:
            it = (r.choice(INTS),)
            return '(%s < %s)' % (self.expr(it, d - 1, False), self.expr(it, d - 1, False))
        if c == 1:
            return '!%s' % self.paren(self.expr(('bool',), d - 1, False))
        if c == 2:
            for _ in range(3):
                ot = ('Opt', self.leaf())
                got = self.find(ot, 'ref')
                if got:
                    v, path, info = got
                    self.note_use(v, path, 'shr')
                    return '%s.is_some()' % self.paren(self.render(v, path))
            return 'true'
        if c == 3:
            it = (r.choice(INTS),)
            return '(%s == %s)' % (self.expr(it, d - 1, False), self.expr(it, d - 1, False))
        if c == 4:
            return '(%s && %s)' % (self.expr(('bool',), d - 1), self.expr(('bool',), d - 1))
        return '(%s.len() %% 2 == 0)' % self.paren(self.expr(('String',), d - 1, False))

    def float_expr(self, d, typed):
        r = self.r
        lit = r.choice(FLOATS)
        lit = lit + ('f64' if not typed or r.random() < 0.3 else '')
        if lit.startswith('-'):
            lit = '(%s)' % lit
        if d <= 0 or r.random() < 0.3:
            return lit
        c = r.randrange(10)
        a = self.paren(self.expr(('f64',), d - 1, False))
        if c == 0:
            return '(%s + %s)' % (a, self.expr(('f64',), d - 1, False))
        if c == 1:
            return '(%s * %s)' % (a, self.expr(('f64',), d - 1, False))
        if c == 2:
            return '%s.max(%s)' % (a, self.expr(('f64',), d - 1, True))
        if c == 3:
            return '%s.abs().sqrt()' % a
        if c == 4:
            return '%s.floor()' % a
        if c == 5:
            return '(%s as f64)' % self.expr((r.choice(INTS),), d - 1, False)
        if c == 6:
            return '%s.mul_add(%s, %s)' % (a, self.expr(('f64',), d - 1, True), self.expr(('f64',), d - 1, True))
        if c == 7:
            return '%s.powi(%d)' % (a, r.randint(-3, 5))
        if c == 8:
            return '(%s / %s)' % (a, r.choice(['3.0', '0.25', '7.5', '-1.5']))
        return '%s.to_degrees()' % a

    def char_expr(self, d, typed):
        r = self.r
        c = r.randrange(6) if d > 0 else 0
        if c == 0:
            return "'%s'" % r.choice('abcxyzQ09_')
        if c == 1:
            return "(b'a' + (%s %% 26) as u8) as char" % self.paren(self.expr(('u32',), d - 1, False))
        if c == 2:
            return '%s.to_ascii_uppercase()' % self.paren(self.expr(('char',), d - 1, False))
        if c == 3:
            return '%s.chars().last().unwrap_or(\'z\')' % self.paren(self.expr(('String',), d - 1, False))
        if c == 4:
            return 'char::from_u32(0x41 + %s %% 40).unwrap_or(\'?\')' % self.paren(self.expr(('u32',), d - 1, False))
        return 'char::from_digit(%s %% 10, 10).unwrap()' % self.paren(self.expr(('u32',), d - 1, False))

    def construct(self, t, d, typed):
        r = self.r
        k = t[0]
        if k in INTS:
            return self.int_expr(t, d, typed)
        if k == 'P':
            return r.choice(['T::default()', '<T as Default>::default()', 'gdef::<T>()'] +
                            (['Default::default()', 'gdef()'] if typed else []))
        if k == 'f64':
            return self.float_expr(d, typed)
        if k == 'char':
            return self.char_expr(d, typed)
        if k == 'bool':
            return self.bool_expr(d)
        if k == 'String':
            c = r.randrange(8) if d > 0 else r.randrange(3)
            w = r.choice(WORDS)
            if c == 0:
                return 'String::from("%s")' % w
            if c == 1:
                return '"%s".to_string()' % w
            if c == 2:
                return '"%s".to_owned()' % w if not typed else '"%s".into()' % w
            if c == 3:
                at = self.rtype(1)
                return 'format!("%s{:?}", %s)' % (w, self.expr(at, d - 1, False))
            if c == 4:
                return '(%s + "%s")' % (self.expr(t, d - 1, False), w)
            if c == 5:
                at = self.rtype(1)
                got = self.find(at, 'ref')
                if got:
                    v, path, info = got
                    self.note_use(v, path, 'shr')
                    return 'gshow(&%s)' % self.render(v, path)
                return 'String::new()'
            if c == 6:
                return '%s.to_uppercase()' % self.paren(self.expr(t, d - 1, False))
            return 'String::from("%s")' % w
        if k == 'D':
            self.did += 1
            if d > 0 and r.random() < 0.15:
                return 'D(%s)' % self.expr(('u32',), d - 1, True)
            return 'D(%d)' % self.did
        if k == 'Box':
            c = r.randrange(5)
            if c == 0 and typed:
                return '%s.into()' % self.paren(self.expr(t[1], d - 1, False))
            inner = self.expr(t[1], d - 1, typed)
            if c == 1:
                return 'gbox(%s)' % inner
            return 'Box::new(%s)' % inner
        if k == 'Rc':
            return 'Rc::new(%s)' % self.expr(t[1], d - 1, typed)
        if k == 'Vec':
            return self.vec_expr(t, d, typed)
        if k == 'Opt':
            c = r.randrange(10)
            et = t[1]
            if c == 0:
                return 'None' if typed else 'None::<%s>' % self.rs(et)
            if c == 1 and not self.pure:
                got = self.find(t, 'mutref')
                if got:
                    v, path, info = got
                    self.note_use(v, path, 'mut')
                    return '%s.take()' % self.paren(self.render(v, path))
            if c == 2 and not self.pure:
                got = self.find(('Vec', et), 'mutref')
                if got:
                    v, path, info = got
                    self.note_use(v, path, 'mut')
                    return '%s.pop()' % self.paren(self.render(v, path))
            if c == 3 and self.clone(et) and not self.pure:
                got = self.find(('Vec', et), 'ref')
                if got:
                    v, path, info = got
                    self.note_use(v, path, 'shr')
                    if r.random() < 0.5:
                        return 'gfirst(&%s)' % self.render(v, path)
                    return '%s.last().cloned()' % self.paren(self.render(v, path))
            if c == 4 and typed and d > 0:
                return '%s.into()' % self.paren(self.expr(et, d - 1, False))
            if c == 5 and d > 0 and self.feat['iter']:
                return '%s.into_iter().next()' % self.paren(self.vec_expr(('Vec', et), d - 1, False))
            return 'Some(%s)' % self.expr(et, d - 1, typed)
        if k == 'Res':
            c = r.randrange(5)
            if c == 0:
                return 'Err(%s)' % self.expr(('String',), d - 1, True) if typed else \
                    'Err::<%s, String>(%s)' % (self.rs(t[1]), self.expr(('String',), d - 1, True))
            if c == 1 and d > 0:
                return '%s.ok_or(String::from("none"))' % self.paren(self.expr(('Opt', t[1]), d - 1, False))
            if c == 2 and d > 0:
                return 'gok(%s)' % self.expr(('Opt', t[1]), d - 1, typed)
            return 'Ok(%s)' % self.expr(t[1], d - 1, True) if typed else \
                'Ok::<%s, String>(%s)' % (self.rs(t[1]), self.expr(t[1], d - 1, True))
        if k == 'Tup':
            ts = t[1]
            c = r.randrange(6)
            if c == 0 and len(ts) == 2 and d > 0:
                return 'gswap((%s, %s))' % (self.expr(ts[1], d - 1, typed), self.expr(ts[0], d - 1, typed))
            if c == 1 and len(ts) == 2 and ts[0] == ts[1] and self.clone(ts[0]) and not self.pure:
                got = self.find(ts[0], 'ref')
                if got:
                    v, path, info = got
                    self.note_use(v, path, 'shr')
                    return 'gdup(&%s)' % self.render(v, path)
            if len(ts) == 1:
                return '(%s,)' % self.expr(ts[0], d - 1, typed)
            return '(%s)' % ', '.join(self.expr(x, d - 1, typed) for x in ts)
        if k == 'Arr':
            et, n = t[1], t[2]
            c = r.randrange(6)
            if c == 0 and self.copy(et):
                return '[%s; %d]' % (self.expr(et, d - 1, typed), n)
            if c == 1 and typed and self.feat['arrays_fn'] and d > 0:
                return self.array_from_fn(t, d)
            if c == 2 and d > 0 and self.feat['closures']:
                # `arr.map(..)` over a fresh array of u32
                return self.array_map(t, d)
            return '[%s]' % ', '.join(self.expr(et, d - 1, typed) for _ in range(n))
        if k == 'S':
            return self.struct_expr(t, d, typed)
        if k == 'E':
            a = self.adts[t[1]]
            vn, vk, fs = r.choice(a.variants)
            if vk == 'unit':
                return '%s::%s' % (a.name, vn)
            if vk == 'tuple':
                return '%s::%s(%s)' % (a.name, vn, ', '.join(self.expr(ft, d - 1, True) for _, ft in fs))
            return '%s::%s { %s }' % (a.name, vn, ', '.join('%s: %s' % (f, self.expr(ft, d - 1, True)) for f, ft in fs))
        if k == 'Dyn':
            its = [('D',), ('u32',), ('String',)]
            if d > 0:
                # a user type with a `Box<dyn Tr>` of its own could recurse: only at depth
                its += [(a.kind, i) for i, a in enumerate(self.adts)]
            it = r.choice(its)
            if not self.pure and r.random() < 0.3:
                got = self.find(('Box', it), 'move')
                if got:
                    v, path, info = got
                    self.note_use(v, path, 'move')
                    s = self.render(v, path)
                    return s if typed else '(%s as Box<dyn Tr>)' % s
            inner = self.expr(it, d - 1, False)
            if typed:
                return r.choice(['Box::new(%s)', 'gbox(%s)']) % inner
            return '(Box::new(%s) as Box<dyn Tr>)' % inner
        raise ValueError(t)

    def struct_expr(self, t, d, typed):
        r = self.r
        a = self.adts[t[1]]
        c = r.randrange(10)
        if c == 0 and a.default and typed:
            return r.choice(['Default::default()', 'gdef()', '%s::default()' % a.name])
        if c == 1 and not self.pure and d > 0:
            # a by-value method receiver: `p.with_a(e)` (moves p, or a part of a local)
            got = self.find(t, 'move')
            if got:
                v, path, info = got
                f, ft = r.choice(a.fields)
                self.note_use(v, path, 'move')
                return '%s.with_%s(%s)' % (self.paren(self.render(v, path)), f, self.expr(ft, d - 1, True))
        if c == 2 and not self.pure and self.feat['struct_update'] and not a.tuple and len(a.fields) > 1:
            # struct update syntax moves the other fields out of the base place
            got = self.find(t, 'ref')
            if got:
                v, path, info = got
                own = r.sample(a.fields, r.randint(1, len(a.fields) - 1))
                rest = [(f, ft) for f, ft in a.fields if (f, ft) not in own]
                if not a.drop or all(self.copy(ft) for _, ft in rest):
                    can = True
                    for f, ft in rest:
                        sub = path + (('f', f),)
                        if not self.copy(ft) and (not info['movable'] or not self.can_move_var(v) or v.lock or
                                                  not self.readable(v, sub) or self.stmt_conflict(v, sub, 'move')):
                            can = False
                        if not self.readable(v, sub):
                            can = False
                    if can:
                        old = v.lock
                        v.lock = 'shr' if old is None else old
                        try:
                            fields = ['%s: %s' % (f, self.expr(ft, d - 1, True)) for f, ft in own]
                        finally:
                            v.lock = old
                        base = self.render(v, path)
                        for f, ft in rest:
                            sub = path + (('f', f),)
                            self.note_use(v, sub, 'copy' if self.copy(ft) else 'move')
                        return '%s { %s, ..%s }' % (a.name, ', '.join(fields), base)
        if c == 3 and a.default and not a.tuple and self.feat['struct_update']:
            own = r.sample(a.fields, r.randint(1, len(a.fields)))
            if a.drop and any(not self.copy(ft) for f, ft in a.fields if (f, ft) not in own):
                own = list(a.fields)
            fields = ['%s: %s' % (f, self.expr(ft, d - 1, True)) for f, ft in own]
            return '%s { %s, ..Default::default() }' % (a.name, ', '.join(fields))
        if a.tuple:
            return '%s(%s)' % (a.name, ', '.join(self.expr(ft, d - 1, True) for _, ft in a.fields))
        fs = list(a.fields)
        r.shuffle(fs)  # field initializers run in the order written
        return '%s { %s }' % (a.name, ', '.join('%s: %s' % (f, self.expr(ft, d - 1, True)) for f, ft in fs))

    def vec_expr(self, t, d, typed):
        r = self.r
        et = t[1]
        c = r.randrange(11) if d > 0 else 0
        if c == 0 or d <= 0:
            n = r.randint(0, 3)
            if n == 0:
                return 'Vec::new()' if typed else 'Vec::<%s>::new()' % self.rs(et)
            return 'vec![%s]' % ', '.join(self.expr(et, d - 1, False) for _ in range(n))
        if c == 1 and self.clone(et):
            return 'vec![%s; %d]' % (self.expr(et, d - 1, False), r.randint(0, 3))
        if c == 2 and self.feat['iter'] and self.feat['closures']:
            n = r.randint(0, 4)
            body = self.closure_value(et, d - 1, [('i', ('usize',))], 'cl_ref')
            coll = '.collect()' if typed else '.collect::<Vec<%s>>()' % self.rs(et)
            return '(0..%d).map(|i| %s)%s' % (n, body, coll)
        if c == 3 and self.feat['iter'] and not self.pure:
            got = self.find(t, 'move')
            if got:
                v, path, info = got
                self.note_use(v, path, 'move')
                s = self.paren(self.render(v, path))
                ad = r.choice(['.rev()', '.skip(1)', '.take(2)', '', '.chain(%s)' % self.vec_expr(t, d - 1, False)])
                coll = '.collect()' if typed else '.collect::<Vec<_>>()'
                if r.random() < 0.4 and self.feat['closures']:
                    # a filter dropping elements as it goes
                    self.nvar += 1
                    x = 'x%d' % self.nvar
                    cond = r.choice(['gshow(%s).len() %% 2 == 0' % x, 'gshow(%s).contains(\'1\')' % x])
                    return '%s.into_iter().filter(|%s| %s)%s%s' % (s, x, cond, ad, coll)
                return '%s.into_iter()%s%s' % (s, ad, coll)
        if c == 4 and self.feat['iter'] and self.clone(et) and not self.pure:
            got = self.find(t, 'ref')
            if got:
                v, path, info = got
                self.note_use(v, path, 'shr')
                s = self.paren(self.render(v, path))
                return r.choice(['%s.iter().cloned().rev().collect::<Vec<_>>()', '%s.to_vec()',
                                 '%s.iter().map(|x| x.clone()).collect::<Vec<%s>>()' % ('%s', self.rs(et)),
                                 '%s.clone()']) % s
        if c == 5 and not self.pure:
            got = self.find(t, 'mutref')
            if got:
                v, path, info = got
                self.note_use(v, path, 'mut')
                s = self.paren(self.render(v, path))
                return r.choice(['%s.drain(..).collect::<Vec<_>>()', 'std::mem::take(&mut %s)',
                                 '%s.split_off(0)']) % s if r.random() < 0.7 else \
                    'std::mem::take(&mut %s)' % self.render(v, path)
        if c == 6 and typed:
            n = r.randint(1, 3)
            return '[%s].into()' % ', '.join(self.expr(et, d - 1, False) for _ in range(n))
        if c == 7:
            n = r.randint(1, 3)
            return 'Vec::from([%s])' % ', '.join(self.expr(et, d - 1, False) for _ in range(n))
        if c == 8 and self.feat['iter']:
            return 'std::iter::once(%s).chain(std::iter::once(%s)).collect::<Vec<_>>()' % (
                self.expr(et, d - 1, False), self.expr(et, d - 1, False))
        if c == 9 and self.feat['iter'] and self.feat['closures'] and et[0] in INTS:
            return '(1..%d).filter_map(|i: %s| if i %% 2 == 0 { Some(i.wrapping_mul(3)) } else { None })' \
                   '.collect::<Vec<%s>>()' % (r.randint(1, 6), et[0], et[0])
        n = r.randint(1, 3)
        return 'vec![%s]' % ', '.join(self.expr(et, d - 1, False) for _ in range(n))

    def array_from_fn(self, t, d):
        et, n = t[1], t[2]
        body = self.closure_value(et, d - 1, [('i', ('usize',))], 'cl_ref')
        return 'std::array::from_fn(|i| %s)' % body

    def array_map(self, t, d):
        et, n = t[1], t[2]
        src = '[%s]' % ', '.join(str(self.r.randint(0, 50)) for _ in range(n))
        body = self.closure_value(et, d - 1, [('k', ('u32',))], 'cl_ref')
        return '%su32.map(|k| %s)' % (src[:-1] + ']' if False else src[:-1], body) if False else \
            '[%s].map(|k: u32| %s)' % (', '.join(str(self.r.randint(0, 50)) for _ in range(n)), body)

    def closure_value(self, t, d, params, kind):
        """The body of a closure (an expression) of type `t` with `params` in scope."""
        sc = Scope(self.closure_kind(kind))
        self.scopes.append(sc)
        for pn, pt in params:
            v = Var(pn, pt, False, sc)
            sc.vars.append(v)
        saved = (self.fn_ret, self.in_loop, self.ret_typed)
        self.fn_ret, self.in_loop, self.ret_typed = (t, 'plain'), 0, False
        e = self.expr(t, d, False)
        self.fn_ret, self.in_loop, self.ret_typed = saved
        self.scopes.pop()
        self.apply_captures(sc)
        return e

    def apply_captures(self, sc):
        """After a closure: what it captured by value is moved (edition 2021's precise captures)."""
        if sc.kind not in ('cl_move', 'cl_once'):
            return
        uses = [(v, p, k) for (v, p, k) in sc.uses]
        moved = []
        for v, p, k in uses:
            if sc.kind == 'cl_once' and k != 'move':
                continue
            # truncate at the first deref, index or rc
            cut = len(p)
            for i, st in enumerate(p):
                if st[0] in ('box', 'rc', 'ref', 'idx'):
                    cut = i
                    break
            q = p[:cut]
            # truncate at a field of a Drop type (a by-value capture of a non-Copy place)
            t = self.path_ty(v, q)
            if not self.copy(t):
                tt = v.ty
                for i, st in enumerate(q):
                    if tt[0] == 'S' and self.adts[tt[1]].drop:
                        q = q[:i]
                        break
                    tt = self.step_ty(tt, st)
            t = self.path_ty(v, q)
            if self.copy(t):
                continue
            moved.append((v, q))
        # ancestors absorb descendants: any use of a prefix of a moved place captures the prefix
        for v, q in list(moved):
            for v2, p2, k2 in uses:
                if v2 is v and is_prefix(p2, q) and len(p2) < len(q):
                    cut = len(p2)
                    for i, st in enumerate(p2):
                        if st[0] in ('box', 'rc', 'ref', 'idx'):
                            cut = i
                            break
                    moved.append((v, p2[:cut]))
        for v, q in moved:
            if not any(is_prefix(m, q) for m in v.moved):
                v.moved.append(q)

    def step_ty(self, t, st):
        if st[0] == 'f':
            a = self.adts[t[1]]
            return dict(a.fields)[st[1]]
        if st[0] == 't':
            return t[1][st[1]]
        return t[1]

    def path_ty(self, v, p):
        t = v.ty
        for st in p:
            t = self.step_ty(t, st)
        return t

    def generic_wrap(self, t, d, typed):
        """A generic call or a control-flow expression around a value of type `t`."""
        r = self.r
        c = r.randrange(22)
        if c == 0:
            return 'gid(%s)' % self.expr(t, d - 1, typed)
        if c == 1:
            return 'gpick(%s, %s, %s)' % (self.bool_expr(d - 1), self.expr(t, d - 1, typed), self.expr(t, d - 1, typed))
        if c == 2:
            return '*gbox(%s)' % self.expr(t, d - 1, False)
        if c == 3:
            return 'gunbox(Box::new(%s))' % self.expr(t, d - 1, typed)
        if c == 4:
            n = self.fresh_var('t')
            return '{ let %s = %s; %s }' % (n, self.expr(t, d - 1, False), n)
        if c == 5:
            cond = self.bool_expr(d - 1)
            snap = self.snapshot()
            a = self.expr(t, d - 1, typed)
            sa = self.snapshot()
            self.restore(snap)
            b = self.expr(t, d - 1, typed)
            self.merge([sa])
            return 'if %s { %s } else { %s }' % (cond, a, b)
        if c == 6 and self.feat['match']:
            scrut = self.expr(('u32',), d - 1, False)
            snap = self.snapshot()
            arms = []
            ends = []
            for i in range(3):
                self.restore(snap) if i else None
                arms.append(self.expr(t, d - 1, typed))
                ends.append(self.snapshot())
            self.merge(ends)
            return 'match %s %% 3 { 0 => %s, 1 => %s, _ => %s }' % (self.paren(scrut), arms[0], arms[1], arms[2])
        if c == 7 and self.feat['closures']:
            inner = self.expr(t, d - 1, False)
            return 'gapply(%s, |v| v)' % inner
        if c == 8 and self.feat['closures']:
            body = self.closure_value(t, d - 1, [], 'cl_once')
            return '(|| %s)()' % body
        if c in (9, 10) and not self.pure:
            got = self.find(t, 'mutref')
            if got:
                v, path, info = got
                self.note_use(v, path, 'mut')
                s = self.render(v, path)
                if c == 10 and self.default(t):
                    return r.choice(['std::mem::take(&mut %s)', 'mem::take(&mut %s)']) % s
                return 'std::mem::replace(&mut %s, %s)' % (s, self.expr(t, d - 1, True))
        if c == 11 and typed and self.feat['deref_expect'] and not self.pure:
            # `mem::replace(&mut boxed, e)` with `T` from the expected type: the argument deref-coerces
            got = self.find_deref(t, 'mutref')
            if got:
                v, path, info = got
                self.note_use(v, path, 'mut')
                s = self.render(v, path)
                if self.default(t) and r.random() < 0.5:
                    return 'mem::take(&mut %s)' % s
                return 'mem::replace(&mut %s, %s)' % (s, self.expr(t, d - 1, True))
        # (no expected type reaches through a method call's receiver)
        if c == 12:
            return 'Some(%s).unwrap()' % self.expr(t, d - 1, False)
        if c == 13 and self.feat['iter']:
            return '[%s].into_iter().next().unwrap()' % self.expr(t, d - 1, False)
        if c == 14:
            return 'vec![%s].pop().unwrap()' % self.expr(t, d - 1, False)
        if c == 15 and typed and self.default(t):
            return r.choice(['Default::default()', 'gdef()', '<%s>::default()' % self.rs(t)])
        if c == 16 and self.clone(t):
            return '%s.clone()' % self.paren(self.expr(t, d - 1, False))
        if c == 17:
            return 'Into::<%s>::into(%s)' % (self.rs(t), self.expr(t, d - 1, False))
        if c == 18 and self.feat['labeled']:
            snap = self.snapshot()
            cond = self.bool_expr(d - 1)
            a = self.expr(t, d - 1, typed)
            sa = self.snapshot()
            self.restore(snap)
            b = self.expr(t, d - 1, typed)
            self.merge([sa])
            lbl = "'l%d" % r.randint(0, 99)
            return "%s: { if %s { break %s (%s); } %s }" % (lbl, cond, lbl, a, b)
        if c == 19 and self.feat['loops']:
            return 'loop { break (%s); }' % self.expr(t, d - 1, typed)
        if c == 20:
            return 'std::convert::identity(%s)' % self.expr(t, d - 1, typed)
        if c == 21 and self.feat['helpers'] and self.helpers and not self.pure:
            return self.call_helper(t, d)
        return None

    # ---------------------------------------------------------------- moves across branches
    def snapshot(self):
        return [(v, list(v.moved)) for v in self.visible()]

    def restore(self, snap):
        for v, m in snap:
            v.moved = list(m)

    def merge(self, others):
        """Current state plus the moves of the other branch ends (maybe-moved counts as moved)."""
        for snap in others:
            for v, m in snap:
                for p in m:
                    if not any(is_prefix(q, p) for q in v.moved):
                        v.moved.append(p)

    # ---------------------------------------------------------------- helpers
    def subst(self, t, c):
        """`t` with the type parameter `P` replaced by `c`."""
        k = t[0]
        if k == 'P':
            return c
        if k == 'Tup':
            return ('Tup', tuple(self.subst(x, c) for x in t[1]))
        if k == 'Arr':
            return ('Arr', self.subst(t[1], c), t[2])
        if k in ('Box', 'Vec', 'Opt', 'Res', 'Rc', 'Ref', 'RefMut', 'Slice'):
            return (k, self.subst(t[1], c))
        return t

    def has_p(self, t):
        return self.subst(t, ('u8',)) != t

    def call_helper(self, t, d):
        cands = [h for h in self.helpers if h[2] == t and h[3] == 'plain' and not h[4]]
        if not cands:
            return None
        h = self.r.choice(cands)
        return '%s(%s)' % (h[0], self.args(h[1], d))

    def args(self, params, d, typed=True):
        out = []
        for pn, pt, mode in params:
            out.append(self.arg(pt, mode, d, typed))
        return ', '.join(out)

    def arg(self, pt, mode, d, typed=True):
        r = self.r
        if mode == 'val':
            return self.expr(pt, d - 1, typed)
        if mode == 'ref':
            if not self.pure:
                got = self.find(pt, 'ref')
                if got and r.random() < 0.7:
                    v, path, info = got
                    self.note_use(v, path, 'shr')
                    return '&%s' % self.render(v, path)
                got = self.find_deref(pt, 'ref')
                if got:
                    v, path, info = got
                    self.note_use(v, path, 'shr')
                    s = self.render(v, path)
                    return '&%s' % s if r.random() < 0.6 else '&*%s' % self.paren(s) if v.ty[0] != 'Rc' else '&%s' % s
            return '&{ %s }' % self.expr(pt, d - 1, typed)
        if mode == 'mut':
            if not self.pure:
                got = self.find(pt, 'mutref')
                if got:
                    v, path, info = got
                    self.note_use(v, path, 'mut')
                    return '&mut %s' % self.render(v, path)
                got = self.find_deref(pt, 'mutref')
                if got:
                    v, path, info = got
                    self.note_use(v, path, 'mut')
                    if self.path_ty(v, path)[0] == 'RefMut':
                        return '&mut *%s' % self.paren(self.render(v, path))
                    return '&mut %s' % self.render(v, path)
            return '&mut { %s }' % self.expr(pt, d - 1, typed)
        if mode == 'slice':
            et = pt
            if not self.pure:
                for src in [('Vec', et), ('Arr', et, 1), ('Arr', et, 2), ('Arr', et, 3)]:
                    got = self.find(src, 'ref')
                    if got:
                        v, path, info = got
                        self.note_use(v, path, 'shr')
                        s = self.render(v, path)
                        return r.choice(['&%s', '&%s[..]', '%s.as_slice()' if src[0] == 'Vec' else '&%s']) % \
                            (s if not s.startswith('*') else '(%s)' % s)
            return '&[%s]' % ', '.join(self.expr(et, d - 1, typed) for _ in range(r.randint(1 if not typed else 0, 3)))
        if mode == 'dyn':
            if not self.pure:
                got = self.find(pt, 'ref')
                if got:
                    v, path, info = got
                    self.note_use(v, path, 'shr')
                    return '&%s' % self.render(v, path)
            # (`&dyn Tr` gives no expected type to the value)
            return '&{ %s }' % self.expr(pt, d - 1, False)
        raise ValueError(mode)

    def gen_helper(self, idx):
        """A helper fn with by-value, `&`, `&mut`, slice and `&dyn Tr` parameters and a body of statements."""
        r = self.r
        name = 'h%d' % idx
        generic = self.feat['generic_helpers'] and r.random() < 0.4
        self.gparam = generic
        try:
            return self.gen_helper_inner(name, generic)
        finally:
            self.gparam = False

    def gen_helper_inner(self, name, generic):
        r = self.r
        params = []
        for j in range(r.randint(0, 3)):
            mode = r.choice(['val', 'val', 'ref', 'mut', 'slice', 'dyn'] if self.feat['dyn'] else
                            ['val', 'val', 'ref', 'mut', 'slice'])
            pt = self.rtype(2)
            if mode == 'dyn':
                pt = r.choice([('D',), ('u32',), ('String',)] + [(a.kind, i) for i, a in enumerate(self.adts)])
            params.append(('p%d' % j, pt, mode))
        kind = r.choice(['plain', 'plain', 'opt', 'res'])
        ret = self.rtype(2)
        if kind == 'opt':
            rs = 'Option<%s>' % self.rs(ret)
        elif kind == 'res':
            rs = 'Result<%s, String>' % self.rs(ret)
        else:
            rs = self.rs(ret)
        ps = []
        sc = Scope('fn')
        self.scopes = [sc]
        for pn, pt, mode in params:
            if mode == 'val':
                mut = r.random() < 0.4
                ps.append('%s%s: %s' % ('mut ' if mut else '', pn, self.rs(pt)))
                sc.vars.append(Var(pn, pt, mut, sc))
            elif mode == 'ref':
                ps.append('%s: &%s' % (pn, self.rs(pt)))
                sc.vars.append(Var(pn, ('Ref', pt), False, sc))
            elif mode == 'mut':
                ps.append('%s: &mut %s' % (pn, self.rs(pt)))
                sc.vars.append(Var(pn, ('RefMut', pt), False, sc))
            elif mode == 'slice':
                ps.append('%s: &[%s]' % (pn, self.rs(pt)))
                sc.vars.append(Var(pn, ('Ref', ('Slice', pt)), False, sc))
            else:
                ps.append('%s: &dyn Tr' % pn)
        self.fn_ret = (ret, kind)
        body = []
        self.budget = 400
        n = r.randint(2, 7)
        for _ in range(n):
            body += self.stmt(1)
        tail = self.expr(ret, 3, True)
        if kind == 'opt':
            tail = 'Some(%s)' % tail
        elif kind == 'res':
            tail = 'Ok(%s)' % tail
        tps = '<T: Clone + Debug + Default>' if generic else ''
        lines = ['fn %s%s(%s) -> %s {' % (name, tps, ', '.join(ps), rs)]
        lines.append('    println!("> %s");' % name)
        for pn, pt, mode in params:
            if mode == 'dyn':
                lines.append('    println!("{} {}", %s.name(), %s.dflt());' % (pn, pn))
            elif pt[0] != 'Slice':
                lines.append('    println!("{:?}", %s);' % pn)
        lines += ['    ' + l for l in body]
        lines.append('    ' + tail)
        lines.append('}')
        self.helpers.append((name, params, ret, kind, generic))
        self.fn_ret = None
        return lines

    # ---------------------------------------------------------------- statements
    def obs_label(self):
        self.nobs += 1
        return 'o%d' % self.nobs

    def declare(self, name, t, mut):
        v = Var(name, t, mut, self.scopes[-1])
        self.scopes[-1].vars.append(v)
        return v

    def stmt(self, d):
        """A list of lines: one statement (or a block of them)."""
        self.uses_stack.append([])
        try:
            return self.stmt_inner(d)
        finally:
            self.uses_stack.pop()

    def stmt_inner(self, d):
        r = self.r
        choices = [
            ('let', 30), ('observe', 14), ('assign', 10), ('consume', 8), ('swap', 4), ('vecop', 6), ('trcall', 4),
            ('if', 6 if d < 3 else 0), ('match', 6 if d < 3 and self.feat['match'] else 0),
            ('loop', 4 if d < 3 and self.feat['loops'] else 0), ('block', 3 if d < 3 else 0),
            ('closure', 6 if d < 3 and self.feat['closures'] else 0), ('refblock', 4 if d < 3 else 0),
            ('catch', 2 if d < 2 and self.feat['catch_unwind'] and self.closure_kind('cl_once') == 'cl_once' else 0),
            ('coerce', 5), ('raw', 3 if self.feat['raw'] and d < 3 else 0),
            ('helper', 5 if self.helpers and self.feat['helpers'] else 0),
            ('early', 3 if self.fn_ret is not None and d < 4 else 0),
            ('try', 5 if self.fn_ret is not None and self.fn_ret[1] in ('opt', 'res') else 0),
            ('pattern', 6 if self.feat['patterns'] else 0), ('fnptr', 2 if self.feat['fnptr'] else 0),
            ('method', 5), ('stdops', 8), ('collections', 3 if d < 3 else 0),
        ]
        names = [c for c, w in choices]
        weights = [w for c, w in choices]
        for _ in range(6):
            c = r.choices(names, weights=weights)[0]
            out = getattr(self, 's_' + c)(d)
            if out is not None:
                return out
        return self.s_let(d)

    def s_let(self, d):
        r = self.r
        t = self.rtype(2)
        while self.size(t) > 14:
            t = self.rtype(1)
        name = self.fresh_var()
        mut = r.random() < 0.5
        annot = r.random() < 0.6
        e = self.expr(t, 3, annot)
        self.declare(name, t, mut)
        if annot:
            return ['let %s%s: %s = %s;' % ('mut ' if mut else '', name, self.rs(t), e)]
        return ['let %s%s = %s;' % ('mut ' if mut else '', name, e)]

    def s_observe(self, d):
        r = self.r
        cands = []
        for v in self.visible():
            if v.lock == 'mut':
                continue
            for path, pt, info in self.places(v):
                if pt[0] == 'Slice':
                    continue
                if self.readable(v, path) and self.capture_ok(v, path, 'ref'):
                    cands.append((v, path, pt))
        if not cands:
            return None
        v, path, pt = r.choice(cands)
        s = self.render(v, path)
        self.note_use(v, path, 'shr')
        lbl = self.obs_label()
        c = r.randrange(4)
        if c == 0:
            return ['println!("%s {:?}", %s);' % (lbl, s)]
        if c == 1:
            return ['println!("%s {:?}", &%s);' % (lbl, s)]
        if c == 2 and pt[0] != 'Slice':
            return ['println!("%s {}", gshow(&%s));' % (lbl, s)]
        if r.random() < 0.3:
            return ['println!("%s {:#?}", %s);' % (lbl, s)]
        if r.random() < 0.3 and (pt[0] in INTS or pt[0] in ('f64', 'String', 'char')):
            return ['println!("%s [{:>8}] [{:<6}] [{:^7}]", %s, %s, %s);' % (lbl, s, s, s)]
        return ['println!("%s {:?} {}", %s, "%s");' % (lbl, s, r.choice(WORDS))]

    def s_assign(self, d):
        r = self.r
        cands = []
        for v in self.visible():
            if v.lock:
                continue
            for path, pt, info in self.places(v):
                if pt[0] in ('Slice', 'Ref', 'RefMut'):
                    continue
                cands.append((v, path, pt))
        r.shuffle(cands)
        for v, path, pt in cands[:6]:
            got = self.find(pt, 'assign')
            if got is None:
                continue
            v, path, info = got
            # the value is evaluated first (it may move the place itself), then the old value is dropped
            snap = self.snapshot()
            nuses = len(self.uses_stack[-1])
            e = self.expr(pt, 2, True)
            if any(is_prefix(m, path) and len(m) < len(path) for m in v.moved) or \
                    any(vv is v and overlaps(p, path) and k == 'mut' for vv, p, k in self.uses_stack[-1][nuses:]):
                self.restore(snap)
                del self.uses_stack[-1][nuses:]
                return None
            s = self.render(v, path)
            # reinitialized (in this branch: a merge keeps the maybe-moved state)
            v.moved = [m for m in v.moved if not is_prefix(path, m)]
            self.note_use(v, path, 'mut')
            if r.random() < 0.15 and pt[0] in INTS:
                return ['%s = %s.wrapping_add(1);' % (s, self.paren(s))] if self.readable(v, path) else \
                    ['%s = %s;' % (s, e)]
            return ['%s = %s;' % (s, e)]
        return None

    def s_consume(self, d):
        r = self.r
        t = self.rtype(2)
        got = None
        for _ in range(4):
            got = self.find(t, 'move')
            if got:
                break
            # any movable place
            cands = []
            for v in self.visible():
                for path, pt, info in self.places(v):
                    if not self.copy(pt) and pt[0] not in ('Slice',):
                        cands.append(pt)
            if not cands:
                return None
            t = r.choice(cands)
        if not got:
            return None
        v, path, info = got
        s = self.render(v, path)
        c = r.randrange(9)
        if c == 0:
            # `let _ = p;` does not move
            return ['let _ = %s;' % s]
        self.note_use(v, path, 'move')
        if c == 1:
            n = self.fresh_var('_k')
            self.declare(n, t, False)
            return ['let %s = %s;' % (n, s)]
        if c == 2 and self.tr(t):
            return ['println!("{}", gname_impl(%s));' % s]
        if c == 3 and self.tr(t) and self.feat['dyn']:
            return ['println!("{}", geat(Box::new(%s)));' % s]
        if c == 4 and t[0] == 'Box' and self.tr(t[1]):
            return ['println!("{}", %s.eat());' % self.paren(s)]
        if c == 5 and t[0] == 'Dyn':
            return ['println!("{}", %s.eat());' % self.paren(s)]
        if c == 6 and r.random() < 0.3:
            return ['std::mem::forget(%s);' % s]
        if c == 7:
            return ['println!("{:?}", gid(%s));' % s]
        return ['drop(%s);' % s]

    def s_swap(self, d):
        r = self.r
        t = self.rtype(2)
        cands = []
        for v in self.visible():
            for path, pt, info in self.places(v):
                if pt[0] not in ('Slice', 'Ref', 'RefMut'):
                    cands.append(pt)
        if not cands:
            return None
        t = r.choice(cands)
        a = self.find(t, 'mutref')
        if not a:
            return None
        self.note_use(a[0], a[1], 'mut')
        b = self.find(t, 'mutref')
        sa = self.render(a[0], a[1])
        if not b:
            if r.random() < 0.5:
                return None
            # swap with a temporary: the old value is dropped at the end of the statement
            return ['std::mem::swap(&mut %s, &mut { %s });' % (sa, self.expr(t, 2, False))]
        self.note_use(b[0], b[1], 'mut')
        return ['%s(&mut %s, &mut %s);' % (r.choice(['std::mem::swap', 'mem::swap']), sa, self.render(b[0], b[1]))]

    def s_vecop(self, d):
        r = self.r
        cands = []
        for v in self.visible():
            for path, pt, info in self.places(v):
                if pt[0] == 'Vec':
                    cands.append(pt)
        if not cands:
            return None
        t = r.choice(cands)
        et = t[1]
        got = self.find(t, 'mutref')
        if not got:
            return None
        v, path, info = got
        self.note_use(v, path, 'mut')
        s = self.paren(self.render(v, path))
        c = r.randrange(12)
        if c == 0:
            return ['%s.push(%s);' % (s, self.expr(et, 2, True))]
        if c == 1:
            return ['%s.truncate(%d);' % (s, r.randint(0, 2))]
        if c == 2 and self.feat['closures']:
            return ['%s.retain(|x| gshow(x).len() %% %d != 0);' % (s, r.randint(2, 4))]
        if c == 3:
            return ['%s.insert(0, %s);' % (s, self.expr(et, 2, True))]
        if c == 4:
            return ['if !%s.is_empty() { println!("removed {:?}", %s.remove(0)); }' % (s, s)]
        if c == 5:
            return ['%s.reverse();' % s]
        if c == 6:
            return ['%s.clear();' % s]
        if c == 7:
            return ['%s.extend(%s);' % (s, self.vec_expr(t, 2, False))]
        if c == 8 and self.feat['closures'] and et[0] in INTS:
            return ['%s.sort_by_key(|x| std::cmp::Reverse(*x));' % s]
        if c == 9 and self.feat['closures']:
            return ['%s.iter_mut().for_each(|x| *x = %s);' % (s, self.closure_value(et, 1, [], 'cl_ref'))]
        if c == 10:
            return ['%s.swap(0, %s.len().saturating_sub(1).min(0));' % (s, s)] if False else \
                ['if %s.len() > 1 { %s.swap(0, 1); }' % (s, s)]
        if c == 11 and self.feat['closures'] and self.clone(et):
            return ['%s.dedup_by_key(|x| gshow(x).len());' % s]
        return ['%s.shrink_to_fit();' % s]

    def s_trcall(self, d):
        r = self.r
        its = [('D',), ('u32',), ('String',)] + [(a.kind, i) for i, a in enumerate(self.adts)]
        t = r.choice(its)
        c = r.randrange(6)
        if c in (0, 1):
            got = self.find(t, 'ref')
            if not got:
                got = self.find(('Dyn',), 'ref')
            if not got:
                return None
            v, path, info = got
            self.note_use(v, path, 'shr')
            s = self.render(v, path)
            if c == 0:
                return ['println!("{}", %s.name());' % self.paren(s)]
            if v.ty[0] != 'Dyn' and self.path_ty(v, path)[0] != 'Dyn':
                return ['println!("{}", gname(&%s));' % s]
            return ['println!("{}", %s.dflt());' % self.paren(s)]
        if c in (2, 3):
            got = self.find(t, 'mutref') or self.find(('Dyn',), 'mutref')
            if not got:
                return None
            v, path, info = got
            self.note_use(v, path, 'mut')
            s = self.render(v, path)
            if c == 2:
                return ['println!("poke {}", %s.poke(%d));' % (self.paren(s), r.randint(0, 9))]
            if self.path_ty(v, path)[0] == 'Dyn':
                return ['println!("poke {}", gpoke(&mut *%s, %d));' % (self.paren(s), r.randint(0, 9))]
            return ['println!("poke {}", gpoke(&mut %s, %d));' % (s, r.randint(0, 9))]
        if c == 4 and self.feat['dyn']:
            # a `&dyn Tr` / `&mut dyn Tr` in a block
            got = self.find(t, 'ref')
            if not got:
                return None
            v, path, info = got
            self.note_use(v, path, 'shr')
            n = self.fresh_var('r')
            return ['{', '    let %s: &dyn Tr = &%s;' % (n, self.render(v, path)),
                    '    println!("{} {:?} {}", %s.name(), %s, %s.dflt());' % (n, n, n), '}']
        got = self.find(t, 'mutref')
        if not got or not self.feat['dyn']:
            return None
        v, path, info = got
        self.note_use(v, path, 'mut')
        n = self.fresh_var('r')
        return ['{', '    let %s: &mut dyn Tr = &mut %s;' % (n, self.render(v, path)),
                '    println!("{} {}", %s.poke(%d), %s.name());' % (n, r.randint(1, 5), n), '}']

    def block_body(self, d, kind='block', pre=None, n=None, cond=True):
        """Statements in a new scope; returns indented lines. `cond`: the block may not run (or not to its end), so
        what it reinitializes stays maybe-moved after it."""
        snap = self.snapshot() if cond else None
        try:
            return self.block_body_inner(d, kind, pre, n)
        finally:
            if snap is not None:
                self.merge([snap])

    def block_body_inner(self, d, kind, pre, n):
        r = self.r
        sc = Scope(kind)
        self.scopes.append(sc)
        if pre:
            for name, t, mut in pre:
                sc.vars.append(Var(name, t, mut, sc))
        out = []
        for _ in range(n if n is not None else r.randint(1, 4)):
            out += self.stmt(d + 1)
        self.scopes.pop()
        if kind.startswith('cl_'):
            self.apply_captures(sc)
        return ['    ' + l for l in out], sc

    def s_if(self, d):
        r = self.r
        cond = self.bool_expr(2)
        snap = self.snapshot()
        a, _ = self.block_body(d)
        sa = self.snapshot()
        self.restore(snap)
        if r.random() < 0.6:
            b, _ = self.block_body(d)
            self.merge([sa])
            return ['if %s {' % cond] + a + ['} else {'] + b + ['}']
        self.merge([sa])
        return ['if %s {' % cond] + a + ['}']

    def s_block(self, d):
        b, _ = self.block_body(d, n=self.r.randint(1, 4), cond=False)
        return ['{'] + b + ['}']

    def s_loop(self, d):
        r = self.r
        c = r.randrange(6)
        snap = self.snapshot()
        self.in_loop += 1
        try:
            if c == 0 or c == 1:
                n = self.fresh_var('i')
                b, _ = self.block_body(d, 'loop', [(n, ('u32',), False)])
                brk = []
                if r.random() < 0.3:
                    brk = ['    if %s == %d { %s; }' % (n, r.randint(0, 2), r.choice(['break', 'continue']))]
                lines = ['for %s in 0..%du32 {' % (n, r.randint(0, 3))] + brk + b + ['}']
            elif c == 2:
                # by-value iteration over a Vec place (moves it), or a fresh Vec
                et = self.leaf() if r.random() < 0.5 else self.rtype(1)
                got = self.find(('Vec', et), 'move')
                if got:
                    v, path, info = got
                    src = self.render(v, path)
                    self.note_use(v, path, 'move')
                else:
                    src = self.vec_expr(('Vec', et), 2, False)
                n = self.fresh_var('x')
                b, _ = self.block_body(d, 'loop', [(n, et, False)])
                brk = []
                if r.random() < 0.3:
                    brk = ['    if %s { break; }' % self.r.choice(['true', 'false'])]
                lines = ['for %s in %s {' % (n, src)] + b + brk + ['}']
            elif c == 3:
                et = self.leaf()
                got = self.find(('Vec', et), 'ref')
                if not got:
                    got = None
                    for v in self.visible():
                        for path, pt, info in self.places(v):
                            if pt[0] == 'Vec' and self.readable(v, path) and not self.stmt_conflict(v, path, 'shr') \
                                    and self.capture_ok(v, path, 'ref'):
                                got = (v, path, info)
                                et = pt[1]
                                break
                        if got:
                            break
                if not got:
                    return None
                v, path, info = got
                self.note_use(v, path, 'shr')
                src = self.render(v, path)
                v.lock = 'shr' if v.lock is None else v.lock
                n = self.fresh_var('x')
                i = self.fresh_var('i')
                try:
                    b, _ = self.block_body(d, 'loop', [(n, ('Ref', et), False), (i, ('usize',), False)])
                finally:
                    v.lock = None
                lines = ['for (%s, %s) in %s.iter().enumerate() {' % (i, n, self.paren(src))] + b + ['}']
            elif c == 4:
                et = self.leaf()
                got = self.find(('Vec', et), 'mutref')
                if not got:
                    return None
                v, path, info = got
                self.note_use(v, path, 'mut')
                src = self.render(v, path)
                v.lock = 'mut'
                n = self.fresh_var('x')
                try:
                    b, _ = self.block_body(d, 'loop', [(n, ('RefMut', et), False)])
                finally:
                    v.lock = None
                lines = ['for %s in %s.iter_mut() {' % (n, self.paren(src))] + b + ['}']
            else:
                et = self.leaf() if r.random() < 0.6 else self.rtype(1)
                got = self.find(('Vec', et), 'mutref')
                if not got:
                    return None
                v, path, info = got
                self.note_use(v, path, 'mut')
                src = self.render(v, path)
                v.lock = 'mut'
                n = self.fresh_var('x')
                try:
                    b, _ = self.block_body(d, 'loop', [(n, et, False)])
                finally:
                    v.lock = None
                lines = ['while let Some(%s) = %s.pop() {' % (n, self.paren(src))] + b + ['}']
        finally:
            self.in_loop -= 1
        end = self.snapshot()
        self.merge([snap, end])
        return lines

    def s_closure(self, d):
        r = self.r
        c = r.randrange(7)
        cn = self.fresh_var('c')
        if c in (0, 1):
            # Fn closure with parameters, called twice; captures by reference
            pt = self.leaf()
            rt = self.rtype(1)
            pn = self.fresh_var('a')
            annot = r.random() < 0.5
            sc_lines, body = self.closure_block(d, 'cl_ref', [(pn, pt)], rt, typed=annot)
            sig = '|%s: %s| -> %s' % (pn, self.rs(pt), self.rs(rt)) if annot else '|%s: %s|' % (pn, self.rs(pt))
            self.pure += 1
            a1 = self.expr(pt, 1, True)
            a2 = self.expr(pt, 1, True)
            self.pure -= 1
            return ['{', '    let %s = %s {' % (cn, sig)] + sc_lines + ['        ' + body, '    };',
                                                                        '    println!("{:?}", %s(%s));' % (cn, a1),
                                                                        '    println!("{:?}", %s(%s));' % (cn, a2),
                                                                        '}']
        if c == 2:
            # FnMut closure assigning captured places
            sc_lines, body = self.closure_block(d, 'cl_mut', [], ('u32',), assigns=True)
            return ['{', '    let mut %s = || {' % cn] + sc_lines + ['        ' + body, '    };',
                                                                    '    println!("{:?}", %s());' % cn,
                                                                    '    println!("{:?}", %s());' % cn, '}']
        if c in (3, 5) and self.closure_kind('cl_move') != 'cl_move':
            c = 4
        if c == 3:
            # move closure: captured places are moved into it (and dropped with it)
            rt = self.rtype(1)
            sc_lines, body = self.closure_block(d, 'cl_move', [], rt)
            return ['{', '    let %s = move || {' % cn] + sc_lines + ['        ' + body, '    };',
                                                                     '    println!("{:?}", %s());' % cn, '}']
        if c == 4:
            # FnOnce: moves captured places inside
            rt = self.rtype(1)
            sc_lines, body = self.closure_block(d, 'cl_once', [], rt)
            return ['{', '    let mut %s = || {' % cn] + sc_lines + ['        ' + body, '    };',
                                                                '    println!("{:?}", %s());' % cn, '}']
        if c == 5 and self.feat['dyn']:
            # a boxed `dyn Fn` owning its captures
            rt = ('String',)
            pn = self.fresh_var('k')
            sc_lines, body = self.closure_block(d, 'cl_move', [(pn, ('u32',))], rt, typed=True)
            return ['{', '    let %s: Box<dyn Fn(u32) -> String> = Box::new(move |%s| {' % (cn, pn)] + sc_lines + \
                ['        ' + body, '    });', '    println!("{}", %s(1));' % cn, '    println!("{}", %s(2));' % cn,
                 '}']
        # passed to a generic fn taking `impl FnOnce`
        t = self.rtype(1)
        rt = self.rtype(1)
        arg = self.expr(t, 2, False)
        pn = self.fresh_var('a')
        sc_lines, body = self.closure_block(d, 'cl_once', [(pn, t)], rt)
        return ['println!("{:?}", gapply(%s, |%s: %s| {' % (arg, pn, self.rs(t))] + sc_lines + \
            ['        ' + body, '}));']

    def closure_block(self, d, kind, params, rt, assigns=False, typed=False):
        saved = (self.fn_ret, self.in_loop, self.ret_typed)
        self.fn_ret, self.in_loop, self.ret_typed = (rt, 'plain'), 0, typed
        try:
            return self.closure_block_inner(d, kind, params, rt, assigns, typed)
        finally:
            self.fn_ret, self.in_loop, self.ret_typed = saved

    def closure_block_inner(self, d, kind, params, rt, assigns, typed):
        sc = Scope(self.closure_kind(kind))
        self.scopes.append(sc)
        for pn, pt in params:
            sc.vars.append(Var(pn, pt, False, sc))
        out = []
        n = self.r.randint(0, 3)
        for _ in range(n):
            if assigns and self.r.random() < 0.6:
                s = self.stmt_assign_only(d + 1)
                if s:
                    out += s
                    continue
            out += self.stmt(d + 1)
        self.uses_stack.append([])
        body = self.expr(rt, 2, typed)
        self.uses_stack.pop()
        self.scopes.pop()
        self.apply_captures(sc)
        return ['        ' + l for l in out], body

    def stmt_assign_only(self, d):
        self.uses_stack.append([])
        try:
            return self.s_assign(d)
        finally:
            self.uses_stack.pop()

    def s_refblock(self, d):
        """A block holding a reference into a variable, used through it: the variable is locked meanwhile."""
        r = self.r
        cands = []
        for v in self.visible():
            if v.lock:
                continue
            for path, pt, info in self.places(v):
                if pt[0] not in ('Slice', 'Ref', 'RefMut'):
                    cands.append(pt)
        if not cands:
            return None
        t = r.choice(cands)
        mut = r.random() < 0.6
        got = self.find(t, 'mutref' if mut else 'ref')
        if not got:
            return None
        v, path, info = got
        if v.ty[0] in ('Ref', 'RefMut'):
            return None
        self.note_use(v, path, 'mut' if mut else 'shr')
        n = self.fresh_var('m' if mut else 'r')
        s = self.render(v, path)
        rt = ('RefMut' if mut else 'Ref', t)
        init = '&mut %s' % s if mut else '&%s' % s
        # a deref coercion at the `let`: `&mut Box<T>` to `&mut T`
        if t[0] == 'Box' and r.random() < 0.4:
            rt = ('RefMut' if mut else 'Ref', t[1])
        annot = r.random() < 0.7 or rt[1] != t
        old = v.lock
        v.lock = 'mut' if mut else 'shr'
        try:
            b, _ = self.block_body(d, 'block', [(n, rt, False)], n=r.randint(1, 4), cond=False)
        finally:
            v.lock = old
        head = '    let %s%s = %s;' % (n, (': ' + self.rs(rt)) if annot else '', init)
        return ['{', head] + b + ['}']

    def s_catch(self, d):
        rt = self.rtype(1)
        saved = (self.fn_ret, self.in_loop, self.ret_typed)
        self.fn_ret, self.in_loop, self.ret_typed = (rt, 'plain'), 0, True
        try:
            return self.catch_inner(d, rt)
        finally:
            self.fn_ret, self.in_loop, self.ret_typed = saved

    def catch_inner(self, d, rt):
        r = self.r
        sc = Scope('cl_once')
        self.scopes.append(sc)
        out = []
        for _ in range(r.randint(1, 4)):
            out += self.stmt(d + 1)
        panic = r.choice([
            'panic!("boom {}", %d);' % r.randint(0, 99),
            'let _ = Vec::<u32>::new()[%d];' % r.randint(0, 3),
            'let _ = None::<u32>.unwrap();',
            'assert_eq!(%d, %d, "ne");' % (r.randint(0, 2), r.randint(3, 5)),
            'let z = std::hint::black_box(%du8); let _ = 250u8 + z;' % r.randint(6, 9),
            'let z = std::hint::black_box(0u32); let _ = 7 / z;',
        ])
        if r.random() < 0.6:
            cond = r.choice(['true', 'false', self.bool_expr(1)])
            out.append('if %s { %s }' % (cond, panic))
        for _ in range(r.randint(0, 2)):
            out += self.stmt(d + 1)
        self.uses_stack.append([])
        tail = self.expr(rt, 2, True)
        self.uses_stack.pop()
        self.scopes.pop()
        self.apply_captures(sc)
        rn = self.fresh_var('res')
        lines = ['let %s = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> %s {' % (rn, self.rs(rt))]
        lines += ['    ' + l for l in out]
        lines += ['    ' + tail, '}));']
        lines += ['match %s {' % rn, '    Ok(v) => println!("ok {:?}", v),', '    Err(_) => println!("caught"),',
                  '}']
        return lines

    def s_coerce(self, d):
        r = self.r
        c = r.randrange(8)
        n = self.fresh_var('u')
        if c == 0:
            # array / Vec to slice
            et = self.leaf()
            for src in [('Arr', et, r.randint(1, 3)), ('Vec', et)]:
                got = self.find(src, 'ref')
                if got:
                    v, path, info = got
                    self.note_use(v, path, 'shr')
                    s = self.render(v, path)
                    return ['{', '    let %s: &[%s] = &%s;' % (n, self.rs(et), s),
                            '    println!("{} {:?} {:?}", %s.len(), %s.first(), %s);' % (n, n, n),
                            '    println!("{}", glen(%s));' % n, '}']
            return None
        if c == 1:
            # Box<[T; N]> to Box<[T]>, Vec<T> to Box<[T]>
            et = self.rtype(1)
            k = r.randint(1, 3)
            arr = '[%s]' % ', '.join(self.expr(et, 1, False) for _ in range(k))
            return ['{', '    let %s: Box<[%s]> = Box::new(%s);' % (n, self.rs(et), arr),
                    '    println!("{:?} {}", %s, %s.len());' % (n, n),
                    '    let %s2: Box<[%s]> = %s.into_vec().into_boxed_slice();' % (n, self.rs(et), n),
                    '    println!("{:?}", %s2);' % n, '}']
        if c == 2 and self.feat['dyn']:
            # value to Box<dyn Tr> / &dyn Tr; dropped through the vtable
            its = [('D',), ('u32',), ('String',)] + [(a.kind, i) for i, a in enumerate(self.adts)]
            it = r.choice(its)
            e = self.expr(it, 2, False)
            return ['{', '    let %s: Box<dyn Tr> = Box::new(%s);' % (n, e),
                    '    println!("{} {:?}", %s.name(), %s);' % (n, n), '}']
        if c == 3:
            # String / Vec deref to str / slice as a function argument; &mut to &
            got = self.find(('String',), 'ref')
            if got:
                v, path, info = got
                self.note_use(v, path, 'shr')
                s = self.render(v, path)
                return ['{', '    let %s: &str = &%s;' % (n, s),
                        '    println!("{} {}", %s.len(), %s);' % (n, n), '}']
            return None
        if c == 4:
            got = None
            t = self.rtype(1)
            got = self.find(t, 'mutref')
            if not got:
                return None
            v, path, info = got
            self.note_use(v, path, 'mut')
            s = self.render(v, path)
            return ['{', '    let %s: &mut %s = &mut %s;' % (n, self.rs(t), s),
                    '    let %s2: &%s = %s;' % (n, self.rs(t), n),
                    '    println!("{:?}", %s2);' % n, '}']
        if c == 5 and self.feat['rc'] and self.feat['dyn']:
            its = [('D',), ('u32',), ('String',)] + [(a.kind, i) for i, a in enumerate(self.adts)]
            it = r.choice(its)
            e = self.expr(it, 2, False)
            return ['{', '    let %s: Rc<dyn Tr> = Rc::new(%s);' % (n, e),
                    '    let %s2 = Rc::clone(&%s);' % (n, n),
                    '    println!("{} {} {:?}", %s.name(), Rc::strong_count(&%s2), %s2);' % (n, n, n), '}']
        if c == 6:
            # From / Into conversions decided by the annotation
            conv = r.choice([
                ('u64', '%su32' % r.randint(0, 99)), ('i64', '(%si32)' % r.randint(-9, 9)), ('u32', '%su8' % r.randint(0, 9)),
                ('String', '"%s"' % r.choice(WORDS)), ('Box<str>', '"%s"' % r.choice(WORDS)),
                ('Vec<u8>', '"%s"' % r.choice(WORDS)), ('Option<D>', 'D(%d)' % self.next_did()),
                ('Box<D>', 'D(%d)' % self.next_did()), ('Vec<D>', '[D(%d), D(%d)]' % (self.next_did(), self.next_did())),
                ('Rc<D>', 'D(%d)' % self.next_did()), ('Box<[u32]>', 'vec![1u32, 2, 3]'),
                ('String', "'c'"), ('Rc<str>', '"%s"' % r.choice(WORDS)),
            ])
            return ['{', '    let %s: %s = %s.into();' % (n, conv[0], conv[1]), '    println!("{:?}", %s);' % n, '}']
        if c == 7:
            # never-to-any and unit coercions in arms
            t = self.rtype(1)
            e = self.expr(t, 2, True)
            return ['{', '    let %s: %s = if %s { %s } else { return; };' % (n, self.rs(t), 'true', e),
                    '    println!("{:?}", %s);' % n, '}'] if self.fn_ret is None else None
        return None

    def next_did(self):
        self.did += 1
        return self.did

    def s_raw(self, d):
        r = self.r
        t = self.rtype(1)
        got = self.find(t, 'mutref')
        if not got:
            return None
        v, path, info = got
        if v.ty[0] in ('Ref', 'RefMut'):
            return None
        self.note_use(v, path, 'mut')
        s = self.render(v, path)
        n = self.fresh_var('p')
        old = v.lock
        v.lock = 'mut'
        try:
            self.pure += 1
            e = self.expr(t, 2, True)
            e2 = self.expr(t, 1, True)
            self.pure -= 1
        finally:
            v.lock = old
        c = r.randrange(4)
        if c == 0:
            return ['{', '    let %s: *mut %s = &mut %s;' % (n, self.rs(t), s),
                    '    unsafe {', '        *%s = %s;' % (n, e), '        println!("{:?}", *%s);' % n,
                    '        let old = std::ptr::replace(%s, %s);' % (n, e2), '        println!("{:?}", old);',
                    '    }', '}']
        if c == 1:
            return ['{', '    let %s = std::ptr::NonNull::from(&mut %s);' % (n, s),
                    '    unsafe {', '        *%s.as_ptr() = %s;' % (n, e), '        println!("{:?}", %s.as_ref());' % n,
                    '    }', '}']
        if c == 2:
            return ['{', '    let %s = &mut %s as *mut %s;' % (n, s, self.rs(t)),
                    '    let %s2 = %s as *const %s;' % (n, n, self.rs(t)),
                    '    unsafe {', '        let x = std::ptr::read(%s2);' % n, '        println!("{:?}", x);',
                    '        std::ptr::write(%s, %s);' % (n, e), '        drop(x);', '        println!("{:?}", &*%s2);' % n,
                    '    }', '}']
        return ['{', '    let %s: *const %s = &%s;' % (n, self.rs(t), s),
                '    let %s2: *const u8 = %s.cast();' % (n, n),
                '    println!("{}", %s2 == %s as *const u8);' % (n, n),
                '    unsafe { println!("{:?}", &*%s); }' % n, '}']

    def s_helper(self, d):
        r = self.r
        h = r.choice(self.helpers)
        name, params, ret, kind, generic = h
        typed = True
        if generic:
            # `T` is a type that is `Clone + Debug + Default` (the caller's own `T` too); named with a turbofish, or
            # inferred from the arguments (then they have no expected type)
            for _ in range(8):
                c = ('P',) if self.gparam and r.random() < 0.3 else self.rtype(1)
                if self.clone(c) and self.default(c) and not self.has_dyn(c):
                    break
            else:
                c = ('u32',)
            params = [(pn, self.subst(pt, c), mode) for pn, pt, mode in params]
            ret = self.subst(ret, c)
            if any(self.has_p(pt) for pn, pt, mode in h[1]) and r.random() < 0.4:
                typed = False
            else:
                name = '%s::<%s>' % (name, self.rs(c))
        a = self.args(params, 2, typed)
        if kind == 'plain':
            return ['println!("{:?}", %s(%s));' % (name, a)]
        if r.random() < 0.5 or d >= 3:
            return ['println!("{:?}", %s(%s));' % (name, a)]
        n = self.fresh_var('v')
        if kind == 'opt':
            pat = 'Some(%s)' % n
        else:
            pat = 'Ok(%s)' % n
        sc_out, _ = self.block_body(d, 'block', [(n, ret, False)], n=r.randint(0, 2))
        return ['if let %s = %s(%s) {' % (pat, name, a), '    println!("{:?}", %s);' % n] + sc_out + ['}']

    def s_early(self, d):
        if self.fn_ret is None:
            return None
        ret, kind = self.fn_ret
        cond = self.bool_expr(2)
        self.uses_stack.append([])
        snap = self.snapshot()
        e = self.expr(ret, 2, self.ret_typed)
        self.restore(snap)  # a return leaves: nothing after it sees its moves
        self.uses_stack.pop()
        if kind == 'opt':
            e = 'Some(%s)' % e if self.r.random() < 0.6 else 'None'
        elif kind == 'res':
            e = 'Ok(%s)' % e if self.r.random() < 0.5 else 'Err(String::from("early"))'
        return ['if %s {' % cond, '    return %s;' % e, '}']

    def s_try(self, d):
        r = self.r
        ret, kind = self.fn_ret
        t = self.rtype(1)
        n = self.fresh_var('q')
        if kind == 'opt':
            e = self.expr(('Opt', t), 2, False)
        else:
            e = self.expr(('Res', t), 2, False) if r.random() < 0.6 else \
                '%s.ok_or_else(|| String::from("none"))' % self.paren(self.expr(('Opt', t), 2, False))
        self.declare(n, t, False)
        return ['let %s = %s?;' % (n, e)]

    def s_pattern(self, d):
        r = self.r
        c = r.randrange(6)
        if c == 0:
            # tuple destructuring of a place: moves the bound parts only
            cands = []
            for v in self.visible():
                for path, pt, info in self.places(v):
                    if pt[0] == 'Tup' and len(pt[1]) >= 2:
                        cands.append(pt)
            t = r.choice(cands) if cands else ('Tup', (self.rtype(1), self.rtype(1)))
            got = self.find(t, 'move') if not self.copy(t) else self.find(t, 'copy')
            names = []
            pats = []
            binds = []
            for i, et in enumerate(t[1]):
                if r.random() < 0.3:
                    pats.append('_')
                    continue
                nm = self.fresh_var('b')
                names.append(nm)
                pats.append(nm)
                binds.append((i, nm, et))
            if got:
                v, path, info = got
                src = self.render(v, path)
                for i, nm, et in binds:
                    sub = path + (('t', i),)
                    self.note_use(v, sub, 'copy' if self.copy(et) else 'move')
            else:
                src = self.expr(t, 2, False)
            for i, nm, et in binds:
                self.declare(nm, et, False)
            pat = '(%s%s)' % (', '.join(pats), ',' if len(pats) == 1 else '')
            return ['let %s = %s;' % (pat, src)]
        if c == 1:
            # struct pattern with `..`: the bound fields move, the rest stays (place) or drops (temporary)
            ss = [i for i, a in enumerate(self.adts) if a.kind == 'S' and not a.tuple]
            if not ss:
                return None
            i = r.choice(ss)
            a = self.adts[i]
            t = ('S', i)
            got = self.find(t, 'move') if not a.copy else None
            fs = r.sample(a.fields, r.randint(1, len(a.fields)))
            if a.drop:
                fs = [(f, ft) for f, ft in fs if self.copy(ft)]
                if not fs:
                    return None
            binds = []
            for f, ft in fs:
                nm = self.fresh_var('b')
                binds.append((f, nm, ft))
            if got and r.random() < 0.6:
                v, path, info = got
                ok = True
                for f, nm, ft in binds:
                    sub = path + (('f', f),)
                    if not self.readable(v, sub):
                        ok = False
                if not ok:
                    return None
                src = self.render(v, path)
                for f, nm, ft in binds:
                    self.note_use(v, path + (('f', f),), 'copy' if self.copy(ft) else 'move')
            else:
                src = self.expr(t, 2, False)
            for f, nm, ft in binds:
                self.declare(nm, ft, False)
            rest = ', ..' if len(binds) < len(a.fields) else ''
            return ['let %s { %s%s } = %s;' % (a.name, ', '.join('%s: %s' % (f, nm) for f, nm, ft in binds), rest, src)]
        if c == 2:
            # array destructuring
            et = self.rtype(1)
            k = r.randint(1, 3)
            t = ('Arr', et, k)
            got = self.find(t, 'move') if not self.copy(t) else None
            if got:
                v, path, info = got
                self.note_use(v, path, 'move')
                src = self.render(v, path)
            else:
                src = self.expr(t, 2, False)
            names = [self.fresh_var('b') for _ in range(k)]
            if k >= 2 and r.random() < 0.5:
                pat = '[%s, ..]' % names[0]
                self.declare(names[0], et, False)
            else:
                pat = '[%s]' % ', '.join(names)
                for nm in names:
                    self.declare(nm, et, False)
            return ['let %s = %s;' % (pat, src)]
        if c == 3:
            # let-else
            t = self.rtype(1)
            e = self.expr(('Opt', t), 2, False)
            nm = self.fresh_var('b')
            if self.fn_ret is not None:
                ret, kind = self.fn_ret
                if kind == 'opt':
                    els = 'return None;'
                elif kind == 'res':
                    els = 'return Err(String::from("else"));'
                else:
                    self.uses_stack.append([])
                    snap = self.snapshot()
                    els = 'return %s;' % self.expr(ret, 1, self.ret_typed)
                    self.restore(snap)
                    self.uses_stack.pop()
            elif self.in_loop:
                els = r.choice(['continue;', 'break;'])
            else:
                els = 'return;'
            self.declare(nm, t, r.random() < 0.3)
            mut = 'mut ' if self.scopes[-1].vars[-1].mut else ''
            if e.endswith('}'):
                e = '(%s)' % e
            return ['let Some(%s%s) = %s else { %s };' % (mut, nm, e, els)]
        if c >= 4 and d >= 3:
            return None
        if c == 4:
            # if let on a place by reference, then by value
            t = self.rtype(1)
            got = self.find(('Opt', t), 'ref')
            if not got:
                return None
            v, path, info = got
            self.note_use(v, path, 'shr')
            nm = self.fresh_var('b')
            s = self.render(v, path)
            old = v.lock
            v.lock = 'shr'
            try:
                b, _ = self.block_body(d, 'block', [(nm, ('Ref', t), False)], n=r.randint(1, 2))
            finally:
                v.lock = old
            return ['if let Some(%s) = &%s {' % (nm, s)] + b + ['}']
        return self.s_match(d)

    def pattern_for(self, t, binds, by_ref, depth=0):
        """A refutable or binding pattern for a value of type `t`; appends (name, type) to `binds`."""
        r = self.r
        k = t[0]
        wrap = (lambda x: ('Ref', x)) if by_ref == 'shr' else (lambda x: ('RefMut', x)) if by_ref == 'mut' else \
            (lambda x: x)
        if depth > 2 or r.random() < 0.2:
            if r.random() < 0.5:
                return '_'
            nm = self.fresh_var('b')
            binds.append((nm, wrap(t) if not self.copy(t) or by_ref else t))
            return nm
        if k in INTS:
            lo, hi = LIT_RANGE[k]
            a = r.randint(lo, hi)
            c = r.randrange(3)
            if c == 0:
                return str(a)
            b = min(hi, a + r.randint(0, 50))
            if c == 1:
                return '%d..=%d' % (a, b)
            nm = self.fresh_var('b')
            binds.append((nm, wrap(t) if by_ref else t))
            return '%s @ %d..=%d' % (nm, a, b)
        if k == 'bool':
            return r.choice(['true', 'false'])
        if k == 'char':
            c = r.randrange(3)
            if c == 0:
                return "'%s'" % r.choice('abxQ0')
            if c == 1:
                return "'a'..='m'"
        if k == 'f64':
            nm = self.fresh_var('b')
            binds.append((nm, wrap(t) if by_ref else t))
            return nm
        if k == 'Opt':
            if r.random() < 0.3:
                return 'None'
            return 'Some(%s)' % self.pattern_for(t[1], binds, by_ref, depth + 1)
        if k == 'Res':
            if r.random() < 0.3:
                nm = self.fresh_var('b')
                binds.append((nm, wrap(('String',))))
                return 'Err(%s)' % nm
            return 'Ok(%s)' % self.pattern_for(t[1], binds, by_ref, depth + 1)
        if k == 'Tup':
            ps = [self.pattern_for(x, binds, by_ref, depth + 1) for x in t[1]]
            return '(%s%s)' % (', '.join(ps), ',' if len(ps) == 1 else '')
        if k == 'D':
            nm = self.fresh_var('b')
            binds.append((nm, wrap(('u32',)) if by_ref else ('u32',)))
            return 'D(%s)' % nm
        if k == 'E':
            a = self.adts[t[1]]
            vn, vk, fs = r.choice(a.variants)
            if vk == 'unit':
                return '%s::%s' % (a.name, vn)
            if vk == 'tuple':
                return '%s::%s(%s)' % (a.name, vn, ', '.join(self.pattern_for(ft, binds, by_ref, depth + 1) for _, ft in fs))
            return '%s::%s { %s }' % (a.name, vn, ', '.join('%s: %s' % (f, self.pattern_for(ft, binds, by_ref, depth + 1))
                                                           for f, ft in fs))
        if k == 'S':
            a = self.adts[t[1]]
            if a.drop and not by_ref:
                return '_'
            if a.tuple:
                return '%s(%s)' % (a.name, ', '.join(self.pattern_for(ft, binds, by_ref, depth + 1) for _, ft in a.fields))
            fs = r.sample(a.fields, r.randint(1, len(a.fields)))
            rest = ', ..' if len(fs) < len(a.fields) else ''
            return '%s { %s%s }' % (a.name, ', '.join('%s: %s' % (f, self.pattern_for(ft, binds, by_ref, depth + 1))
                                                      for f, ft in fs), rest)
        if k == 'Arr':
            if t[2] >= 2 and r.random() < 0.3:
                return '[%s, ..]' % self.pattern_for(t[1], binds, by_ref, depth + 1)
            return '[%s]' % ', '.join(self.pattern_for(t[1], binds, by_ref, depth + 1) for _ in range(t[2]))
        nm = self.fresh_var('b')
        binds.append((nm, wrap(t) if (not self.copy(t) or by_ref) else t))
        return nm

    def s_match(self, d):
        r = self.r
        cands = []
        for v in self.visible():
            for path, pt, info in self.places(v):
                if pt[0] in ('E', 'Opt', 'Res', 'Tup') or pt[0] in INTS:
                    cands.append(pt)
        t = r.choice(cands) if cands and r.random() < 0.8 else self.rtype(2)
        mode = r.choice(['val', 'val', 'shr', 'mut', 'tmp'])
        v = None
        if mode == 'val':
            got = self.find(t, 'copy' if self.copy(t) else 'move')
        elif mode == 'shr':
            got = self.find(t, 'ref')
        elif mode == 'mut':
            got = self.find(t, 'mutref')
        else:
            got = None
        if got and any(st[0] == 'box' for st in got[1]):
            # a match reads through the box: it must not be partly moved
            v, path, info = got
            cut = [i for i, st in enumerate(path) if st[0] == 'box'][0]
            if not self.readable(v, path[:cut + 1]):
                got = None
        if got:
            v, path, info = got
            s = self.render(v, path)
            if mode == 'val' and not self.copy(t):
                # the arms may move parts of it: count all of it as moved
                self.note_use(v, path, 'move')
            else:
                self.note_use(v, path, {'val': 'copy', 'shr': 'shr', 'mut': 'mut'}[mode])
            scrut = {'val': s, 'shr': '&%s' % s, 'mut': '&mut %s' % s}[mode]
        else:
            mode = 'val'
            scrut = self.expr(t, 2, False)
            if '{' in scrut:
                scrut = '(%s)' % scrut
        by_ref = {'shr': 'shr', 'mut': 'mut'}.get(mode)
        old = v.lock if v else None
        if v and mode in ('shr', 'mut'):
            v.lock = mode
        snap = self.snapshot()
        ends = []
        arms = []
        try:
            for i in range(r.randint(1, 3)):
                self.restore(snap)
                binds = []
                pat = self.pattern_for(t, binds, by_ref)
                guard = ''
                if binds and r.random() < 0.3:
                    # the guard sees the bindings by reference
                    bn, bt = binds[0]
                    if bt[0] in INTS:
                        guard = ' if %s %% 2 == 0' % bn
                    elif bt[0] == 'Ref' and bt[1][0] in INTS:
                        guard = ' if *%s %% 2 == 1' % bn
                    else:
                        guard = ' if gshow(&%s).len() > %d' % (bn, r.randint(1, 8))
                body, _ = self.block_body(d, 'block', [(bn, bt, False) for bn, bt in binds], n=r.randint(0, 2))
                obs = ['    println!("arm %d {:?}", %s);' % (i, bn) for bn, bt in binds[:2]]
                arms.append(['    %s%s => {' % (pat, guard)] + ['    ' + l for l in obs + body] + ['    }'])
                ends.append(self.snapshot())
            self.restore(snap)
            body, _ = self.block_body(d, 'block', n=r.randint(0, 1))
            arms.append(['    _ => {'] + ['    ' + l for l in body] + ['    }'])
            ends.append(self.snapshot())
            self.merge(ends)
        finally:
            if v:
                v.lock = old
        lines = ['match %s {' % scrut]
        for a in arms:
            lines += a
        lines.append('}')
        return lines

    def any_place(self, pred, need):
        """A usable place whose type satisfies `pred` (`find` over the types present)."""
        tys = []
        for v in self.visible():
            if v.lock == 'mut':
                continue
            for path, pt, info in self.places(v):
                if pred(pt) and pt not in tys:
                    tys.append(pt)
        self.r.shuffle(tys)
        for t in tys[:4]:
            got = self.find(t, need)
            if got:
                return got, t
        return None, None

    def s_stdops(self, d):
        """Library operations on a place: iterator adaptors, slice and string methods, `Option` combinators."""
        r = self.r
        c = r.randrange(4)
        lbl = self.obs_label()
        if c == 0:
            got, t = self.any_place(lambda t: t[0] == 'Vec', 'ref')
            if not got:
                return None
            v, path, info = got
            self.note_use(v, path, 'shr')
            x = self.paren(self.render(v, path))
            et = t[1]
            ops = ['%s.iter().rev().take(2).collect::<Vec<_>>()', '%s.iter().enumerate().map(|(i, x)| (i, gshow(x))).collect::<Vec<_>>()',
                   '%s.iter().zip(%s.iter().skip(1)).count()', '%s.windows(2).map(|w| w.len()).sum::<usize>()',
                   '%s.chunks(2).map(|c| gshow(c)).collect::<Vec<_>>()', '%s.iter().position(|x| gshow(x).len() > 3)',
                   '%s.iter().max_by_key(|x| gshow(x).len())', '%s.first().zip(%s.last())', '%s.split_first()',
                   '%s.iter().step_by(2).collect::<Vec<_>>()', '%s.iter().min_by_key(|x| gshow(x))',
                   '%s.iter().scan(0usize, |s, x| { *s += gshow(x).len(); Some(*s) }).collect::<Vec<_>>()',
                   '%s.iter().flat_map(|x| gshow(x).into_bytes()).filter(|b| *b == 32).count()',
                   '%s.iter().map(|x| gshow(x)).collect::<Vec<_>>().join("|")', '%s.iter().rev().skip_while(|x| gshow(x).len() < 4).count()',
                   '%s.split_at(%s.len() / 2)', '%s.iter().take_while(|x| gshow(x).len() < 5).count()',
                   '%s.iter().peekable().peek().map(|x| gshow(x))', '%s.concat_check()']
            if et[0] in INTS:
                k = et[0]
                ops += ['%%s.iter().fold(0%s, |a, b| a.wrapping_add(*b))' % k, '%s.iter().copied().max()',
                        '{ let mut w = %s.clone(); w.sort(); w }', '{ let mut w = %s.clone(); w.sort_unstable_by(|a, b| b.cmp(a)); w }',
                        '%%s.contains(&%s)' % self.lit_int(k, False), '%s.iter().copied().filter(|x| x %% 2 == 0).collect::<Vec<_>>()',
                        '{ let mut w = %%s.clone(); w.sort(); w.binary_search(&%s) }' % self.lit_int(k, False)]
            op = r.choice(ops)
            if op == '%s.concat_check()':
                op = '%s.iter().map(|x| gshow(x)).collect::<String>()'
            return ['println!("%s {:?}", %s);' % (lbl, op.replace('%s', x))]
        if c == 1:
            got, t = self.any_place(lambda t: t == ('String',), 'ref')
            if not got:
                return None
            v, path, info = got
            self.note_use(v, path, 'shr')
            x = self.paren(self.render(v, path))
            ops = ['%s.chars().rev().collect::<String>()', '%s.split(\'a\').collect::<Vec<_>>()', '%s.to_uppercase()',
                   '%s.replace("z", "xy")', '%s.char_indices().filter(|(i, c)| i % 2 == 0 && *c != \'q\').count()',
                   '%s.repeat(2)', '%s.trim_start_matches(\'h\')', '%s.find(\'l\')', '%s.bytes().map(|b| b as u32).sum::<u32>()',
                   'format!("{:>9}|{:-<7}|{:^5}|", %s, %s, %s)', '%s.split_whitespace().count()', '%s.starts_with("he")',
                   '%s.chars().filter(|c| c.is_alphabetic()).map(|c| c.to_ascii_uppercase()).collect::<String>()',
                   '%s.len().checked_sub(3)', '%s.get(1..).unwrap_or("-")', '%s.as_bytes().iter().rev().copied().collect::<Vec<u8>>()']
            return ['println!("%s {:?}", %s);' % (lbl, r.choice(ops).replace('%s', x))]
        if c == 2:
            mut = r.random() < 0.4
            got, t = self.any_place(lambda t: t[0] == 'Opt', 'mutref' if mut else 'ref')
            if not got:
                return None
            v, path, info = got
            self.note_use(v, path, 'mut' if mut else 'shr')
            x = self.paren(self.render(v, path))
            et = t[1]
            if mut:
                e = self.expr(et, 1, True)
                ops = ['%%s.get_or_insert_with(|| %s)' % e, '%%s.replace(%s)' % e, '%s.take()', '%s.as_mut().map(|x| gshow(x))',
                       '%%s.insert(%s)' % e]
                return ['println!("%s {:?}", %s);' % (lbl, r.choice(ops).replace('%s', x))]
            ops = ['%s.as_ref().map(|x| gshow(x))', '%s.as_ref().map_or(0, |x| gshow(x).len())',
                   '%s.as_ref().is_some_and(|x| gshow(x).len() > 2)', '%s.as_ref().filter(|x| gshow(x).len() > 3)',
                   '%s.iter().count()', '%s.as_ref().and_then(|x| gshow(x).chars().next())', '%s.as_ref().ok_or("none")',
                   '%s.as_ref().xor(None)', '%s.as_ref().zip(Some(3))']
            return ['println!("%s {:?}", %s);' % (lbl, r.choice(ops).replace('%s', x))]
        got, t = self.any_place(lambda t: t[0] == 'Vec', 'mutref')
        if not got:
            return None
        v, path, info = got
        self.note_use(v, path, 'mut')
        x = self.paren(self.render(v, path))
        ops = ['if !%s.is_empty() { %s.rotate_left(1); }', 'println!("%s {:?}", %s.drain(..%s.len() / 2).count());' % (lbl, '%s', '%s'),
               'println!("%s {:?}", %s.split_off(%s.len() / 2));' % (lbl, '%s', '%s'), '%s.retain_mut(|x| gshow(x).len() % 3 != 1);',
               'println!("%s {:?}", %s.iter_mut().rev().map(|x| gshow(x)).last());' % (lbl, '%s'),
               '%s.sort_by_key(|x| gshow(x));', 'println!("%s {:?}", %s.pop());' % (lbl, '%s'),
               'if %s.len() > 2 { %s.swap_remove(1); }', '%s.truncate(%s.len().min(2));']
        return [r.choice(ops).replace('%s', x)]

    def s_collections(self, d):
        """A `BTreeMap` / `VecDeque` / `BinaryHeap` filled from expressions; dropped at the block's end."""
        r = self.r
        et = self.rtype(1)
        n = self.fresh_var('m')
        c = r.randrange(3)
        lines = ['{']
        if c == 0:
            lines.append('    let mut %s = std::collections::BTreeMap::new();' % n)
            for _ in range(r.randint(1, 4)):
                lines.append('    println!("{:?}", %s.insert(%du32, %s));' % (n, r.randint(0, 3), self.expr(et, 2, False)))
            lines.append('    println!("{:?} {:?}", %s.remove(&%du32), %s.first_key_value());' % (n, r.randint(0, 3), n))
            lines.append('    println!("{:?}", %s.iter().map(|(k, v)| (k, gshow(v))).collect::<Vec<_>>());' % n)
        elif c == 1:
            lines.append('    let mut %s = std::collections::VecDeque::new();' % n)
            for _ in range(r.randint(1, 4)):
                lines.append('    %s.%s(%s);' % (n, r.choice(['push_back', 'push_front']), self.expr(et, 2, False)))
            lines.append('    println!("{:?} {:?}", %s.pop_front(), %s.len());' % (n, n))
            lines.append('    %s.rotate_left(%s.len() / 2);' % (n, n))
            lines.append('    println!("{:?}", %s);' % n)
        else:
            lines.append('    let mut %s = std::collections::BinaryHeap::new();' % n)
            for _ in range(r.randint(1, 5)):
                lines.append('    %s.push((%du32, %s));' % (n, r.randint(0, 9), self.expr(('String',), 1, False)))
            lines.append('    println!("{:?} {:?}", %s.pop(), %s.peek());' % (n, n))
            lines.append('    println!("{:?}", %s.into_sorted_vec());' % n)
        lines.append('}')
        return lines

    def s_fnptr(self, d):
        r = self.r
        n = self.fresh_var('f')
        c = r.randrange(3)
        if c == 0:
            return ['{', '    let %s: fn(u32) -> u32 = |x| x.wrapping_mul(%d);' % (n, r.randint(1, 9)),
                    '    let %s2: [fn(u32) -> u32; 2] = [%s, fp_inc];' % (n, n),
                    '    println!("{} {}", %s2[0](%d), %s2[1](%d));' % (n, r.randint(0, 9), n, r.randint(0, 9)), '}']
        if c == 1:
            return ['{', '    let %s: fn(&D) -> String = fp_show;' % n,
                    '    let d = D(%d);' % self.next_did(), '    println!("{}", %s(&d));' % n, '}']
        return ['{', '    let %s = if %s { fp_inc as fn(u32) -> u32 } else { |x| x + 1 };' % (n, self.bool_expr(1)),
                '    println!("{}", gapply(%d, %s));' % (r.randint(0, 50), n), '}']

    def s_method(self, d):
        """Inherent methods of user structs: by-value receivers that are parts of locals (`x.a = x.a.with_b(..)`),
        `&mut self` swaps and `self`-consuming getters."""
        r = self.r
        ss = [i for i, a in enumerate(self.adts) if a.kind == 'S']
        if not ss:
            return None
        i = r.choice(ss)
        a = self.adts[i]
        t = ('S', i)
        c = r.randrange(4)
        f, ft = r.choice(a.fields)
        if c == 0:
            got = self.find(t, 'assign')
            if not got or not self.readable(got[0], got[1]):
                return None
            v, path, info = got
            if not info['movable'] or not self.can_move_var(v) or v.lock or self.copy(t):
                return None
            s = self.render(v, path)
            self.note_use(v, path, 'move')
            e = self.expr(ft, 2, True)
            v.moved = [m for m in v.moved if not is_prefix(path, m)]
            return ['%s = %s.with_%s(%s);' % (s, self.paren(s), f, e)]
        if c == 1:
            got = self.find(t, 'mutref')
            if not got:
                return None
            v, path, info = got
            self.note_use(v, path, 'mut')
            s = self.render(v, path)
            e = self.expr(ft, 2, True)
            return ['println!("swapped {:?}", %s.swap_%s(%s));' % (self.paren(s), f, e)]
        if c == 2 and not a.drop:
            got = self.find(t, 'move') if not a.copy else self.find(t, 'copy')
            if not got:
                return None
            v, path, info = got
            self.note_use(v, path, 'copy' if a.copy else 'move')
            s = self.render(v, path)
            return ['println!("took {:?}", %s.take_%s());' % (self.paren(s), f)]
        got = self.find(t, 'ref')
        if not got:
            return None
        v, path, info = got
        self.note_use(v, path, 'shr')
        return ['println!("{}", %s.peek());' % self.paren(self.render(v, path))]

    # ---------------------------------------------------------------- program
    def gen_fn(self, name, nstmts):
        self.scopes = [Scope('fn')]
        self.fn_ret = None
        self.budget = 600
        body = []
        for _ in range(nstmts):
            body += self.stmt(0)
        return ['fn %s() {' % name, '    println!("-- %s");' % name] + ['    ' + l for l in body] + ['}']

    def program(self):
        r = self.r
        self.gen_adts()
        out = ['// fuzz seed %d edition %s' % (self.seed, self.edition)]
        out += PRELUDE.strip('\n').split('\n')
        out += self.emit_adts()
        if self.feat['helpers']:
            for i in range(r.randint(1, 4)):
                out += self.gen_helper(i)
        nf = r.randint(2, 5)
        for i in range(nf):
            out += self.gen_fn('f%d' % i, r.randint(6, 16))
        main = ['fn main() {']
        for i in range(nf):
            main.append('    f%d();' % i)
        if self.feat['panic_main'] and r.random() < 0.1:
            main.append('    let _last = D(%d);' % self.next_did())
            main.append('    panic!("end");')
        main.append('}')
        out += main
        return '\n'.join(out) + '\n'


PRELUDE = r'''
#![allow(warnings)]
use std::fmt::Debug;
use std::mem;
use std::rc::Rc;

#[derive(Debug, Clone, Default, PartialEq)]
struct D(u32);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

trait Tr: Debug {
    fn name(&self) -> String;
    fn poke(&mut self, k: u32) -> u32;
    fn eat(self: Box<Self>) -> String;
    fn dflt(&self) -> u32 {
        7
    }
}
impl Tr for D {
    fn name(&self) -> String {
        format!("D{}", self.0)
    }
    fn poke(&mut self, k: u32) -> u32 {
        self.0 = self.0.wrapping_add(k);
        self.0
    }
    fn eat(self: Box<Self>) -> String {
        format!("ate D{}", self.0)
    }
}
impl Tr for u32 {
    fn name(&self) -> String {
        format!("u{}", self)
    }
    fn poke(&mut self, k: u32) -> u32 {
        *self = self.wrapping_mul(k);
        *self
    }
    fn eat(self: Box<Self>) -> String {
        format!("ate u{}", self)
    }
    fn dflt(&self) -> u32 {
        *self % 5
    }
}
impl Tr for String {
    fn name(&self) -> String {
        self.clone()
    }
    fn poke(&mut self, k: u32) -> u32 {
        self.push_str("+");
        self.len() as u32 + k
    }
    fn eat(self: Box<Self>) -> String {
        *self + "!"
    }
}

fn gid<T>(x: T) -> T {
    x
}
fn gpick<T>(c: bool, a: T, b: T) -> T {
    if c { a } else { b }
}
fn gbox<T>(x: T) -> Box<T> {
    Box::new(x)
}
fn gunbox<T>(b: Box<T>) -> T {
    *b
}
fn gdup<T: Clone>(x: &T) -> (T, T) {
    (x.clone(), x.clone())
}
fn gswap<A, B>(p: (A, B)) -> (B, A) {
    (p.1, p.0)
}
fn gshow<T: Debug + ?Sized>(x: &T) -> String {
    format!("{:?}", x)
}
fn gdef<T: Default>() -> T {
    T::default()
}
fn gapply<T, R, F: FnOnce(T) -> R>(x: T, f: F) -> R {
    f(x)
}
fn glen<T>(s: &[T]) -> usize {
    s.len()
}
fn gfirst<T: Clone>(s: &[T]) -> Option<T> {
    s.first().cloned()
}
fn gname(x: &dyn Tr) -> String {
    x.name()
}
fn gname_impl(x: impl Tr) -> String {
    x.name()
}
fn geat(b: Box<dyn Tr>) -> String {
    b.eat()
}
fn gpoke<T: Tr + ?Sized>(x: &mut T, k: u32) -> u32 {
    x.poke(k)
}
fn gok<T>(o: Option<T>) -> Result<T, String> {
    let v = o.ok_or_else(|| String::from("none"))?;
    Ok(v)
}
fn fp_inc(x: u32) -> u32 {
    x.wrapping_add(1)
}
fn fp_show(d: &D) -> String {
    format!("{:?}", d)
}
'''


def main():
    args = sys.argv[1:]
    profile = 'all'
    edition = None
    if '--profile' in args:
        i = args.index('--profile')
        profile = args[i + 1]
        del args[i:i + 2]
    if '--edition' in args:
        i = args.index('--edition')
        edition = args[i + 1]
        del args[i:i + 2]
    seed = int(args[0]) if args else 0
    sys.stdout.write(Gen(seed, profile, edition).program())


if __name__ == '__main__':
    main()
