//! Reading canonical forms back (`canon.rs`): into an interner whose prefix the form was written against (`decanon`), or,
//! with the old ids and defs named another way (`OldsIn`), into another world's (`prior.rs`).

use super::*;

/// How a form's old ids and defs are read into an interner (`Olds`'s other side).
pub(crate) trait OldsIn {
    fn ty(&mut self, tcx: &mut Tcx, t: u32) -> Option<u32>;
    fn list(&mut self, tcx: &mut Tcx, l: u32, lk: Lk) -> Option<u32>;
    fn def(&mut self, d: u32) -> u32;
}

/// Into an interner whose prefix the form was written against: old ids are its own.
struct Same;

impl OldsIn for Same {
    fn ty(&mut self, _: &mut Tcx, t: u32) -> Option<u32> {
        Some(t)
    }

    fn list(&mut self, _: &mut Tcx, l: u32, _: Lk) -> Option<u32> {
        Some(l)
    }

    fn def(&mut self, d: u32) -> u32 {
        d
    }
}

/// Reads canonical forms (`canon_key`) back.
struct Rd<'a, 'f, 'm, M: OldsIn> {
    tcx: &'a mut Tcx,
    f: &'f [u32],
    i: usize,
    m: &'m mut M,
    /// The types spelled out so far, in the order they were finished (`tag::AGAIN`).
    again: Vec<u32>,
}

impl<M: OldsIn> Rd<'_, '_, '_, M> {
    /// The old list (`OLD_POOL` read) that follows, read as `lk`.
    fn old(&mut self, lk: Lk) -> Option<u32> {
        let w = self.word()?;
        self.m.list(self.tcx, w, lk)
    }

    fn word(&mut self) -> Option<u32> {
        let w = *self.f.get(self.i)?;
        self.i += 1;
        Some(w)
    }

    fn peek(&self) -> Option<u32> {
        self.f.get(self.i).copied()
    }

    fn arg(&mut self, d: u32) -> Option<u32> {
        match self.peek()? {
            tag::OLD_POOL | tag::CONST => Some(CONST_TAG | self.konst(d)?),
            _ => self.ty(d),
        }
    }

    fn ty(&mut self, d: u32) -> Option<u32> {
        if d > MAX_DEPTH + 1 {
            return None;
        }
        match self.word()? {
            tag::OLD_TY => {
                let w = self.word()?;
                self.m.ty(self.tcx, w)
            }
            tag::AGAIN => {
                let n = self.word()?;
                self.again.get(n as usize).copied()
            }
            tag::TY => {
                let k = self.word()?;
                let (a, b) = match k {
                    tk::FOREIGN => {
                        let a = self.word()?;
                        (self.m.def(a), self.word()?)
                    }
                    tk::BOOL..=tk::FLOAT | tk::PARAM | tk::INFER | tk::ERROR => (self.word()?, self.word()?),
                    tk::TUPLE => (self.list(d)?, self.word()?),
                    tk::ARRAY => {
                        let e = self.arg(d + 1)?;
                        let c = if self.peek()? == 0 {
                            self.i += 1;
                            0
                        } else {
                            self.konst(d + 1)?
                        };
                        (e, c)
                    }
                    tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => (self.arg(d + 1)?, self.word()?),
                    tk::FN_DEF
                    | tk::CLOSURE
                    | tk::ADT
                    | tk::ALIAS_PROJ
                    | tk::ALIAS_OPAQUE
                    | tk::ALIAS_INHERENT
                    | tk::ALIAS_FREE => {
                        let a = self.word()?;
                        (self.m.def(a), self.list(d)?)
                    }
                    tk::FN_PTR => (self.fn_sig(d)?, self.words()?),
                    tk::DYN => (self.dyn_list(d)?, self.words()?),
                    _ => return None,
                };
                let t = self.tcx.mk(k, a, b);
                self.again.push(t);
                Some(t)
            }
            _ => None,
        }
    }

    fn list(&mut self, d: u32) -> Option<u32> {
        match self.word()? {
            tag::OLD_POOL => self.old(Lk::Args),
            tag::LIST => {
                let n = self.word()? as usize;
                let mut e = Vec::with_capacity(n.min(MAX_WORDS));
                for _ in 0..n {
                    e.push(self.arg(d + 1)?);
                }
                Some(self.tcx.intern_list(&e))
            }
            _ => None,
        }
    }

    fn words(&mut self) -> Option<u32> {
        match self.word()? {
            tag::OLD_POOL => self.old(Lk::Words),
            tag::WORDS => {
                let n = self.word()? as usize;
                let mut e = Vec::with_capacity(n.min(MAX_WORDS));
                for _ in 0..n {
                    e.push(self.word()?);
                }
                Some(self.tcx.intern_list(&e))
            }
            _ => None,
        }
    }

    fn fn_sig(&mut self, d: u32) -> Option<u32> {
        match self.word()? {
            tag::OLD_POOL => self.old(Lk::FnPtr),
            tag::FN_SIG => {
                let n = self.word()? as usize;
                let mut e = vec![self.word()?];
                for _ in 1..n {
                    e.push(self.arg(d + 1)?);
                }
                Some(self.tcx.intern_list(&e))
            }
            _ => None,
        }
    }

    /// `[principal, n, autos.., n, args.., n, (assoc item, arg)..]`.
    fn dyn_list(&mut self, d: u32) -> Option<u32> {
        match self.word()? {
            tag::OLD_POOL => self.old(Lk::Dyn),
            tag::DYN => {
                let n = self.word()? as usize;
                let principal = self.word()?;
                let mut e = vec![self.m.def(principal)];
                let autos = self.word()?;
                e.push(autos);
                for _ in 0..autos {
                    let a = self.word()?;
                    e.push(self.m.def(a));
                }
                let nargs = self.word()?;
                e.push(nargs);
                for _ in 0..nargs {
                    e.push(self.arg(d + 1)?);
                }
                let nb = self.word()?;
                e.push(nb);
                for _ in 0..nb {
                    let item = self.word()?;
                    e.push(self.m.def(item));
                    e.push(self.arg(d + 1)?);
                }
                (e.len() == n).then(|| self.tcx.intern_list(&e))
            }
            _ => None,
        }
    }

    fn konst(&mut self, d: u32) -> Option<u32> {
        match self.word()? {
            tag::OLD_POOL => self.old(Lk::Const),
            tag::CONST => {
                let n = self.word()? as usize;
                let k = self.word()?;
                let mut l = vec![k];
                match k {
                    ck::VALUE => {
                        l.push(self.ty(d + 1)?);
                        for _ in 2..n {
                            l.push(self.word()?);
                        }
                    }
                    ck::UNEVAL => {
                        l.push(self.word()?);
                        let args = match self.peek()? {
                            tag::OLD_POOL | tag::LIST => self.list(d)?,
                            _ => self.word()?,
                        };
                        l.push(args);
                        for _ in 3..n {
                            l.push(self.word()?);
                        }
                    }
                    ck::PARAM | ck::ERROR => {
                        for _ in 1..n {
                            l.push(self.word()?);
                        }
                    }
                    _ => return None,
                }
                (l.len() == n).then(|| self.tcx.intern_list(&l))
            }
            _ => None,
        }
    }
}

/// The key whose canonical form is `form`, interned into `tcx` (whose first `Prefix` entries are those `form` was
/// written against). `None` if the form is malformed.
pub fn decanon(tcx: &mut Tcx, form: &[u32]) -> Option<Key> {
    decanon_with(tcx, form, &mut Same)
}

/// `decanon` with the form's old ids and defs read by `m` (`prior.rs`: a form of another world's lowering).
pub(crate) fn decanon_with<M: OldsIn>(tcx: &mut Tcx, form: &[u32], m: &mut M) -> Option<Key> {
    let mut r = Rd { tcx, f: form, i: 0, m, again: vec![] };
    // The kind, and above it whether another crate's overflow checks instantiated it (`Key::inh`).
    let word = r.word()?;
    let (kind, inh) = (u8::try_from(word & 0xFF).ok()?, word >> 8 == 1);
    if word >> 8 > 1 {
        return None;
    }
    let def = match kind {
        kind::ITEM
        | kind::CLOSURE
        | kind::CTOR
        | kind::REIFY
        | kind::ONCE
        | kind::CORO
        | kind::CORO_SHIM
        | kind::TRACK
        | kind::VSHIM
        | kind::VIRT
        | kind::ABI_SHIM
        | kind::CORO_MOVE
        | kind::CORO_MOVE_SHIM => {
            let d = r.word()?;
            r.m.def(d)
        }
        kind::DROP => r.ty(0)?,
        _ => return None,
    };
    let n = r.word()? as usize;
    let mut args = Vec::with_capacity(n.min(MAX_WORDS));
    for _ in 0..n {
        args.push(r.arg(0)?);
    }
    (r.i == form.len()).then_some(Key { kind, def, args, inh })
}
