//! Hashes of every output of the front the later stages read (`front_timing --digest`, and the driver's
//! `CONCORDE_BODY_HASH=1`), to check that a change leaves them identical and that two builds of one input agree.

use crate::run::Front;

/// FNV-1a over the bytes of `v`.
pub fn fnv<T: Copy>(v: &[T]) -> u64 {
    // SAFETY: plain-data columns (integers and arrays of them), read as bytes.
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) };
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

impl Front {
    /// Hashes of the merged arena, the token columns and sources, the resolver's outputs, the type interner and (when
    /// the front made them) the body resolver's records, one line each.
    pub fn digest(&self) -> Vec<String> {
        use fnv as h;
        let s = &self.staged;
        let (n, nt) = (s.n_nodes, self.ex.toks.len());
        let arena = [&s.head, &s.parent, &s.size, &s.tok_lo, &s.tok_hi, &s.payload].map(|c| h(&c.as_slice()[..n]));
        let toks = [h(&s.kind.as_slice()[..nt]), h(&s.aux.as_slice()[..nt]), h(&s.lo.as_slice()[..nt])];
        let toks2 = [h(&s.hi.as_slice()[..nt]), h(&s.tok_ctx.as_slice()[..nt]), h(s.src.as_slice())];
        let r = &self.resolved;
        let defs: Vec<[u32; 10]> = r
            .defs()
            .iter()
            .map(|d| [d.id, d.node, d.kind, d.attrs, d.name, d.parent, d.module, d.cidx, d.krate, d.vis])
            .collect();
        let paths: Vec<(u32, u32, u32)> = r.paths();
        let entries: Vec<(u32, u32, u32, u32, u32)> = r.entries();
        let v = self.lowered.interner.view();
        let tys = [h(&v.ents[..v.n_types]), h(&v.pool[..self.lowered.interner.pool_words()])];
        let l = &self.lowered;
        let lw = [h(&l.wpos.as_slice()[..n]), h(&l.ginfo.as_slice()[..n]), h(&l.abits.as_slice()[..n])];
        let mut out = vec![
            format!("digest arena {arena:016x?}"),
            format!("digest tokens {toks:016x?} {toks2:016x?}"),
            format!("digest resolve defs {:016x} paths {:016x} entries {:016x}", h(&defs), h(&paths), h(&entries)),
            format!("digest collect types {tys:016x?} nodes {lw:016x?} ({} types)", v.n_types),
        ];
        if let Some(b) = &self.body_paths {
            out.push(body_paths_line(b));
        }
        out
    }
}

/// The digest line of the body resolver's records.
pub fn body_paths_line(b: &concorde_resolve::bodies::BodyRes) -> String {
    let bs = [fnv(&b.bodies), fnv(&b.recs), fnv(&b.off), fnv(&b.status)];
    format!("digest body paths {bs:016x?} ({} records)", b.recs.len())
}
