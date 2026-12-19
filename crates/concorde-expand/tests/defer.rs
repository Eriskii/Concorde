//! Deferred bodies against eager expansion, on the whole of core + alloc + cfg_if + std: every expansion's tokens,
//! with its placeholders replaced by the bodies `materialize` produces, are exactly the tokens eager expansion
//! wrote (derived bodies compare as text, because the identifiers they introduce are interned when they are
//! first needed), every placeholder is an opaque `FN_BODY` leaf of the parsed output, and bodies parse.
mod support;
use concorde_expand::arena::k;
use concorde_expand::driver::{DeferKind, Expander};
use concorde_expand::tok::*;
use support::corpus;

fn specs() -> Vec<&'static corpus::CrateSpec> {
    vec![&corpus::CORE, &corpus::ALLOC, &corpus::CFG_IF, &corpus::STD]
}

fn expanded(defer: bool) -> corpus::Corpus {
    let mut c = corpus::load(&specs());
    c.ex.opts.defer_bodies = defer;
    c.ex.start();
    c.ex.run(&mut c.syn, 64).unwrap();
    c
}

/// A token as text-comparable data (symbol ids and synthesized text offsets vary between runs).
fn row(ex: &Expander, r: (u8, u8, u32, u32, u32, u32)) -> (u8, u8, Vec<u8>, u32) {
    let (kd, fl, lo, hi, aux, ctx) = r;
    let text = if kd == kind::IDENT || kd == kind::LIFETIME {
        if aux == DOLLAR_CRATE { b"$crate".to_vec() } else { ex.syms.text(&ex.src, aux).to_vec() }
    } else if kind::is_lit(kd) || kd == kind::DOC {
        ex.src.text(lo, hi).to_vec()
    } else {
        vec![aux as u8]
    };
    (kd, fl, text, ctx)
}

#[test]
fn deferred_expansions_equal_eager_ones() {
    let e = expanded(false);
    let mut d = expanded(true);
    assert_eq!(e.ex.expansions.len(), d.ex.expansions.len());
    assert_eq!(e.ex.diags.len(), d.ex.diags.len());
    assert!(e.ex.deferred.is_empty());
    let n_def = d.ex.deferred.len();
    let (mut rules, mut derives) = (0, 0);
    for x in &d.ex.deferred {
        match x.kind {
            DeferKind::Rules { .. } => rules += 1,
            DeferKind::Derive { .. } => derives += 1,
        }
    }
    println!("{n_def} deferred bodies ({rules} from macro_rules, {derives} from derives)");
    assert!(rules > 5000 && derives > 300);
    let (mut exact, mut by_text, mut bad) = (0, 0, vec![]);
    for i in 0..e.ex.expansions.len() {
        let ee = e.ex.expansions[i];
        let want: Vec<_> = (ee.lo as usize..ee.hi as usize)
            .map(|t| {
                let x = &e.ex.toks;
                (x.kind[t], x.flags[t], x.lo[t], x.hi[t], x.aux[t], x.ctx[t])
            })
            .collect();
        let got = d.ex.expansion_tokens(i).unwrap();
        if ee.macro_id != u32::MAX {
            if want == got {
                exact += 1;
            } else {
                bad.push(format!("expansion {i}: {} tokens versus {}", want.len(), got.len()));
            }
        } else {
            let w: Vec<_> = want.iter().map(|&r| row(&e.ex, r)).collect();
            let g: Vec<_> = got.iter().map(|&r| row(&d.ex, r)).collect();
            if w == g {
                by_text += 1;
            } else {
                bad.push(format!("derive expansion {i}: {} tokens versus {}", w.len(), g.len()));
            }
        }
    }
    println!("{exact} macro expansions identical, {by_text} derives identical as text, {} different", bad.len());
    for b in bad.iter().take(10) {
        println!("  {b}");
    }
    assert!(bad.is_empty());
}

#[test]
fn every_placeholder_is_an_opaque_body_leaf_and_bodies_parse() {
    let mut d = expanded(true);
    let a = &d.ex.arena;
    // Leaf node starting at each token, if any.
    let mut leaf_at = std::collections::HashMap::new();
    for i in 0..a.len() {
        if a.kind(i) == k::FN_BODY {
            leaf_at.insert(a.tok_lo[i], i);
        }
    }
    let mut missing = vec![];
    let mut leaves = vec![];
    for (j, x) in d.ex.deferred.iter().enumerate() {
        match leaf_at.get(&x.tok) {
            Some(&n) if a.tok_hi[n] == x.tok + x.tokens() && a.size[n] == 1 => leaves.push(n as u32),
            other => missing.push((j, other.copied())),
        }
    }
    println!("{} placeholders, {} that are not an opaque FN_BODY leaf", d.ex.deferred.len(), missing.len());
    for (j, n) in missing.iter().take(10) {
        let x = d.ex.deferred[*j];
        println!("  deferred {j} (exp {}, tok {}): leaf {n:?}", x.exp, x.tok);
    }
    assert!(missing.is_empty());
    // Materialize and parse a spread-out sample, and check what they became.
    let sample: Vec<u32> = leaves.iter().copied().filter(|&n| !d.ex.is_dead(n as usize)).step_by(7).collect();
    let before = d.ex.diags.len();
    let n = d.ex.materialize_bodies(&mut d.syn, &sample).unwrap();
    assert_eq!(n, sample.len());
    let a = &d.ex.arena;
    for &leaf in &sample {
        // The body parses as a block that hangs under its leaf.
        let root = d.ex.body_root[&leaf] as usize;
        assert_eq!(a.kind(root), k::E_BLOCK, "body of leaf {leaf} did not parse as a block");
        assert_eq!(a.parent[root], leaf);
    }
    let new_diags: Vec<_> = d.ex.diags[before..].iter().map(|x| x.msg.clone()).collect();
    println!("{} bodies parsed, {} new diagnostics", sample.len(), new_diags.len());
    assert!(new_diags.is_empty(), "{:?}", &new_diags[..new_diags.len().min(5)]);
}

/// Every live body leaf of the arena (expansion outputs included), in arena order.
fn all_leaves(ex: &Expander) -> Vec<u32> {
    let a = &ex.arena;
    (0..a.len())
        .filter(|&i| matches!(a.kind(i), k::FN_BODY | 91) && a.size[i] == 1 && !ex.is_dead(i))
        .map(|i| i as u32)
        .collect()
}

#[test]
fn parallel_staging_equals_serial() {
    let mut par = expanded(true);
    let mut ser = expanded(true);
    let leaves = all_leaves(&par.ex);
    assert_eq!(leaves, all_leaves(&ser.ex));
    let p = par.ex.stage_bodies(&leaves).unwrap();
    let s = ser.ex.stage_bodies_serial(&leaves).unwrap();
    println!("{} leaves staged, {} tokens", s.order.len(), s.hi - s.lo);
    assert!(s.order.len() > 10_000);
    assert_eq!((p.lo, p.hi), (s.lo, s.hi));
    assert_eq!((&p.starts, &p.entries, &p.order), (&s.starts, &s.entries, &s.order));
    let (x, y) = (&par.ex.toks, &ser.ex.toks);
    assert!(x.kind == y.kind && x.flags == y.flags && x.lo == y.lo && x.hi == y.hi);
    assert!(x.aux == y.aux && x.ctx == y.ctx);
    assert!(par.ex.src.ext == ser.ex.src.ext);
    assert!(par.ex.syms.lo == ser.ex.syms.lo && par.ex.syms.hi == ser.ex.syms.hi);
    // Staged again (nothing was attached), the bodies are copies of what the first call produced.
    let p2 = par.ex.stage_bodies(&leaves).unwrap();
    let s2 = ser.ex.stage_bodies_serial(&leaves).unwrap();
    assert_eq!((p2.lo, p2.hi, &p2.starts), (s2.lo, s2.hi, &s2.starts));
    assert!(par.ex.toks.aux == ser.ex.toks.aux && par.ex.toks.ctx == ser.ex.toks.ctx);
}

#[test]
fn parse_lazy_body_ro_matches_eager() {
    use concorde_expand::arena::{Arena, NONE};
    use concorde_expand::driver::DeferKind;
    use concorde_expand::expand::ExpandScratch;
    use concorde_expand::syntax_glue::Syn;

    let mut d = expanded(true);
    d.ex.syms.prepare(&d.ex.src);
    let a = &d.ex.arena;
    let mut plain = vec![];
    let mut rules = vec![];
    let mut derives = vec![];
    let mut consts = vec![];
    for i in 0..a.len() {
        if a.size[i] != 1 || d.ex.is_dead(i) {
            continue;
        }
        let kd = a.kind(i);
        if kd == 91 {
            if consts.len() < 64 {
                consts.push(i as u32);
            }
            continue;
        }
        if kd != k::FN_BODY {
            continue;
        }
        let lo = a.tok_lo[i];
        match d.ex.deferred_at(lo) {
            None => {
                if plain.len() < 64 {
                    plain.push(i as u32);
                }
            }
            Some(idx) => match d.ex.deferred[idx].kind {
                DeferKind::Rules { .. } => {
                    if rules.len() < 64 {
                        rules.push(i as u32);
                    }
                }
                DeferKind::Derive { .. } => {
                    if derives.len() < 64 {
                        derives.push(i as u32);
                    }
                }
            },
        }
        if plain.len() == 64 && rules.len() == 64 && derives.len() == 64 && consts.len() == 64 {
            break;
        }
    }
    assert_eq!(plain.len(), 64);
    assert_eq!(rules.len(), 64);
    assert_eq!(derives.len(), 64);
    assert_eq!(consts.len(), 64);

    // Parse all 256 leaves lock-free via `parse_lazy_body_ro` BEFORE mutating `d.ex`.
    let mut syn_ro = Syn::new(1).unwrap();
    let mut scr = ExpandScratch::default();
    let sample: Vec<u32> = plain.iter().chain(&rules).chain(&derives).chain(&consts).copied().collect();
    let lazy_bodies: Vec<_> = sample
        .iter()
        .map(|&leaf| d.ex.parse_lazy_body_ro(&mut syn_ro, &mut scr, leaf).unwrap().expect("lazy body"))
        .collect();

    // Now materialize the exact same leaves eagerly and compare every AST node and token.
    let n = d.ex.materialize_bodies(&mut d.syn, &sample).unwrap();
    assert_eq!(n, sample.len());
    for (idx, (&leaf, lb)) in sample.iter().zip(&lazy_bodies).enumerate() {
        let is_rules = idx >= 64 && idx < 128;
        let is_derive = idx >= 128 && idx < 192;
        assert_eq!(lb.toks.is_some(), is_rules || is_derive);
        assert_eq!(lb.src.is_some(), is_derive);
        let root = d.ex.body_root[&leaf] as usize;
        let sz = d.ex.arena.size[root] as usize;
        assert_eq!(lb.arena.len(), sz, "node count mismatch for leaf {leaf}");
        let lb_toks = lb.toks.as_ref().unwrap_or(&d.ex.toks);
        let eg_t0 = d.ex.arena.tok_lo[root] as usize;
        let lb_t0 = lb.arena.tok_lo[0] as usize;
        for j in 0..sz {
            let eg = root + j;
            assert_eq!(lb.arena.head[j], d.ex.arena.head[eg], "head mismatch leaf {leaf} node {j}");
            assert_eq!(lb.arena.size[j], d.ex.arena.size[eg], "size mismatch leaf {leaf} node {j}");
            let eg_p = if d.ex.arena.parent[eg] == leaf { NONE } else { d.ex.arena.parent[eg] - root as u32 };
            assert_eq!(lb.arena.parent[j], eg_p, "parent mismatch leaf {leaf} node {j}");
            let (eg_lo, eg_hi) = (d.ex.arena.tok_lo[eg] as usize - eg_t0, d.ex.arena.tok_hi[eg] as usize - eg_t0);
            let (l_lo, l_hi) = (lb.arena.tok_lo[j] as usize - lb_t0, lb.arena.tok_hi[j] as usize - lb_t0);
            assert_eq!((l_lo, l_hi), (eg_lo, eg_hi), "tok span mismatch leaf {leaf} node {j}");
            let (eg_pl, lb_pl) = (d.ex.arena.payload[eg], lb.arena.payload[j]);
            if Arena::payload_is_token_of(lb.arena.head[j], lb_pl) {
                assert_eq!(lb_pl as usize - lb_t0, eg_pl as usize - eg_t0, "tok payload mismatch leaf {leaf} node {j}");
            } else if is_derive && (0x1000_0000..0x2000_0000).contains(&lb_pl) {
                // Synthetic local symbol ID (`0x1000_0000 | k`): verify its token text equals the eager symbol text.
                let t = (lb.arena.tok_lo[j] as usize..lb.arena.tok_hi[j] as usize)
                    .find(|&t| lb_toks.aux[t] == lb_pl)
                    .expect("synth sym token");
                let lb_text = &lb.src.as_ref().unwrap()[lb_toks.lo[t] as usize..lb_toks.hi[t] as usize];
                assert_eq!(lb_text, d.ex.syms.text(&d.ex.src, eg_pl), "derive synth sym text mismatch leaf {leaf} node {j}");
            } else {
                assert_eq!(lb_pl, eg_pl, "payload mismatch leaf {leaf} node {j}");
            }
        }
        let n_toks = d.ex.arena.tok_hi[root] as usize - eg_t0;
        for k in 0..n_toks {
            let (et, lt) = (eg_t0 + k, lb_t0 + k);
            assert_eq!(lb_toks.kind[lt], d.ex.toks.kind[et]);
            assert_eq!(lb_toks.flags[lt], d.ex.toks.flags[et]);
            if is_derive {
                let lb_text = &lb.src.as_ref().unwrap()[lb_toks.lo[lt] as usize..lb_toks.hi[lt] as usize];
                let eg_text = d.ex.src.text(d.ex.toks.lo[et], d.ex.toks.hi[et]);
                assert_eq!(lb_text, eg_text, "derive text mismatch leaf {leaf} tok {k}");
                if !(0x1000_0000..0x2000_0000).contains(&lb_toks.aux[lt]) {
                    assert_eq!(lb_toks.aux[lt], d.ex.toks.aux[et], "derive aux mismatch leaf {leaf} tok {k}");
                }
            } else {
                assert_eq!(lb_toks.aux[lt], d.ex.toks.aux[et]);
                assert_eq!(lb_toks.lo[lt], d.ex.toks.lo[et]);
                assert_eq!(lb_toks.hi[lt], d.ex.toks.hi[et]);
            }
            assert_eq!(lb_toks.ctx[lt], d.ex.toks.ctx[et]);
        }
    }
}
