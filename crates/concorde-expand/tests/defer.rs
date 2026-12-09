//! Deferred bodies against eager expansion, on the whole of core + alloc + cfg_if + std: every expansion's tokens,
//! with its placeholders replaced by the bodies `materialize` produces, are exactly the tokens eager expansion
//! wrote (derived bodies compare as text, because the identifiers they introduce are interned when they are
//! first needed), every placeholder is an opaque `FN_BODY` leaf of the parsed output, and bodies parse.
#![cfg(feature = "syntax")]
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
