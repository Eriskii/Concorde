//! Post-placement validation of each spliced file: subtree nesting (`nested`) and unsupported syntax checks
//! (`unsupported`, `header_pin`) so corrupt arenas never reach downstream GPU kernels.

use concorde_expand::arena::NONE;

/// Checks one file's placed nodes (`parent`, `size` of its range, which starts at node `b`): the root is a root, every
/// node covers itself and lies inside the file, and its parent is the innermost node whose subtree holds it (so
/// subtrees nest and children tile them). The first node that does not, local to the file.
pub(super) fn nested(parent: &[u32], size: &[u32], b: u32) -> Result<(), usize> {
    let n = size.len();
    if n == 0 {
        return Ok(());
    }
    if parent[0] != NONE || size[0] as usize != n {
        return Err(0);
    }
    // Open subtrees `(global_parent, end_idx)`, stack-allocated for nesting depth <= 64 (zero heap allocs per file)
    // with the top cached in registers so the ~60% leaf nodes (`size == 1`) verify in one comparison.
    let parent = &parent[..n];
    let size = &size[..n];
    let mut stack = [(0u32, 0usize); 64];
    let mut overflow: Vec<(u32, usize)> = Vec::new();
    let mut len = 1usize;
    let mut top_p = b;
    let mut top_e = n;
    stack[0] = (top_p, top_e);
    let mut j = 1usize;
    while j < n {
        // Fast leaf-run inner loop (~60% of nodes have `size == 1` inside the current open parent).
        // On AArch64 NEON, verify 4 leaves at once (`size == 1 && parent == top_p`) and fall through to the exact
        // scalar loop on any non-leaf or mismatch so `Err(j)` always reports the exact first offending index.
        #[cfg(target_arch = "aarch64")]
        if j + 4 <= top_e && concorde_cpu::Capabilities::global().has_neon() {
            use std::arch::aarch64::*;
            let sp = size.as_ptr();
            let pp = parent.as_ptr();
            // SAFETY: `j + 4 <= top_e <= n == size.len() == parent.len()` and NEON is verified.
            unsafe {
                let v_one = vdupq_n_u32(1);
                let v_top_p = vdupq_n_u32(top_p);
                while j + 4 <= top_e {
                    let ok = vandq_u32(vceqq_u32(vld1q_u32(sp.add(j)), v_one), vceqq_u32(vld1q_u32(pp.add(j)), v_top_p));
                    if vminvq_u32(ok) == 0 {
                        break;
                    }
                    j += 4;
                }
            }
        }
        while j < top_e && size[j] == 1 {
            if parent[j] != top_p {
                return Err(j);
            }
            j += 1;
        }
        if j >= n {
            break;
        }
        let s = size[j] as usize;
        if s == 0 {
            return Err(j);
        }
        let end = j + s;
        while len > 0 && top_e <= j {
            len -= 1;
            if len > 0 {
                (top_p, top_e) = if len <= stack.len() { stack[len - 1] } else { overflow[len - 1 - stack.len()] };
            }
        }
        if len == 0 || end > top_e || parent[j] != top_p {
            return Err(j);
        }
        if s > 1 {
            top_p = b + j as u32;
            top_e = end;
            if len < stack.len() {
                stack[len] = (top_p, top_e);
            } else {
                let oi = len - stack.len();
                if oi < overflow.len() {
                    overflow[oi] = (top_p, top_e);
                } else {
                    overflow.push((top_p, top_e));
                }
            }
            len += 1;
        }
        j += 1;
    }
    Ok(())
}

/// First node in `head` that uses unsupported pin syntax (`&pin mut self` or `&pin` in a non-signature type); uses a
/// NEON 16-lane pre-filter on AArch64 so clean segments skip at full memory bandwidth without per-node calls.
pub(super) fn find_unsupported(head: &[u32], parent: &[u32], base: usize) -> Option<usize> {
    use concorde_syntax::ast as k;
    const PIN_MASK: u32 = (k::F_SELF_PIN | k::F_TY_PIN) << 16;
    let n = head.len();
    let mut at = 0usize;
    #[cfg(target_arch = "aarch64")]
    if n >= 16 && concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        let hp = head.as_ptr();
        // SAFETY: `at + 16 <= n == head.len()` and NEON is verified.
        unsafe {
            let v_mask = vdupq_n_u32(PIN_MASK);
            while at + 16 <= n {
                let o0 = vorrq_u32(vld1q_u32(hp.add(at)), vld1q_u32(hp.add(at + 4)));
                let o1 = vorrq_u32(vld1q_u32(hp.add(at + 8)), vld1q_u32(hp.add(at + 12)));
                if vmaxvq_u32(vandq_u32(vorrq_u32(o0, o1), v_mask)) == 0 {
                    at += 16;
                    continue;
                }
                for j in at..at + 16 {
                    let h = head[j];
                    if h & PIN_MASK != 0 && (unsupported(h).is_some() || header_pin(head, parent, base, j)) {
                        return Some(j);
                    }
                }
                at += 16;
            }
        }
    }
    while at < n {
        let h = head[at];
        if h & PIN_MASK != 0 && (unsupported(h).is_some() || header_pin(head, parent, base, at)) {
            return Some(at);
        }
        at += 1;
    }
    None
}

/// Syntax that parses but whose meaning no later stage gives yet: a build with it fails here instead of compiling the
/// program without it.
pub(super) fn unsupported(head: u32) -> Option<&'static str> {
    use concorde_syntax::ast as k;
    let (kind, flags) = (k::kind_of(head), k::flags_of(head));
    match kind {
        k::SELF_PARAM if flags & k::F_SELF_PIN != 0 => Some("pin ergonomics (`&pin mut self`)"),
        _ => None,
    }
}

/// `&pin mut T` / `&pin const T` where no stage makes it `Pin<&mut T>`: `concorde-check` does in bodies and, through
/// references and parentheses only, in a fn's parameter and return types (`prep/pin_sig.rs`); the header kernels lower
/// it as the plain reference elsewhere (a field, an alias, a generic argument). `at` and `parent` are local to a file
/// placed at `base`.
pub(super) fn header_pin(head: &[u32], parent: &[u32], base: usize, at: usize) -> bool {
    use concorde_syntax::ast as k;
    if k::kind_of(head[at]) != k::TY_REF || k::flags_of(head[at]) & k::F_TY_PIN == 0 {
        return false;
    }
    let mut i = at;
    // Whether only references and parentheses lie between the pinned reference and the node reached.
    let mut plain = true;
    // Up to the item or the statement / expression the type is in (bounded by the arena's depth).
    for _ in 0..head.len() {
        let p = parent[i];
        if p == u32::MAX || (p as usize) < base || p as usize - base >= head.len() {
            return true;
        }
        i = p as usize - base;
        match k::kind_of(head[i]) {
            k::FN_BODY | k::CONST_INIT | k::STMT_LET..=k::E_USE => return false,
            k::TY_REF | k::TY_PAREN => {}
            // A parameter's type (`PARAM` under `PARAMS` under the `FN`), or the return type (a child of the `FN`).
            k::PARAM => {
                let params = (parent[i] as usize).checked_sub(base).filter(|&x| x < head.len());
                let fn_ = params.and_then(|x| (parent[x] as usize).checked_sub(base)).filter(|&x| x < head.len());
                if params.is_some_and(|x| k::kind_of(head[x]) == k::PARAMS)
                    && fn_.is_some_and(|x| k::kind_of(head[x]) == k::FN)
                {
                    return !plain;
                }
                // A closure's parameter: the walk reaches the closure (a body).
            }
            k::FN => return !plain,
            kd if kd <= k::MACRO2 || kd == k::REUSE => return true,
            _ => plain = false,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::{NONE, nested};

    #[test]
    fn nesting_is_checked() {
        // FILE(a(b, c), d) at node 10: parents are global, sizes local.
        let (parent, size) = ([NONE, 10, 11, 11, 10], [5, 3, 1, 1, 1]);
        assert_eq!(nested(&parent, &size, 10), Ok(()));
        // A root that is not one, or does not cover the file.
        assert_eq!(nested(&[0, 10, 11, 11, 10], &size, 10), Err(0));
        assert_eq!(nested(&parent, &[4, 3, 1, 1, 1], 10), Err(0));
        // An empty subtree (a node a failed parse left open), one past its parent's end, a child that names the
        // wrong one of its ancestors, and a parent after the node.
        assert_eq!(nested(&parent, &[5, 3, 0, 1, 1], 10), Err(2));
        assert_eq!(nested(&parent, &[5, 3, 1, 2, 1], 10), Err(3));
        assert_eq!(nested(&[NONE, 10, 11, 10, 10], &size, 10), Err(3));
        assert_eq!(nested(&[NONE, 10, 13, 11, 10], &size, 10), Err(2));
        // A size of -1 (u32::MAX).
        assert_eq!(nested(&parent, &[5, 3, 1, u32::MAX, 1], 10), Err(3));
    }

    #[test]
    fn wave138_neon_nested_and_find_unsupported_exact_across_lanes() {
        use super::find_unsupported;
        use concorde_syntax::ast as k;

        // 1. Test `nested` across leaf runs of length 0..=67 and inject a bad parent or bad size at every index.
        for n_leaves in 0..=67usize {
            let n = 1 + n_leaves;
            let base = 42u32;
            let mut parent = vec![base; n];
            parent[0] = NONE;
            let mut size = vec![1u32; n];
            size[0] = n as u32;
            assert_eq!(nested(&parent, &size, base), Ok(()), "clean n_leaves={n_leaves}");
            for bad in 1..n {
                parent[bad] = base + 999;
                assert_eq!(nested(&parent, &size, base), Err(bad), "bad parent n={n} bad={bad}");
                parent[bad] = base;
                size[bad] = 0;
                assert_eq!(nested(&parent, &size, base), Err(bad), "zero size n={n} bad={bad}");
                size[bad] = 1;
            }
        }

        // 2. Test `find_unsupported` across every lane 0..=67.
        let pin_head = (k::SELF_PARAM as u32) | ((k::F_SELF_PIN as u32) << 16);
        let plain_head = k::NAME as u32;
        for n in 1..=67usize {
            let mut head = vec![plain_head; n];
            let parent = vec![NONE; n];
            assert_eq!(find_unsupported(&head, &parent, 0), None);
            for at in [0, 1, 3, 4, 15, 16, 17, n - 1] {
                if at < n {
                    head[at] = pin_head;
                    assert_eq!(find_unsupported(&head, &parent, 0), Some(at), "n={n} at={at}");
                    head[at] = plain_head;
                }
            }
        }
    }
}
