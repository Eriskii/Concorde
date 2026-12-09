//! Comparison of a CPU result with the GPU's, buffer by buffer.

use super::gpu::GpuOut;
use concorde_syntax::cpu::CpuSyntax;
use concorde_syntax::parse::ParseError;

fn first_diff<T: PartialEq + std::fmt::Debug>(name: &str, a: &[T], b: &[T]) -> Result<(), String> {
    if a.len() != b.len() {
        return Err(format!("{name}: lengths differ (gpu {}, cpu {})", a.len(), b.len()));
    }
    match (0..a.len()).find(|&i| a[i] != b[i]) {
        None => Ok(()),
        Some(i) => Err(format!("{name}: first difference at {i}: gpu {:?} cpu {:?}", a[i], b[i])),
    }
}

/// The body tables: the same nodes, the same token ranges and entries. The owner record of a unit names a record of
/// the producing path's own pool (the GPU numbers them by allocation order across threads, the CPU by block), so it
/// is only checked for consistency with the arena's own record column on each side.
pub fn compare_tables(g: &GpuOut, c: &CpuSyntax) -> Result<(), String> {
    let n = c.bodies.count;
    first_diff("body nodes", &g.body_nodes, &c.bodies.nodes.as_slice()[..n])?;
    let strip = |u: &[u32; 4]| (u[0], u[1], u[3]);
    let gu: Vec<_> = g.body_units.iter().map(strip).collect();
    let cu: Vec<_> = c.bodies.units.as_slice()[..n].iter().map(strip).collect();
    first_diff("body units (lo, hi, entry)", &gu, &cu)?;
    for (k, u) in c.bodies.units.as_slice()[..n].iter().enumerate() {
        let node = c.bodies.nodes.as_slice()[k] as usize;
        if u[2] != c.ast.rec.as_slice()[node] {
            return Err(format!(
                "cpu body unit {k}: owner {} is not the record {} of node {node}",
                u[2],
                c.ast.rec.as_slice()[node]
            ));
        }
        if g.body_units[k][2] != g.rec[node] {
            return Err(format!("gpu body unit {k}: owner is not the record of node {node}"));
        }
    }
    Ok(())
}

/// Compares everything: token trees, arena, body table, errors. With `exact_units`, also the per-unit status words
/// (only meaningful when both used the same decomposition).
pub fn compare(g: &GpuOut, c: &CpuSyntax, exact_units: bool) -> Result<(), String> {
    first_diff("class", &g.class, &c.trees.class.as_slice()[..g.class.len()])?;
    first_diff("tree_match", &g.tree_match, &c.trees.tree_match.as_slice()[..g.tree_match.len()])?;
    first_diff("file_tok", &g.file_tok, c.trees.file_tok.as_slice())?;
    first_diff("file_err", &g.file_err, c.trees.file_err.as_slice())?;
    if g.n_nodes != c.ast.n_nodes {
        return Err(format!("node count: gpu {} cpu {}", g.n_nodes, c.ast.n_nodes));
    }
    let n = g.n_nodes;
    let names = ["head", "parent", "size", "tok_lo", "tok_hi", "payload"];
    let cpu_bufs = [&c.ast.head, &c.ast.parent, &c.ast.size, &c.ast.tok_lo, &c.ast.tok_hi, &c.ast.payload];
    for k in 0..6 {
        first_diff(names[k], &g.arena[k], &cpu_bufs[k].as_slice()[..n])?;
    }
    compare_tables(g, c)?;
    let key = |e: &ParseError| (e.file, e.token, e.unit_range, e.message.clone());
    let (ge, ce): (Vec<_>, Vec<_>) = (g.errors.iter().map(key).collect(), c.errors.iter().map(key).collect());
    if ge != ce {
        return Err(format!("errors differ:\n gpu {ge:?}\n cpu {ce:?}"));
    }
    if exact_units {
        let mut gs = g.unit_steps.clone();
        let mut cs: Vec<(u32, u32, u32)> = c.units.iter().map(|u| (u.result.steps, u.desc[0], u.desc[1])).collect();
        // Level-0 units of a file with delimiter errors are empty on both sides; the GPU lists units it never
        // ran too, so compare as sorted multisets.
        gs.sort_unstable();
        cs.sort_unstable();
        first_diff("unit (steps, lo, hi) multiset", &gs, &cs)?;
        let cmax = c.units.iter().map(|u| u.result.max_sp).max().unwrap_or(0);
        if g.max_stack_words != cmax {
            return Err(format!("max stack words: gpu {} cpu {}", g.max_stack_words, cmax));
        }
        if g.units != c.units.len() {
            return Err(format!("unit count: gpu {} cpu {}", g.units, c.units.len()));
        }
    }
    Ok(())
}
