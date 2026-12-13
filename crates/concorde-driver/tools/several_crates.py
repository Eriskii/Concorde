#!/usr/bin/env python3
"""The same program as one crate and as four (docs/SPEED.md, "Several crates"): generates three libraries of N items
and a `main` that uses every item, once with each library a crate of its own (`extern crate`, `-L`) and once with each
an inline `mod`, then times fresh `concorde build`s of both (and a std hello) interleaved.

usage: several_crates.py OUT_DIR [runs] [items]
"""
import os, re, statistics, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CONCORDE = os.path.join(ROOT, "target", "release", "concorde")

def lib(n):
    out = ["use std::collections::HashMap;", "use std::fmt;", "",
           "pub trait Score { fn score(&self) -> u64; fn label(&self) -> String { format!(\"s{}\", self.score()) } }"]
    for i in range(n):
        out.append(f"""
#[derive(Debug, Clone, PartialEq)]
pub struct Item{i} {{ pub a: u64, pub b: Vec<u32>, pub name: String }}
impl Item{i} {{
    pub fn new(a: u64) -> Self {{ Item{i} {{ a, b: (0..(a % 7) as u32).collect(), name: format!("item{i}-{{}}", a) }} }}
    pub fn total(&self) -> u64 {{ self.a + self.b.iter().map(|x| *x as u64).sum::<u64>() }}
    pub fn group<T: Clone + fmt::Debug>(&self, xs: &[T]) -> HashMap<usize, Vec<T>> {{
        let mut m: HashMap<usize, Vec<T>> = HashMap::new();
        for (k, x) in xs.iter().enumerate() {{ m.entry(k % 3).or_default().push(x.clone()); }}
        m
    }}
}}
impl Score for Item{i} {{ fn score(&self) -> u64 {{ self.total() * {i + 1} }} }}
impl fmt::Display for Item{i} {{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {{ write!(f, "{{}}:{{}}", self.name, self.total()) }}
}}
pub fn make{i}(k: u64) -> Box<dyn Score> {{ Box::new(Item{i}::new(k)) }}
pub fn sorted{i}(mut v: Vec<Item{i}>) -> Vec<Item{i}> {{ v.sort_by_key(|x| x.total()); v }}
""")
    return "\n".join(out)

def main_body(libs, n):
    lines = ["fn main() {", "    let mut acc: u64 = 0;"]
    for l in libs:
        for i in range(n):
            lines.append(f"    {{ let x = {l}::Item{i}::new({i} + 3); acc += {l}::Score::score(&x); "
                         f"let v = {l}::sorted{i}(vec![x.clone(), {l}::Item{i}::new(1)]); acc += v[0].total(); "
                         f"acc += {l}::make{i}({i}).score(); let g = x.group(&[1u8, 2, 3, 4]); acc += g.len() as u64; "
                         f"if {i} == 0 {{ println!(\"{{}} {{}}\", x, {l}::Score::label(&x)); }} }}")
    lines += ['    println!("{}", acc);', "}"]
    return "\n".join(lines)

def main():
    out = os.path.abspath(sys.argv[1])
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    libs = ["alpha", "beta", "gamma"]
    os.makedirs(os.path.join(out, "multi", "aux"), exist_ok=True)
    os.makedirs(os.path.join(out, "single"), exist_ok=True)
    for l in libs:
        open(os.path.join(out, "multi", "aux", l + ".rs"), "w").write(lib(n))
    head = "".join(f"extern crate {l};\n" for l in libs) + "use alpha::Score as _;\n"
    open(os.path.join(out, "multi", "main.rs"), "w").write(head + main_body(libs, n) + "\n")
    mods = "".join(f"mod {l} {{\n{lib(n)}\n}}\n" for l in libs) + "use alpha::Score as _;\n"
    open(os.path.join(out, "single", "main.rs"), "w").write(mods + main_body(libs, n) + "\n")
    open(os.path.join(out, "hello.rs"), "w").write('fn main() {\n    println!("hi");\n}\n')
    env = dict(os.environ, CONCORDE_BOOT="0")
    for l in libs:
        subprocess.run([CONCORDE, "build", os.path.join("multi", "aux", l + ".rs"), "--crate-type", "lib", "--edition",
                        "2021", "--out-dir", os.path.join("multi", "aux")], cwd=out, env=env, check=True, close_fds=False)
    arms = {
        "single": ["single/main.rs", "-o", "single/m"],
        "multi": ["multi/main.rs", "-L", "multi/aux", "-o", "multi/m"],
        "hello": ["hello.rs", "-o", "h"],
    }
    res = {k: {"wall": [], "total": [], "net": []} for k in arms}
    for _ in range(runs):
        for k, a in arms.items():
            t = time.time()
            p = subprocess.run([CONCORDE, "build"] + a + ["--timings"], cwd=out, capture_output=True, text=True,
                               close_fds=False)
            w = (time.time() - t) * 1e3
            if p.returncode:
                print(k, "failed:", p.stderr[-300:]); continue
            tot = float(re.search(r"total ([\d.]+) ms", p.stderr).group(1))
            ctx = re.search(r"\| ctx ([\d.]+)", p.stderr)
            res[k]["wall"].append(w); res[k]["total"].append(tot)
            # The front's `ctx` holds the wait for the GPU lock when another process has it.
            res[k]["net"].append(tot - (float(ctx.group(1)) if ctx else 0))
    print("medians of %d interleaved runs (ms): wall, total, total - ctx" % runs)
    for k in arms:
        r = res[k]
        if r["wall"]:
            print("  %-7s %8.1f %8.1f %8.1f" % (k, statistics.median(r["wall"]), statistics.median(r["total"]),
                                              statistics.median(r["net"])))

main()
