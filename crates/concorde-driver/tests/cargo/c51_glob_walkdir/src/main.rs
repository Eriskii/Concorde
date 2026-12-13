use std::fs;
use std::path::Path;
use walkdir::WalkDir;

fn main() {
    let root = std::env::temp_dir().join(format!("c51_glob_walkdir_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    for d in ["a/b/c", "a/d", "e"] {
        fs::create_dir_all(root.join(d)).unwrap();
    }
    for f in ["a/x.rs", "a/b/y.rs", "a/b/c/z.txt", "a/d/w.rs", "e/v.md", "top.rs"] {
        fs::write(root.join(f), f.as_bytes()).unwrap();
    }
    let rel = |p: &Path| p.strip_prefix(&root).unwrap().display().to_string();
    for e in WalkDir::new(&root).sort_by_file_name() {
        let e = e.unwrap();
        println!("{} depth={} dir={}", rel(e.path()), e.depth(), e.file_type().is_dir());
    }
    let n = WalkDir::new(&root).min_depth(2).max_depth(2).into_iter().filter_map(|e| e.ok()).count();
    println!("depth-2 entries: {n}");
    let pat = format!("{}/**/*.rs", root.display());
    let mut hits: Vec<String> = glob::glob(&pat).unwrap().map(|p| rel(&p.unwrap())).collect();
    hits.sort();
    println!("{:?}", hits);
    let p = glob::Pattern::new("a/[bd]/*.?s").unwrap();
    for s in ["a/b/y.rs", "a/d/w.rs", "a/c/q.rs", "a/b/c/z.txt"] {
        println!("{s}: {}", p.matches(s));
    }
    println!("{:?}", glob::Pattern::new("[").map_err(|e| e.msg));
    fs::remove_dir_all(&root).unwrap();
}
