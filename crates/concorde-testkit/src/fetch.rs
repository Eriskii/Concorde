//! `fetch`: sparse, shallow checkout of rust-lang/rust at the pinned tag into `corpus/rust-tests`.

use crate::paths;
use std::fs;
use std::path::Path;
use std::process::Command;

pub const RUST_URL: &str = "https://github.com/rust-lang/rust.git";
pub const TAG: &str = "1.99.1";
/// Directories checked out. `tests/auxiliary` holds shared aux crates (e.g. minicore).
pub const SPARSE_DIRS: &[&str] = &["/tests/ui/", "/tests/auxiliary/"];

#[derive(Debug)]
pub struct FetchReport {
    pub tag_object: String,
    pub commit: String,
    pub files: usize,
    pub rs_files: usize,
    pub worktree_bytes: u64,
    pub git_dir_bytes: u64,
    pub already_present: bool,
}

pub fn git(dir: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .current_dir(dir)
        .env("GIT_TERMINAL_PROMPT", "0")
        .args(["-c", "advice.detachedHead=false"])
        .args(args)
        .output()
        .map_err(|e| format!("cannot run git: {e}"))?;
    if !out.status.success() {
        return Err(format!("git {} failed: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Returns (tag object id, commit id) of `TAG` upstream; errors when the tag does not exist.
pub fn resolve_tag() -> Result<(String, String), String> {
    let tag_ref = format!("refs/tags/{TAG}");
    let peeled_ref = format!("refs/tags/{TAG}^{{}}");
    let out = git(Path::new("."), &["ls-remote", "--tags", RUST_URL, &tag_ref, &peeled_ref])?;
    let (mut tag_obj, mut peeled) = (None, None);
    for line in out.lines() {
        let mut it = line.split_whitespace();
        let (Some(id), Some(name)) = (it.next(), it.next()) else { continue };
        if name == tag_ref {
            tag_obj = Some(id.to_string());
        } else if name == peeled_ref {
            peeled = Some(id.to_string());
        }
    }
    let tag_obj = tag_obj.ok_or_else(|| format!("tag {TAG} not found in {RUST_URL}"))?;
    let commit = peeled.unwrap_or_else(|| tag_obj.clone());
    Ok((tag_obj, commit))
}

pub fn dir_stats(root: &Path, skip_git: bool) -> (usize, usize, u64) {
    let (mut files, mut rs, mut bytes) = (0, 0, 0);
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let path = e.path();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                if !(skip_git && e.file_name() == ".git") {
                    stack.push(path);
                }
            } else if ft.is_file() {
                files += 1;
                bytes += e.metadata().map(|m| m.len()).unwrap_or(0);
                if path.extension().is_some_and(|x| x == "rs") {
                    rs += 1;
                }
            }
        }
    }
    (files, rs, bytes)
}

pub fn fetch_rust_tests() -> Result<FetchReport, String> {
    let (tag_object, commit) = resolve_tag()?;
    let dir = paths::rust_tests_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    if !dir.join(".git").exists() {
        git(&dir, &["init", "-q"])?;
    }
    if git(&dir, &["remote", "get-url", "origin"]).is_err() {
        git(&dir, &["remote", "add", "origin", RUST_URL])?;
    }
    // Non-cone patterns: only these directories, no top-level files of the rust repo.
    let mut set = vec!["sparse-checkout", "set", "--no-cone"];
    set.extend_from_slice(SPARSE_DIRS);
    git(&dir, &set)?;

    let head = git(&dir, &["rev-parse", "-q", "--verify", "HEAD"]).unwrap_or_default();
    let present = head == commit && dir.join("tests/ui").is_dir();
    if !present {
        git(&dir, &["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", "tag", TAG])?;
        git(&dir, &["checkout", "-q", "--force", "FETCH_HEAD"])?;
        let head = git(&dir, &["rev-parse", "HEAD"])?;
        if head != commit {
            return Err(format!("checked out {head}, expected {commit}"));
        }
    }
    let (files, rs_files, worktree_bytes) = dir_stats(&dir, true);
    let (_, _, git_dir_bytes) = dir_stats(&dir.join(".git"), false);
    Ok(FetchReport { tag_object, commit, files, rs_files, worktree_bytes, git_dir_bytes, already_present: present })
}

pub fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KiB", "MiB", "GiB"];
    let mut v = n as f64;
    let mut u = 0;
    while v >= 1024.0 && u + 1 < UNITS.len() {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 { format!("{n} B") } else { format!("{v:.1} {}", UNITS[u]) }
}
