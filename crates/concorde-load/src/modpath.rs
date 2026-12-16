//! Where the file of `mod name;` lives: rustc's module path rules (2018 and later, which also hold for older
//! editions), transcribed from `rustc_expand::module` (`mod_dir_path`, `mod_file_path`, `default_submod_path`).
//!
//! - A crate root and a file named `mod.rs` (or loaded through `#[path]`) own their directory: `mod x;` is
//!   `dir/x.rs` or `dir/x/mod.rs`.
//! - Any other module file `dir/foo.rs` looks in `dir/foo/`: `mod x;` is `dir/foo/x.rs` or `dir/foo/x/mod.rs`.
//! - `mod y { mod x; }` pushes `y` onto the directory (after `foo` when `y` is in a non-`mod.rs` file).
//! - `#[path = ".."]` on `mod x;` is `dir/..` (not affected by the `foo/` rule, and the loaded file owns its
//!   directory). On an inline module the path replaces the directory components instead.

use std::path::{Component, Path, PathBuf};

/// The directory state in which the `mod` declarations of one module are resolved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirCtx {
    pub dir: PathBuf,
    /// Set for a module loaded from `foo.rs` (not `mod.rs`): its declarations resolve below `dir/foo/`.
    pub relative: Option<String>,
}

/// Collapses `.` and `a/b/..` lexically (the toolchain tree has no symlinks, and `#[path = "../../stdarch/.."]`
/// would otherwise make every lookup walk two extra directories).
pub fn normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            c => out.push(c),
        }
    }
    out
}

impl DirCtx {
    /// A crate root file owns its directory.
    pub fn crate_root(root: &Path) -> Self {
        Self { dir: root.parent().map(Path::to_path_buf).unwrap_or_default(), relative: None }
    }

    /// The context inside the inline module `mod name { .. }` declared here (with its `#[path]` value, if any).
    pub fn inline(&self, name: &str, path_attr: Option<&str>) -> DirCtx {
        if let Some(p) = path_attr {
            return DirCtx { dir: normalize(&self.dir.join(p)), relative: None };
        }
        let mut dir = self.dir.clone();
        if let Some(r) = &self.relative {
            dir.push(r);
        }
        dir.push(name);
        DirCtx { dir, relative: None }
    }

    /// Candidate files of `mod name;` declared here, in rustc's probing order, each with the `relative` marker the
    /// module gets if that candidate is the file. With `#[path]` there is exactly one candidate.
    pub fn file_candidates(&self, name: &str, path_attr: Option<&str>) -> Vec<(PathBuf, Option<String>)> {
        if let Some(p) = path_attr {
            return vec![(normalize(&self.dir.join(p)), None)];
        }
        let mut base = self.dir.clone();
        if let Some(r) = &self.relative {
            base.push(r);
        }
        vec![(base.join(format!("{name}.rs")), Some(name.to_string())), (base.join(name).join("mod.rs"), None)]
    }

    /// The context of the module whose file is `file`, given the candidate's `relative` marker.
    pub fn of_file(file: &Path, relative: Option<String>) -> DirCtx {
        DirCtx { dir: file.parent().map(Path::to_path_buf).unwrap_or_default(), relative }
    }

    /// The file named by an `include!`-family string literal in a file of this module's directory.
    pub fn include_path(includer: &Path, literal: &str) -> PathBuf {
        let p = Path::new(literal);
        if p.is_absolute() { normalize(p) } else { normalize(&includer.parent().unwrap_or(Path::new("")).join(p)) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules() {
        let root = DirCtx::crate_root(Path::new("/lib/core/src/lib.rs"));
        let c = root.file_candidates("num", None);
        assert_eq!(c[0], (PathBuf::from("/lib/core/src/num.rs"), Some("num".into())));
        assert_eq!(c[1], (PathBuf::from("/lib/core/src/num/mod.rs"), None));
        // `num.rs` is not mod.rs: its children live in `num/`.
        let num = DirCtx::of_file(&c[0].0, c[0].1.clone());
        assert_eq!(num.file_candidates("x", None)[0].0, PathBuf::from("/lib/core/src/num/x.rs"));
        // An inline module below it pushes `num` and then its own name.
        let inl = num.inline("y", None);
        assert_eq!(inl.dir, PathBuf::from("/lib/core/src/num/y"));
        assert_eq!(inl.file_candidates("z", None)[0].0, PathBuf::from("/lib/core/src/num/y/z.rs"));
        // #[path] is relative to the directory (not `num/`), is normalized, and owns its directory.
        let p = num.file_candidates("arch", Some("../../stdarch/mod.rs"));
        assert_eq!(p, vec![(PathBuf::from("/lib/stdarch/mod.rs"), None)]);
        // #[path] on an inline module replaces the directory.
        assert_eq!(num.inline("q", Some("sub")).dir, PathBuf::from("/lib/core/src/sub"));
    }

    #[test]
    fn build_rs_path_nested_modules() {
        let root = DirCtx::crate_root(Path::new("/repo/crates/concorde-codegen/build.rs"));
        // `#[path = "src/opcodes.rs"] mod opcodes;`: loaded file owns `src/`.
        let opcodes = root.file_candidates("opcodes", Some("src/opcodes.rs"));
        assert_eq!(opcodes, vec![(PathBuf::from("/repo/crates/concorde-codegen/src/opcodes.rs"), None)]);
        let op_dir = DirCtx::of_file(&opcodes[0].0, opcodes[0].1.clone());
        assert_eq!(
            op_dir.file_candidates("helper", None)[0].0,
            PathBuf::from("/repo/crates/concorde-codegen/src/helper.rs")
        );
        // `#[path = "src/stencil_gen/mod.rs"] mod stencil_gen;`: nested `mod asm;` resolves inside `src/stencil_gen/`.
        let sg = root.file_candidates("stencil_gen", Some("src/stencil_gen/mod.rs"));
        assert_eq!(sg, vec![(PathBuf::from("/repo/crates/concorde-codegen/src/stencil_gen/mod.rs"), None)]);
        let sg_dir = DirCtx::of_file(&sg[0].0, sg[0].1.clone());
        let asm = sg_dir.file_candidates("asm", None);
        assert_eq!(asm[0], (PathBuf::from("/repo/crates/concorde-codegen/src/stencil_gen/asm.rs"), Some("asm".into())));
        assert_eq!(asm[1], (PathBuf::from("/repo/crates/concorde-codegen/src/stencil_gen/asm/mod.rs"), None));
        let asm_dir = DirCtx::of_file(&asm[0].0, asm[0].1.clone());
        assert_eq!(
            asm_dir.file_candidates("sub", None)[0].0,
            PathBuf::from("/repo/crates/concorde-codegen/src/stencil_gen/asm/sub.rs")
        );
    }
}
