//! A case's library aux crates for `concorde build`, as compiletest builds them with rustc (`rustc::build_aux`).
//!
//! Every `aux-build` and `aux-crate` file (and the `aux-build`s of their own headers, transitively) is "built" with
//! `concorde build aux.rs --crate-type lib --out-dir <out>/aux` and its own edition, `compile-flags`, `rustc-env` (as
//! `--env-set`) and the case's revision cfg. That writes the manifest `lib<crate>.rlib` (`concorde-driver`'s
//! `libs.rs`); nothing is compiled until the test's own build, which gets `-L <out>/aux` (where `extern crate name;`
//! finds an `aux-build` crate) and `--extern name=<out>/aux/lib<crate>.rlib` per `aux-crate`, and compiles every crate
//! from source. A `proc-macro` aux crate is "built" the same way with `--crate-type proc-macro` (its manifest; the
//! test's build compiles it into its macro host) and named by `--extern`. Aux binaries are not attempted.

use crate::directives;
use crate::options::{AuxKind, Options, aux_deps_of};
use std::path::{Path, PathBuf};

/// One aux crate's library step.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// The aux file, relative to the corpus root (the build's working directory), as the oracle names it.
    pub source: String,
    /// `concorde build <source>` arguments after the file.
    pub args: Vec<String>,
}

/// The library steps of a case and the arguments its own build adds, or why it cannot be attempted.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub steps: Vec<Step>,
    pub main_args: Vec<String>,
}

/// The value of `#![name = "value"]` in `src` (the driver's rule, `libs::crate_name`).
fn inner_attr(src: &str, name: &str) -> Option<String> {
    let mut rest = src;
    while let Some(i) = rest.find("#!") {
        let after = rest[i + 2..].trim_start();
        rest = &rest[i + 2..];
        let Some(a) = after.strip_prefix('[') else { continue };
        let Some(a) = a.trim_start().strip_prefix(name) else { continue };
        let Some(a) = a.trim_start().strip_prefix('=') else { continue };
        let Some(a) = a.trim_start().strip_prefix('"') else { continue };
        return a.split('"').next().map(str::to_string);
    }
    None
}

/// rustc's crate name of an aux file: `#![crate_name = ".."]`, else the file stem with `-` as `_`.
pub fn crate_name(path: &Path, src: &str) -> String {
    inner_attr(src, "crate_name")
        .unwrap_or_else(|| path.file_stem().map_or_else(String::new, |s| s.to_string_lossy().replace('-', "_")))
}

/// The plan for a case (`o` its options, `aux_dir` where the manifests go), `Err` with a skip reason.
pub fn plan(o: &Options, aux_dir: &Path, helpers: Option<&Path>) -> Result<Plan, String> {
    let mut p = Plan::default();
    if o.aux.is_empty() {
        return Ok(p);
    }
    let mut done: Vec<PathBuf> = vec![];
    for a in &o.aux {
        match a.kind {
            AuxKind::ProcMacro => step(o, &a.source, aux_dir, helpers, &mut done, &mut p.steps, 0, true)?,
            AuxKind::Bin => return Err("aux-bin".into()),
            AuxKind::Lib => step(o, &a.source, aux_dir, helpers, &mut done, &mut p.steps, 0, false)?,
        }
    }
    p.main_args.extend(["-L".to_string(), aux_dir.to_string_lossy().into_owned()]);
    for a in &o.aux {
        if a.kind == AuxKind::Bin {
            continue;
        }
        if let Some(name) = &a.extern_name {
            let src = std::fs::read_to_string(&a.source).unwrap_or_default();
            let lib = aux_dir.join(format!("lib{}.rlib", crate_name(&a.source, &src)));
            p.main_args.extend(["--extern".to_string(), format!("{name}={}", lib.display())]);
        }
    }
    Ok(p)
}

/// The step of the aux file `path` after those of its own `aux-build`s, in the order compiletest builds them (a later
/// library of one crate name replaces an earlier one in the aux directory, as rustc's output does).
#[allow(clippy::too_many_arguments)]
fn step(
    o: &Options,
    path: &Path,
    aux_dir: &Path,
    helpers: Option<&Path>,
    done: &mut Vec<PathBuf>,
    steps: &mut Vec<Step>,
    depth: u32,
    proc_macro: bool,
) -> Result<(), String> {
    if done.iter().any(|d| d == path) {
        return Ok(());
    }
    if depth > 32 {
        return Err("aux crates nested more than 32 deep".into());
    }
    done.push(path.to_path_buf());
    let rev = o.revision.as_deref();
    let src = std::fs::read_to_string(path).map_err(|e| format!("aux crate {}: {e}", path.display()))?;
    let (builds, procs, _) = aux_deps_of(&src, rev);
    let dir = path.parent().unwrap_or(Path::new("."));
    for b in &builds {
        step(o, &dir.join(b), aux_dir, helpers, done, steps, depth + 1, false)?;
    }
    // The proc-macro crates it uses, by `--extern` (as compiletest passes them).
    let mut pm_args = vec![];
    for pm in &procs {
        let f = dir.join(pm);
        step(o, &f, aux_dir, helpers, done, steps, depth + 1, true)?;
        let stem = Path::new(pm).file_stem().map(|s| s.to_string_lossy().replace('-', "_")).unwrap_or_default();
        let fsrc = std::fs::read_to_string(&f).unwrap_or_default();
        let lib = aux_dir.join(format!("lib{}.rlib", crate_name(&f, &fsrc)));
        pm_args.extend(["--extern".to_string(), format!("{stem}={}", lib.display())]);
    }
    // The aux file's own header, as the oracle reads it (`rustc::build_aux_crate`): edition (default 2015),
    // compile-flags, rustc-env.
    let mut args = vec!["--edition".to_string(), "2015".to_string()];
    let mut flags = vec![];
    for d in directives::scan(&src).iter().filter(|d| d.applies_to(rev)) {
        match d.name.as_str() {
            "edition" => args[1] = directives::edition_of(d.value_trimmed()),
            "compile-flags" => flags.extend(directives::split_flags(d.value_trimmed()).iter().map(|f| o.substitute(f))),
            "rustc-env" => {
                let (k, v) = directives::parse_env(d.value.as_deref().unwrap_or(""));
                args.extend(["--env-set".to_string(), format!("{k}={v}")]);
            }
            _ => {}
        }
    }
    if let Some(r) = o.cfg_revision() {
        args.extend(["--cfg".to_string(), r]);
    }
    crate::concorde::translate_flags(&flags, &mut args, true).map_err(|e| format!("aux crate {e}"))?;
    let ty = if proc_macro { "proc-macro" } else { "lib" };
    args.extend(["--crate-type".to_string(), ty.to_string()]);
    args.extend(pm_args);
    args.extend(["--out-dir".to_string(), aux_dir.to_string_lossy().into_owned()]);
    args.extend(["-L".to_string(), aux_dir.to_string_lossy().into_owned()]);
    if let Some(h) = helpers {
        args.extend(["-L".to_string(), h.to_string_lossy().into_owned()]);
    }
    let rel = path.strip_prefix(&o.root).unwrap_or(path).to_string_lossy().into_owned();
    steps.push(Step { source: rel, args });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_names() {
        assert_eq!(crate_name(Path::new("a/b-c.rs"), ""), "b_c");
        assert_eq!(crate_name(Path::new("a/b-c.rs"), "#![crate_name = \"zz\"]\n"), "zz");
    }
}
