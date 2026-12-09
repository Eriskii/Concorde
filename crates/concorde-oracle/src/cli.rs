//! Command line: oracle flags are consumed, everything else is passed to rustc unchanged.

use std::path::PathBuf;

/// One dump, in the order they are produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Dump {
    Items,
    Expansions,
    Resolve,
    Sigs,
    Typeck,
    Mono,
    /// Trait-method resolution on concrete types; not part of `--all`.
    Instances,
    /// rustc's own layouts of concrete types; not part of `--all`.
    Layout,
}

/// Which MIR bodies `--instances` walks (`--oracle-walk`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Walk {
    /// The bodies of the collected mono items (`InstanceKind::Item`), instantiated with their own args.
    #[default]
    Mono,
    /// Every non-generic local fn/closure body, with identity args (for the std crates themselves).
    Bodies,
}

impl Dump {
    /// What `--all` selects.
    pub const ALL: [Dump; 6] = [Dump::Items, Dump::Expansions, Dump::Resolve, Dump::Sigs, Dump::Typeck, Dump::Mono];
    /// Every dump, in the order they are produced.
    pub const EVERY: [Dump; 8] = [
        Dump::Items,
        Dump::Expansions,
        Dump::Resolve,
        Dump::Sigs,
        Dump::Typeck,
        Dump::Mono,
        Dump::Instances,
        Dump::Layout,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Dump::Items => "items",
            Dump::Expansions => "expansions",
            Dump::Resolve => "resolve",
            Dump::Sigs => "sigs",
            Dump::Typeck => "typeck",
            Dump::Mono => "mono",
            Dump::Instances => "instances",
            Dump::Layout => "layout",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Opts {
    /// Requested dumps, in `Dump::ALL` order.
    pub dumps: Vec<Dump>,
    /// Write `<dump>.txt` files here; stdout (with `## name` headers) when absent.
    pub out_dir: Option<PathBuf>,
    /// Keep only records whose def path starts with one of these prefixes (empty: keep all).
    pub filter: Vec<String>,
    /// Expansions whose output tokens are printed: macro names, `all`, or `span:FILE:LO-HI`.
    pub expand: Vec<String>,
    /// Also print `@line:col-line:col` after every span.
    pub line_col: bool,
    /// Run rustc's full analysis (borrowck, lints, all checks) after the dumps, so every error rustc reports is
    /// reported (the dumps themselves only query what they need).
    pub check: bool,
    /// `items` also lists generic params, anon consts and closures.
    pub all_defs: bool,
    /// Path prefixes removed from file names (the current directory and the rust-src root always are).
    pub strip: Vec<String>,
    /// `instances`: which bodies to walk.
    pub walk: Walk,
    /// `layout`: also instantiate every local ADT with type parameters with a fixed set of types.
    pub layout_instantiate: bool,
    /// `layout`: extra types to describe, in the canonical syntax (`--oracle-layout-ty`).
    pub layout_tys: Vec<String>,
    /// Arguments for rustc, `argv[0]` first.
    pub rustc_args: Vec<String>,
}

pub const USAGE: &str = "\
concorde-oracle: compile a crate exactly as rustc would and dump facts as stable text (see FORMAT.md)

usage: concorde-oracle [DUMPS] [OPTIONS] [RUSTC ARGS...] [-- RUSTC ARGS...]

dumps:    --items --expansions --resolve --sigs --typeck --mono --all (these six; not --instances)
          --instances            trait-method resolution on concrete types: call / sel / proj records
          --layout               rustc's layouts: mono-item types, param-free ADTs, `--oracle-layout-ty` types
options:  --oracle-out DIR       write DIR/<dump>.txt (default: stdout with `## name` headers)
          --oracle-filter PFX    only records whose def path starts with PFX (repeatable; instances: the walked
                                 caller's instance text)
          --oracle-expand SEL    print output tokens of expansions: `all`, a macro name, `span:FILE:LO-HI`
          --oracle-line-col      also print @line:col spans
          --oracle-all-defs      items: also generic params, anon consts, closures
          --oracle-check         run rustc's full analysis after the dumps (report every error rustc would)
          --oracle-strip PFX     strip PFX from file names (repeatable)
          --oracle-layout-instantiate
                                 layout: also instantiate generic local ADTs with a fixed set of types (u8, char, &u8, ...)
          --oracle-layout-ty T   layout: also describe type T (canonical syntax; ADT paths must occur in the crate or
                                 its mono items; repeatable)
          --oracle-walk W        instances: `mono` (bodies of the mono items, default) or `bodies` (every
                                 non-generic local body; for core/alloc/std)
anything else goes to rustc, e.g. `concorde-oracle --items --typeck --edition=2024 main.rs`";

/// Parses the oracle's flags; `Err` carries a message (or the usage text for `--help`).
pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Opts, String> {
    let mut o = Opts::default();
    let mut dumps = [false; 8];
    let mut rest = vec!["rustc".to_string()];
    let mut it = args.into_iter();
    let _argv0 = it.next();
    while let Some(a) = it.next() {
        let (name, inline) = match a.split_once('=') {
            Some((n, v)) if n.starts_with("--oracle-") => (n.to_string(), Some(v.to_string())),
            _ => (a.clone(), None),
        };
        let value = |it: &mut dyn Iterator<Item = String>| -> Result<String, String> {
            inline.clone().or_else(|| it.next()).ok_or(format!("{name} needs a value"))
        };
        match name.as_str() {
            "--help" | "-h" => return Err(USAGE.to_string()),
            "--items" => dumps[0] = true,
            "--expansions" => dumps[1] = true,
            "--resolve" => dumps[2] = true,
            "--sigs" => dumps[3] = true,
            "--typeck" => dumps[4] = true,
            "--mono" => dumps[5] = true,
            "--instances" => dumps[6] = true,
            "--layout" => dumps[7] = true,
            "--all" => dumps[..6].fill(true),
            "--oracle-out" => o.out_dir = Some(PathBuf::from(value(&mut it)?)),
            "--oracle-filter" => o.filter.push(value(&mut it)?),
            "--oracle-expand" => o.expand.push(value(&mut it)?),
            "--oracle-strip" => o.strip.push(value(&mut it)?),
            "--oracle-line-col" => o.line_col = true,
            "--oracle-all-defs" => o.all_defs = true,
            "--oracle-check" => o.check = true,
            "--oracle-layout-instantiate" => o.layout_instantiate = true,
            "--oracle-layout-ty" => o.layout_tys.push(value(&mut it)?),
            "--oracle-walk" => {
                o.walk = match value(&mut it)?.as_str() {
                    "mono" => Walk::Mono,
                    "bodies" => Walk::Bodies,
                    w => return Err(format!("--oracle-walk: expected `mono` or `bodies`, got `{w}`")),
                }
            }
            "--" => {
                rest.extend(it.by_ref());
                break;
            }
            _ => rest.push(a),
        }
    }
    o.dumps = Dump::EVERY.iter().zip(dumps).filter(|(_, on)| *on).map(|(d, _)| *d).collect();
    if o.dumps.is_empty() {
        return Err(format!("no dump requested\n\n{USAGE}"));
    }
    o.rustc_args = rest;
    Ok(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Result<Opts, String> {
        parse(s.split_whitespace().map(String::from))
    }

    #[test]
    fn splits_oracle_and_rustc_args() {
        let o = p("concorde-oracle --typeck --items --oracle-out=/tmp/x --edition=2024 a.rs").unwrap();
        assert_eq!(o.dumps, vec![Dump::Items, Dump::Typeck]);
        assert_eq!(o.out_dir.as_deref(), Some(std::path::Path::new("/tmp/x")));
        assert_eq!(o.rustc_args, ["rustc", "--edition=2024", "a.rs"]);
    }

    #[test]
    fn double_dash_passes_everything() {
        let o = p("concorde-oracle --all -- --items x.rs").unwrap();
        assert_eq!(o.dumps.len(), 6);
        assert_eq!(o.rustc_args, ["rustc", "--items", "x.rs"]);
    }

    #[test]
    fn instances_is_not_part_of_all() {
        let o = p("concorde-oracle --all a.rs").unwrap();
        assert!(!o.dumps.contains(&Dump::Instances));
        assert_eq!(o.walk, Walk::Mono);
        let o = p("concorde-oracle --all --instances a.rs").unwrap();
        assert_eq!(o.dumps.len(), 7);
        assert_eq!(o.dumps.last(), Some(&Dump::Instances));
        let o = p("concorde-oracle --instances --items a.rs").unwrap();
        assert_eq!(o.dumps, vec![Dump::Items, Dump::Instances]);
    }

    #[test]
    fn walk_option() {
        let o = p("concorde-oracle --instances --oracle-walk=bodies a.rs").unwrap();
        assert_eq!(o.walk, Walk::Bodies);
        assert_eq!(o.rustc_args, ["rustc", "a.rs"]);
        let o = p("concorde-oracle --instances --oracle-walk mono a.rs").unwrap();
        assert_eq!(o.walk, Walk::Mono);
        assert!(p("concorde-oracle --instances --oracle-walk=all a.rs").unwrap_err().contains("--oracle-walk"));
        assert!(p("concorde-oracle --instances --oracle-walk").is_err());
    }

    #[test]
    fn needs_a_dump() {
        assert!(p("concorde-oracle a.rs").is_err());
    }
}
