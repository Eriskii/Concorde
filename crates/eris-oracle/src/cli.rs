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
}

impl Dump {
    pub const ALL: [Dump; 6] = [Dump::Items, Dump::Expansions, Dump::Resolve, Dump::Sigs, Dump::Typeck, Dump::Mono];

    pub fn name(self) -> &'static str {
        match self {
            Dump::Items => "items",
            Dump::Expansions => "expansions",
            Dump::Resolve => "resolve",
            Dump::Sigs => "sigs",
            Dump::Typeck => "typeck",
            Dump::Mono => "mono",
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
    /// Arguments for rustc, `argv[0]` first.
    pub rustc_args: Vec<String>,
}

pub const USAGE: &str = "\
eris-oracle: compile a crate exactly as rustc would and dump facts as stable text (see FORMAT.md)

usage: eris-oracle [DUMPS] [OPTIONS] [RUSTC ARGS...] [-- RUSTC ARGS...]

dumps:    --items --expansions --resolve --sigs --typeck --mono --all
options:  --oracle-out DIR       write DIR/<dump>.txt (default: stdout with `## name` headers)
          --oracle-filter PFX    only records whose def path starts with PFX (repeatable)
          --oracle-expand SEL    print output tokens of expansions: `all`, a macro name, `span:FILE:LO-HI`
          --oracle-line-col      also print @line:col spans
          --oracle-all-defs      items: also generic params, anon consts, closures
          --oracle-check         run rustc's full analysis after the dumps (report every error rustc would)
          --oracle-strip PFX     strip PFX from file names (repeatable)
anything else goes to rustc, e.g. `eris-oracle --items --typeck --edition=2024 main.rs`";

/// Parses the oracle's flags; `Err` carries a message (or the usage text for `--help`).
pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Opts, String> {
    let mut o = Opts::default();
    let mut dumps = [false; 6];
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
            "--all" => dumps = [true; 6],
            "--oracle-out" => o.out_dir = Some(PathBuf::from(value(&mut it)?)),
            "--oracle-filter" => o.filter.push(value(&mut it)?),
            "--oracle-expand" => o.expand.push(value(&mut it)?),
            "--oracle-strip" => o.strip.push(value(&mut it)?),
            "--oracle-line-col" => o.line_col = true,
            "--oracle-all-defs" => o.all_defs = true,
            "--oracle-check" => o.check = true,
            "--" => {
                rest.extend(it.by_ref());
                break;
            }
            _ => rest.push(a),
        }
    }
    o.dumps = Dump::ALL.iter().zip(dumps).filter(|(_, on)| *on).map(|(d, _)| *d).collect();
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
        let o = p("eris-oracle --typeck --items --oracle-out=/tmp/x --edition=2024 a.rs").unwrap();
        assert_eq!(o.dumps, vec![Dump::Items, Dump::Typeck]);
        assert_eq!(o.out_dir.as_deref(), Some(std::path::Path::new("/tmp/x")));
        assert_eq!(o.rustc_args, ["rustc", "--edition=2024", "a.rs"]);
    }

    #[test]
    fn double_dash_passes_everything() {
        let o = p("eris-oracle --all -- --items x.rs").unwrap();
        assert_eq!(o.dumps.len(), 6);
        assert_eq!(o.rustc_args, ["rustc", "--items", "x.rs"]);
    }

    #[test]
    fn needs_a_dump() {
        assert!(p("eris-oracle a.rs").is_err());
    }
}
