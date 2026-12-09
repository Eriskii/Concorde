//! Command-line parsing for the `concorde-testkit` binary.

use concorde_testkit::differential::Filter;
use concorde_testkit::proc;
use std::time::Duration;

#[derive(Default)]
pub struct Extras {
    pub force: bool,
    pub all_rows: bool,
    pub compiler: Option<String>,
    pub name: Option<String>,
    pub list_failures: Option<usize>,
}

fn value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i).map(String::as_str).ok_or_else(|| format!("{flag} needs a value"))
}

pub fn parse(args: &[String]) -> Result<(Filter, Extras), String> {
    let mut f = Filter::default();
    let mut x = Extras::default();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--mode" => f.modes = value(args, &mut i, a)?.split(',').map(str::to_string).collect(),
            "--filter" => f.path_contains = Some(value(args, &mut i, a)?.to_string()),
            "--jobs" | "-j" => {
                let n: usize = value(args, &mut i, a)?.parse().map_err(|e| format!("--jobs: {e}"))?;
                if n > proc::MAX_JOBS {
                    eprintln!("--jobs {n} clamped to {} (memory limit)", proc::MAX_JOBS);
                }
                f.jobs = n.clamp(1, proc::MAX_JOBS);
            }
            "--limit" => f.limit = Some(value(args, &mut i, a)?.parse().map_err(|e| format!("--limit: {e}"))?),
            "--compile-timeout" => {
                f.compile_timeout =
                    Duration::from_secs(value(args, &mut i, a)?.parse().map_err(|e| format!("{a}: {e}"))?)
            }
            "--run-timeout" => {
                f.run_timeout = Duration::from_secs(value(args, &mut i, a)?.parse().map_err(|e| format!("{a}: {e}"))?)
            }
            "--include-aux" => f.allow_aux = true,
            "--include-known-bug" => f.include_known_bug = true,
            "--all-platforms" => f.applicable_only = false,
            "--plain" => f.plain_flags_only = true,
            "--stderr" => f.compare_stderr = true,
            "--force" => x.force = true,
            "--all" => x.all_rows = true,
            "--compiler" => x.compiler = Some(value(args, &mut i, a)?.to_string()),
            "--name" => x.name = Some(value(args, &mut i, a)?.to_string()),
            "--failures" => x.list_failures = Some(value(args, &mut i, a)?.parse().map_err(|e| format!("{a}: {e}"))?),
            _ => return Err(format!("unknown argument `{a}`")),
        }
        i += 1;
    }
    Ok((f, x))
}

pub const USAGE: &str = "\
concorde-testkit: corpora, rustc oracle and differential runner (CPU only)

USAGE: concorde-testkit <command> [options]

COMMANDS
  fetch      sparse+shallow checkout of rust-lang/rust 1.99.1 (tests/ui, tests/auxiliary) into corpus/rust-tests
  index      parse compiletest headers into corpus/index.jsonl and print category counts
  summary    print the counts again from the existing index
  oracle     compile+run selected tests with rustc 1.99.1 and cache results under corpus/oracle
  diff       run a compiler under test and compare with the oracle; saves corpus/results/<name>.jsonl
  report     print pass/fail by mode, failure kind and category from a saved diff run
  crates     fetch the popular-crates corpus (pinned versions, cargo vendor) into corpus/crates
  list       print the selected test ids

OPTIONS (oracle, diff, list)
  --mode M[,M]        run-pass (default), check-pass, build-pass, run-fail, run-crash, check-fail, build-fail, all
  --filter SUBSTR     only paths containing SUBSTR
  --limit N           first N selected cases
  --jobs N            concurrent processes, at most 8 (default 8)
  --include-aux       include tests with aux crates
  --include-known-bug include `known-bug` tests
  --all-platforms     include tests not applicable on macOS aarch64
  --plain             only tests without any compile-flags
  --force             (oracle) recompute even when cached
  --compile-timeout S / --run-timeout S
OPTIONS (diff)
  --compiler CMD      compiler under test, invoked as `CMD <src> <rustc-style args> -o <exe>`; default: real rustc
  --stderr            also compare stderr of the run
  --name NAME         results name (default `latest`)
OPTIONS (report)
  --name NAME  --all (all rows)  --failures N (list N failing ids)
";
