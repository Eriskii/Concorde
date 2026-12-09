mod cli;

use concorde_testkit::differential::{self, Filter};
use concorde_testkit::report::{Report, results_path};
use concorde_testkit::{crates, fetch, index, oracle, paths, rustc};
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        print!("{}", cli::USAGE);
        return ExitCode::from(2);
    };
    match run(cmd, &args[1..]) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(cmd: &str, rest: &[String]) -> Result<(), String> {
    match cmd {
        "help" | "--help" | "-h" => {
            print!("{}", cli::USAGE);
            Ok(())
        }
        "fetch" => cmd_fetch(),
        "index" => {
            let cases = index::build_index(&paths::rust_tests_dir());
            if cases.is_empty() {
                return Err("no tests found; run `fetch` first".into());
            }
            index::write_index(&paths::index_path(), &cases)?;
            println!("wrote {} ({} cases)", paths::index_path().display(), cases.len());
            index::print_summary(&index::summarize(&cases));
            Ok(())
        }
        "summary" => {
            index::print_summary(&index::summarize(&index::load_index()?));
            Ok(())
        }
        "list" => {
            let (filter, _) = cli::parse(rest)?;
            let cases = index::load_index()?;
            for c in differential::select(&cases, &filter) {
                println!("{}", c.id());
            }
            Ok(())
        }
        "oracle" => cmd_oracle(rest),
        "diff" => cmd_diff(rest),
        "report" => cmd_report(rest),
        "crates" => crates::fetch_crates(),
        other => Err(format!("unknown command `{other}`\n\n{}", cli::USAGE)),
    }
}

fn cmd_fetch() -> Result<(), String> {
    let r = fetch::fetch_rust_tests()?;
    println!("rust-lang/rust tag {} (tag object {}, commit {})", fetch::TAG, r.tag_object, r.commit);
    println!("sparse paths: {}", fetch::SPARSE_DIRS.join(" "));
    println!(
        "{} files ({} .rs), working tree {}, .git {} (blobless shallow fetch){}",
        r.files,
        r.rs_files,
        fetch::human_bytes(r.worktree_bytes),
        fetch::human_bytes(r.git_dir_bytes),
        if r.already_present { "; already up to date" } else { "" }
    );
    Ok(())
}

fn cmd_oracle(rest: &[String]) -> Result<(), String> {
    let (filter, extras) = cli::parse(rest)?;
    let cases = index::load_index()?;
    let selected = differential::select(&cases, &filter);
    println!("rustc: {}", paths::rustc_version().lines().next().unwrap_or("?"));
    println!("{} cases selected, {} jobs", selected.len(), filter.jobs);
    let cfg = oracle::Config {
        jobs: filter.jobs,
        force: extras.force,
        compile_timeout: filter.compile_timeout,
        run_timeout: filter.run_timeout,
    };
    let run = oracle::run_set(&selected, &cfg);
    oracle::print_run(&run);
    let path = paths::oracle_dir().join("failures.txt");
    let text: String = run.fail.iter().map(|(id, why)| format!("{id}\t{why}\n")).collect();
    std::fs::create_dir_all(paths::oracle_dir()).map_err(|e| e.to_string())?;
    std::fs::write(&path, text).map_err(|e| e.to_string())?;
    println!("failing ids with reasons: {}", path.display());
    Ok(())
}

fn cmd_diff(rest: &[String]) -> Result<(), String> {
    let (filter, extras) = cli::parse(rest)?;
    let name = extras.name.clone().unwrap_or_else(|| "latest".to_string());
    let report = match extras.compiler.as_deref() {
        None | Some("rustc") => differential::try_run_differential(rustc::rustc_compile, &filter)?,
        Some(path) => {
            let cut = differential::command_compiler(PathBuf::from(path), filter.compile_timeout);
            differential::try_run_differential(cut, &filter)?
        }
    };
    report.save(&results_path(&name))?;
    report.print(if extras.all_rows { usize::MAX } else { 25 });
    println!("\nwall time {:.1}s; saved {}", report.wall_secs, results_path(&name).display());
    Ok(())
}

fn cmd_report(rest: &[String]) -> Result<(), String> {
    let (_, extras) = cli::parse(rest)?;
    let name = extras.name.clone().unwrap_or_else(|| "latest".to_string());
    let report = Report::load(&results_path(&name))?;
    report.print(if extras.all_rows { usize::MAX } else { 25 });
    if let Some(n) = extras.list_failures {
        println!("\nfirst {n} failures:");
        for e in report.failures().take(n) {
            println!("  [{}] {}: {}", e.kind, e.id, e.detail.lines().next().unwrap_or(""));
        }
    }
    let _ = Filter::default();
    Ok(())
}
