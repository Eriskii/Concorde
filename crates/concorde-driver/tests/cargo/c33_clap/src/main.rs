use clap::{Arg, ArgAction, Command};

fn cmd() -> Command {
    Command::new("tool")
        .version("1.2.3")
        .about("Does things")
        .arg(Arg::new("verbose").short('v').long("verbose").action(ArgAction::Count))
        .arg(Arg::new("name").long("name").default_value("world"))
        .arg(Arg::new("num").short('n').value_parser(clap::value_parser!(u32)))
        .arg(Arg::new("files").num_args(0..).trailing_var_arg(true))
        .subcommand(Command::new("run").arg(Arg::new("fast").long("fast").action(ArgAction::SetTrue)))
}

fn main() {
    let m = cmd().get_matches_from(["tool", "-vv", "--name", "x", "-n", "7", "a.txt", "b.txt"]);
    println!("{} {:?} {:?}", m.get_count("verbose"), m.get_one::<String>("name"), m.get_one::<u32>("num"));
    println!("{:?}", m.get_many::<String>("files").map(|v| v.collect::<Vec<_>>()));
    let m = cmd().get_matches_from(["tool", "run", "--fast"]);
    if let Some(("run", sub)) = m.subcommand() {
        println!("run fast={} name={:?}", sub.get_flag("fast"), m.get_one::<String>("name"));
    }
    for bad in [vec!["tool", "-n", "x"], vec!["tool", "--nope"], vec!["tool", "--version"]] {
        match cmd().try_get_matches_from(bad) {
            Ok(_) => println!("ok"),
            Err(e) => println!("{:?}: {}", e.kind(), e.to_string().lines().next().unwrap_or("")),
        }
    }
    let mut c = cmd();
    println!("{}", c.render_usage());
}
