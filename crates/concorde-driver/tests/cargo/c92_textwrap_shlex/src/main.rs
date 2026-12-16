use std::collections::BTreeMap;
use unicase::UniCase;

fn main() {
    // 1. textwrap: fill, indent, dedent, refill
    let raw = "    Concorde compiles Rust crates on Apple Silicon GPUs with deterministic output.\n    Every pass stays lockstep with rustc.";
    let dedented = textwrap::dedent(raw);
    let wrapped = textwrap::fill(&dedented, 32);
    let indented = textwrap::indent(&wrapped, "> ");
    println!("wrapped_lines={}", wrapped.lines().count());
    println!("{indented}");

    // 2. shlex: POSIX shell tokenization and quoting
    let cmd = "cc -O2 -DMSG='hello world' \"path/with spaces/a.rs\" -o out";
    let tokens = shlex::split(cmd).expect("shlex split");
    let rejoined = shlex::try_join(tokens.iter().map(String::as_str)).expect("shlex join");
    let roundtrip = shlex::split(&rejoined).expect("shlex roundtrip");
    assert_eq!(tokens, roundtrip);
    println!("tokens={} rejoined={rejoined}", tokens.len());

    // 3. unicase: case-insensitive keys in deterministic BTreeMap
    let mut headers: BTreeMap<UniCase<&str>, &str> = BTreeMap::new();
    headers.insert(UniCase::new("Content-Type"), "application/json");
    headers.insert(UniCase::new("X-Request-Id"), "req-42");
    headers.insert(UniCase::new("content-type"), "text/plain");
    assert_eq!(headers.len(), 2);
    assert_eq!(headers.get(&UniCase::new("CONTENT-TYPE")), Some(&"text/plain"));
    for (k, v) in &headers {
        println!("hdr {}={}", k.as_ref().to_ascii_lowercase(), v);
    }

    // 4. dotenvy: parse .env stream deterministically without touching process env
    let env_src = "# comment\nAPP_NAME=concorde\nWORKERS=\"8\"\nTAG='gpu-v1'\n";
    let mut parsed = Vec::new();
    for item in dotenvy::from_read_iter(env_src.as_bytes()) {
        let (k, v) = item.expect("dotenvy entry");
        parsed.push(format!("{k}={v}"));
    }
    println!("dotenv={}", parsed.join(","));
}
