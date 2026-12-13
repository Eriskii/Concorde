use anyhow::{anyhow, bail, ensure, Context, Result};
use std::fmt;

#[derive(Debug)]
struct MyError {
    code: u32,
}

impl fmt::Display for MyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "my error {}", self.code)
    }
}

impl std::error::Error for MyError {}

fn parse(s: &str) -> Result<i64> {
    let n: i64 = s.trim().parse().with_context(|| format!("parsing {s:?}"))?;
    ensure!(n >= 0, "negative: {}", n);
    if n == 13 {
        bail!(MyError { code: 13 });
    }
    Ok(n * 2)
}

fn main() {
    for s in ["21", "x", "-4", "13"] {
        match parse(s) {
            Ok(v) => println!("ok {v}"),
            Err(e) => {
                println!("error: {e}");
                println!("alt: {e:#}");
                for (i, c) in e.chain().enumerate() {
                    println!("  {i}: {c}");
                }
                if let Some(m) = e.downcast_ref::<MyError>() {
                    println!("  downcast: code {}", m.code);
                }
            }
        }
    }
    let e = anyhow!("plain {}", 42).context("outer");
    println!("{e:?}");
    let r: Result<()> = Err(MyError { code: 7 }.into());
    println!("{}", r.unwrap_err().root_cause());
}
