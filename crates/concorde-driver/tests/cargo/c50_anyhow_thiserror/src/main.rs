use anyhow::{anyhow, bail, ensure, Context, Result};
use thiserror::Error;

#[derive(Debug, Error)]
enum AppError {
    #[error("not found: {0}")]
    NotFound(String),
    #[error("bad value {value} at {pos}")]
    Bad { value: i32, pos: usize },
    #[error(transparent)]
    Parse(#[from] std::num::ParseIntError),
}

fn parse(s: &str) -> Result<i32, AppError> {
    let v: i32 = s.trim().parse()?;
    if v < 0 {
        return Err(AppError::Bad { value: v, pos: 0 });
    }
    Ok(v)
}

fn load(name: &str) -> Result<i32> {
    if name.is_empty() {
        bail!("empty name");
    }
    ensure!(name.len() < 10, "name too long: {}", name.len());
    let v = parse(name).with_context(|| format!("parsing {name:?}"))?;
    if v == 404 {
        return Err(AppError::NotFound(name.into()).into());
    }
    Ok(v * 2)
}

fn main() {
    for n in ["21", "", "abc", "-5", "404", "12345678901"] {
        match load(n) {
            Ok(v) => println!("{n:?} -> {v}"),
            Err(e) => {
                println!("{n:?} -> error: {e}");
                println!("  alt: {e:#}");
                for c in e.chain().skip(1) {
                    println!("  cause: {c}");
                }
                println!("  is AppError: {}", e.downcast_ref::<AppError>().is_some());
            }
        }
    }
    let e = anyhow!("custom {}", 5).context("outer");
    println!("{e:#} / {:?}", e.root_cause().to_string());
    let r: Result<()> = Err(AppError::NotFound("x".into())).context("ctx");
    println!("{:?}", r.map_err(|e| e.to_string()));
}
