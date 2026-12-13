use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Deserialize, Serialize)]
struct Config {
    name: String,
    version: u32,
    debug: bool,
    ratio: f64,
    tags: Vec<String>,
    server: Server,
    #[serde(default)]
    extra: BTreeMap<String, i64>,
}

#[derive(Debug, Deserialize, Serialize)]
struct Server {
    host: String,
    port: u16,
    #[serde(rename = "max-conn")]
    max_conn: Option<u32>,
}

fn main() {
    let src = r#"
name = "demo"
version = 3
debug = true
ratio = 0.25
tags = ["a", "b"]

[server]
host = "localhost"
port = 8080
max-conn = 16

[extra]
x = 1
y = -2
"#;
    let c: Config = toml::from_str(src).unwrap();
    println!("{:?}", c);
    println!("{}", toml::to_string(&c).unwrap());
    let v: toml::Value = toml::from_str("a = [1, 2.5, \"s\"]\n[t]\nk = { x = 1 }\n").unwrap();
    println!("{:?}", v);
    println!("{}", v["t"]["k"]["x"]);
    match toml::from_str::<Config>("name = 1") {
        Ok(_) => println!("ok?"),
        Err(e) => println!("error: {}", e.message()),
    }
    let t: toml::Table = "d = 1979-05-27T07:32:00Z\n".parse().unwrap();
    println!("{}", t["d"]);
}
