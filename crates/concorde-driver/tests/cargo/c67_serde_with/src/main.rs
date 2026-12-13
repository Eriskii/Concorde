use serde::{Deserialize, Serialize};
use serde_with::{serde_as, skip_serializing_none, DisplayFromStr, DurationSeconds, StringWithSeparator, formats::CommaSeparator};
use std::collections::BTreeMap;
use std::time::Duration;

#[serde_as]
#[skip_serializing_none]
#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Config {
    #[serde_as(as = "DisplayFromStr")]
    port: u16,
    #[serde_as(as = "DurationSeconds<u64>")]
    timeout: Duration,
    #[serde_as(as = "StringWithSeparator::<CommaSeparator, String>")]
    hosts: Vec<String>,
    #[serde_as(as = "Vec<(DisplayFromStr, _)>")]
    pairs: BTreeMap<u32, String>,
    note: Option<String>,
}

fn main() {
    let mut pairs = BTreeMap::new();
    pairs.insert(2, "two".to_string());
    pairs.insert(10, "ten".to_string());
    let c = Config { port: 8080, timeout: Duration::from_secs(90), hosts: vec!["a".into(), "b.c".into()], pairs, note: None };
    let j = serde_json::to_string(&c).unwrap();
    println!("{j}");
    let back: Config = serde_json::from_str(&j).unwrap();
    println!("{:?} {}", back, back == c);
    let r: Result<Config, _> = serde_json::from_str(r#"{"port":"x","timeout":1,"hosts":"","pairs":[]}"#);
    println!("{}", r.unwrap_err());
    let ok: Config = serde_json::from_str(r#"{"port":"1","timeout":5,"hosts":"h1,h2,h3","pairs":[["7","seven"]],"note":"n"}"#).unwrap();
    println!("{:?}", ok);
}
