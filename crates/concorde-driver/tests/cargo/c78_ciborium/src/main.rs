use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Record {
    id: u64,
    name: String,
    tags: Vec<String>,
    scores: BTreeMap<String, i32>,
    active: bool,
}

fn main() {
    let mut scores = BTreeMap::new();
    scores.insert("math".into(), 98);
    scores.insert("sys".into(), 95);
    let rec = Record {
        id: 0xDEAD_BEEF,
        name: "concorde".into(),
        tags: vec!["rust".into(), "metal".into(), "cbor".into()],
        scores,
        active: true,
    };
    let mut buf = Vec::new();
    ciborium::into_writer(&rec, &mut buf).expect("cbor encode");
    let decoded: Record = ciborium::from_reader(buf.as_slice()).expect("cbor decode");
    assert_eq!(rec, decoded);
    let val: ciborium::Value = ciborium::from_reader(buf.as_slice()).expect("cbor value");
    println!("bytes={} eq={} is_map={} decoded={decoded:?}", buf.len(), rec == decoded, val.is_map());
}
