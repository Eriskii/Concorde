use toml_edit::{Array, DocumentMut, Item, Table, value};

fn main() {
    let raw = r#"# Concorde config
[package]
name = "demo"
version = "0.1.0" # keep comment

[dependencies]
glam = "0.33"
"#;
    let mut doc: DocumentMut = raw.parse().expect("parse toml");
    doc["package"]["version"] = value("0.2.0");
    let mut feats = Array::new();
    feats.push("simd");
    feats.push("fast-math");
    doc["package"]["features"] = value(feats);

    let mut profile = Table::new();
    profile["opt-level"] = value(3);
    profile["lto"] = value(true);
    doc["profile"] = Item::Table(profile);

    let out = doc.to_string();
    let reparsed: DocumentMut = out.parse().expect("reparse");
    assert_eq!(reparsed["package"]["version"].as_str(), Some("0.2.0"));
    assert_eq!(reparsed["profile"]["opt-level"].as_integer(), Some(3));
    print!("{out}");
}
