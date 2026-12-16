use serde::{Deserialize, Serialize};
use xmltree::Element;

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct AppBundle {
    name: String,
    version: u32,
    enabled: bool,
    tags: Vec<String>,
}

fn main() {
    // 1. xmltree: parse XML DOM, mutate, and re-serialize
    let xml = r#"<catalog version="2"><crate name="concorde"><loc>42000</loc></crate><crate name="metal"><loc>8100</loc></crate></catalog>"#;
    let mut root = Element::parse(xml.as_bytes()).expect("xml parse");
    let mut crates = Vec::new();
    for node in &root.children {
        if let Some(el) = node.as_element() {
            let name = el.attributes.get("name").cloned().unwrap_or_default();
            let loc = el
                .get_child("loc")
                .and_then(|c| c.get_text())
                .map(|s| s.into_owned())
                .unwrap_or_default();
            crates.push(format!("{name}:{loc}"));
        }
    }
    root.attributes.insert("checked".into(), "true".into());
    let mut out_xml = Vec::new();
    root.write(&mut out_xml).expect("xml write");
    println!("xml_crates={} xml_len={}", crates.join(","), out_xml.len());

    // 2. plist: serialize & deserialize via serde (both XML and binary formats)
    let bundle = AppBundle {
        name: "Concorde".into(),
        version: 39,
        enabled: true,
        tags: vec!["gpu".into(), "rust".into(), "arm64".into()],
    };
    let mut xml_buf = Vec::new();
    plist::to_writer_xml(&mut xml_buf, &bundle).expect("plist xml encode");
    let from_xml: AppBundle = plist::from_bytes(&xml_buf).expect("plist xml decode");
    assert_eq!(bundle, from_xml);

    let mut bin_buf = Vec::new();
    plist::to_writer_binary(&mut bin_buf, &bundle).expect("plist bin encode");
    let from_bin: AppBundle = plist::from_bytes(&bin_buf).expect("plist bin decode");
    assert_eq!(bundle, from_bin);
    println!("plist_xml={} plist_bin={} name={}", xml_buf.len(), bin_buf.len(), from_bin.name);
}
