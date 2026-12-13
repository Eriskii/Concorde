use serde_json::{json, Map, Value};

fn main() {
    let text = r#"{"name": "concorde", "speed": 2.04, "tags": ["fast", "gpu"], "nested": {"a": [1, 2, {"b": null}]}, "big": 18446744073709551615, "neg": -7}"#;
    let v: Value = serde_json::from_str(text).unwrap();
    println!("{}", v["name"]);
    println!("{} {:?} {:?}", v["speed"], v["tags"][1].as_str(), v["nested"]["a"][2]["b"]);
    println!("{:?} {:?}", v["big"].as_u64(), v["neg"].as_i64());
    println!("{}", serde_json::to_string(&v).unwrap());
    println!("{}", serde_json::to_string_pretty(&v["nested"]).unwrap());
    let mut m = Map::new();
    m.insert("x".to_string(), json!(1));
    m.insert("y".to_string(), json!([true, false, "s\n\"q\""]));
    let built = json!({ "obj": m, "f": 0.1 + 0.2, "e": 1e300, "u": "\u{1F600}" });
    println!("{built}");
    for bad in ["{", "[1,]", "\"\\u12\"", "nul"] {
        match serde_json::from_str::<Value>(bad) {
            Ok(v) => println!("ok {v}"),
            Err(e) => println!("err {e} line {} col {}", e.line(), e.column()),
        }
    }
    let nums: Vec<f64> = serde_json::from_str("[1.5, 2, -0.0, 3e-5]").unwrap();
    println!("{nums:?} {}", serde_json::to_string(&nums).unwrap());
}
