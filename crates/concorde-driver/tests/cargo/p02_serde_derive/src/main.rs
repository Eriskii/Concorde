use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Point {
    x: i32,
    y: i32,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
struct Config {
    app_name: String,
    #[serde(default)]
    retries: u8,
    origin: Point,
    tags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<String>,
    extra: BTreeMap<String, f64>,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(tag = "kind")]
enum Shape {
    Circle { r: f64 },
    Rect { w: f64, h: f64 },
}

#[derive(Serialize, Deserialize, Debug)]
enum Plain {
    Unit,
    New(u32),
    Tuple(i8, String),
}

fn main() {
    let text = r#"{"appName": "demo", "origin": {"x": 1, "y": -2}, "tags": ["a", "b"], "extra": {"k": 0.5}}"#;
    let c: Config = serde_json::from_str(text).unwrap();
    println!("{c:?}");
    println!("{}", serde_json::to_string(&c).unwrap());
    let shapes = vec![Shape::Circle { r: 1.5 }, Shape::Rect { w: 2.0, h: 3.0 }];
    let s = serde_json::to_string(&shapes).unwrap();
    println!("{s}");
    let back: Vec<Shape> = serde_json::from_str(&s).unwrap();
    println!("{back:?}");
    let plains = vec![Plain::Unit, Plain::New(7), Plain::Tuple(-1, "t".into())];
    println!("{}", serde_json::to_string(&plains).unwrap());
    let err = serde_json::from_str::<Point>(r#"{"x": 1}"#).unwrap_err();
    println!("{err}");
    let p: Point = serde_json::from_value(serde_json::json!({"x": 3, "y": 4})).unwrap();
    println!("{} {:?}", p == Point { x: 3, y: 4 }, serde_json::to_value(&p).unwrap());
}
