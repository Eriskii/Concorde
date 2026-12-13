use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Serialize, Deserialize, PartialEq)]
enum Shape {
    Circle { r: f64 },
    Rect(u32, u32),
    Dot,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Scene {
    name: String,
    shapes: Vec<Shape>,
    tags: BTreeMap<String, i64>,
    opt: Option<(u8, char)>,
    #[serde(default)]
    extra: Vec<bool>,
}

fn main() {
    let mut tags = BTreeMap::new();
    tags.insert("a".to_string(), -3);
    tags.insert("z".to_string(), 1 << 40);
    let s = Scene {
        name: "demo \"quoted\"".into(),
        shapes: vec![Shape::Circle { r: 1.5 }, Shape::Rect(3, 4), Shape::Dot],
        tags,
        opt: Some((7, 'x')),
        extra: vec![],
    };
    let text = ron::to_string(&s).unwrap();
    println!("{text}");
    let pretty = ron::ser::to_string_pretty(&s, ron::ser::PrettyConfig::new().depth_limit(2)).unwrap();
    println!("{pretty}");
    let back: Scene = ron::from_str(&text).unwrap();
    println!("{}", back == s);
    let hand: Scene = ron::from_str(
        r#"(name: "hand", shapes: [Rect(1, 2), Circle(r: 0.25)], tags: {"k": 5}, opt: None)"#,
    )
    .unwrap();
    println!("{:?}", hand);
    let err = ron::from_str::<Scene>("(name: 5)").unwrap_err();
    println!("{}", err);
    let v: ron::Value = ron::from_str("[1, 2.5, \"s\", (a: true)]").unwrap();
    println!("{:?}", v);
}
