use indexmap::{IndexMap, IndexSet};

fn main() {
    let mut m: IndexMap<String, Vec<u32>> = IndexMap::new();
    m.insert("zeta".into(), vec![1, 2]);
    m.insert("alpha".into(), vec![]);
    m.insert("mid".into(), vec![3]);
    let s = serde_json::to_string(&m).unwrap();
    println!("{s}");
    let back: IndexMap<String, Vec<u32>> = serde_json::from_str(r#"{"b":[1],"a":[2,3],"c":[]}"#).unwrap();
    println!("{:?}", back);
    println!("{:?}", back.get_index(1));
    let set: IndexSet<i64> = serde_json::from_str("[5, 3, 5, 1, 3]").unwrap();
    println!("{:?} {}", set, serde_json::to_string(&set).unwrap());
    let mut m2 = back.clone();
    m2.sort_keys();
    m2.shift_remove("b");
    println!("{}", serde_json::to_string_pretty(&m2).unwrap());
}
