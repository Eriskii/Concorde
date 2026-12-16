use rkyv::{Archive, Deserialize, Serialize, rancor::Error};

#[derive(Archive, Deserialize, Serialize, Debug, PartialEq)]
enum Kind {
    Point(i32, i32),
    Named { label: String, weight: u32 },
}

#[derive(Archive, Deserialize, Serialize, Debug, PartialEq)]
struct Scene {
    version: u32,
    items: Vec<Kind>,
    flags: [bool; 4],
}

fn main() {
    let scene = Scene {
        version: 8,
        items: vec![
            Kind::Point(10, -20),
            Kind::Named { label: "hero".into(), weight: 750 },
            Kind::Point(33, 44),
        ],
        flags: [true, false, true, true],
    };
    let bytes = rkyv::to_bytes::<Error>(&scene).expect("rkyv serialize");
    let archived = rkyv::access::<ArchivedScene, Error>(&bytes).expect("rkyv access");
    println!("bytes={} arch_ver={} arch_items={}", bytes.len(), archived.version, archived.items.len());
    let decoded = rkyv::deserialize::<Scene, Error>(archived).expect("rkyv deserialize");
    assert_eq!(scene, decoded);
    println!("decoded={decoded:?}");
}
