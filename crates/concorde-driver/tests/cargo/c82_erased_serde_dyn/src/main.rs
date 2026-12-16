use downcast_rs::{Downcast, impl_downcast};
use dyn_clone::DynClone;
use serde::Serialize;

trait Item: DynClone + Downcast + erased_serde::Serialize {
    fn tag(&self) -> &'static str;
}
impl_downcast!(Item);
dyn_clone::clone_trait_object!(Item);
erased_serde::serialize_trait_object!(Item);

#[derive(Clone, Serialize)]
struct Metric {
    name: String,
    value: i64,
}
impl Item for Metric {
    fn tag(&self) -> &'static str { "metric" }
}

#[derive(Clone, Serialize)]
struct Event {
    code: u16,
    ok: bool,
}
impl Item for Event {
    fn tag(&self) -> &'static str { "event" }
}

fn main() {
    let items: Vec<Box<dyn Item>> = vec![
        Box::new(Metric { name: "latency_ms".into(), value: 187 }),
        Box::new(Event { code: 200, ok: true }),
    ];
    let cloned = items.clone();
    let json = serde_json::to_string(&cloned).expect("erased json");
    let tags: Vec<&str> = cloned.iter().map(|i| i.tag()).collect();
    let val = cloned[0].downcast_ref::<Metric>().map(|m| m.value);
    let code = cloned[1].downcast_ref::<Event>().map(|e| e.code);
    println!("tags={tags:?} val={val:?} code={code:?} json={json}");
}
