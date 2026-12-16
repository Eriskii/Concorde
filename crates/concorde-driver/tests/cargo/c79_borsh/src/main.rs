use borsh::{BorshDeserialize, BorshSerialize};
use std::collections::BTreeMap;

#[derive(Debug, PartialEq, BorshSerialize, BorshDeserialize)]
enum Action {
    Ping(u32),
    Transfer { from: String, to: String, amount: u128 },
    Batch(Vec<u16>),
}

#[derive(Debug, PartialEq, BorshSerialize, BorshDeserialize)]
struct Envelope {
    nonce: u64,
    actions: Vec<Action>,
    meta: BTreeMap<String, String>,
}

fn main() {
    let mut meta = BTreeMap::new();
    meta.insert("net".into(), "mainnet".into());
    meta.insert("ver".into(), "1.9".into());
    let env = Envelope {
        nonce: 77,
        actions: vec![
            Action::Ping(9),
            Action::Transfer { from: "alice".into(), to: "bob".into(), amount: 1_000_000_000_000 },
            Action::Batch(vec![1, 2, 3, 5, 8, 13]),
        ],
        meta,
    };
    let bytes = borsh::to_vec(&env).expect("borsh encode");
    let decoded = Envelope::try_from_slice(&bytes).expect("borsh decode");
    assert_eq!(env, decoded);
    println!("len={} eq={} decoded={decoded:?}", bytes.len(), env == decoded);
}
