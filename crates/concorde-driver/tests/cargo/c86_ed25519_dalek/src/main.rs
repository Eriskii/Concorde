use ed25519_dalek::{Signature, Signer, SigningKey, Verifier};

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn main() {
    let seed = [7u8; 32];
    let sk = SigningKey::from_bytes(&seed);
    let vk = sk.verifying_key();
    let msg = b"concorde deterministic ed25519 signature";
    let sig: Signature = sk.sign(msg);
    let ok = vk.verify(msg, &sig).is_ok();
    let bad = vk.verify(b"tampered message", &sig).is_err();
    println!("vk={} sig={} ok={ok} bad={bad}", hex(vk.as_bytes()), hex(&sig.to_bytes()[..16]));
}
