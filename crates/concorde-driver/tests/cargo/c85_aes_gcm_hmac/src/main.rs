use aes_gcm::{Aes256Gcm, Key, KeyInit, Nonce, aead::{Aead, Payload}};
use hmac::{Hmac, Mac};
use sha2::Sha256;

type HmacSha256 = Hmac<Sha256>;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn main() {
    let key_bytes = [0x42u8; 32];
    let key = Key::<Aes256Gcm>::from_slice(&key_bytes);
    let cipher = Aes256Gcm::new(key);
    let nonce = Nonce::from_slice(b"unique nonce");
    let aad = b"concorde-header";
    let plaintext = b"Authenticated encryption on Apple Silicon!";

    let ct = cipher.encrypt(nonce, Payload { msg: plaintext.as_ref(), aad: aad.as_ref() }).expect("encrypt");
    let pt = cipher.decrypt(nonce, Payload { msg: ct.as_ref(), aad: aad.as_ref() }).expect("decrypt");
    assert_eq!(pt, plaintext);
    let bad = cipher.decrypt(nonce, Payload { msg: ct.as_ref(), aad: b"wrong-aad".as_ref() }).is_err();

    let mut mac = <HmacSha256 as Mac>::new_from_slice(b"super-secret-key").expect("hmac key");
    mac.update(&ct);
    let tag = mac.finalize().into_bytes();
    println!("ct={} ok={} bad_aad={} hmac={}", hex(&ct), pt == plaintext, bad, hex(&tag));
}
