use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};

fn main() {
    let data = b"Concorde compiles Rust on the GPU \x00\xff\x10";
    let h = hex::encode(data);
    println!("{h}");
    println!("{}", hex::encode_upper(&data[..4]));
    println!("{:?}", hex::decode(&h).map(|v| v == data));
    println!("{:?}", hex::decode("zz").map_err(|e| e.to_string()));
    let b = STANDARD.encode(data);
    println!("{b}");
    println!("{}", URL_SAFE_NO_PAD.encode(data));
    println!("{:?}", STANDARD.decode(&b).map(|v| v.len()));
    println!("{:?}", STANDARD.decode("!!!").map_err(|e| e.to_string()));
    for n in 0..6 {
        println!("{}", STANDARD.encode(&b"abcde"[..n]));
    }
}
