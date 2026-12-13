use percent_encoding::{percent_decode_str, utf8_percent_encode, AsciiSet, CONTROLS, NON_ALPHANUMERIC};

const FRAGMENT: &AsciiSet = &CONTROLS.add(b' ').add(b'"').add(b'<').add(b'>').add(b'`');

fn main() {
    for s in ["hello world", "a/b?c=d&e", "ünïcödé", "<tag> \"q\""] {
        println!("{} | {}", utf8_percent_encode(s, NON_ALPHANUMERIC), utf8_percent_encode(s, FRAGMENT));
    }
    println!("{}", percent_decode_str("caf%C3%A9%20au%20lait").decode_utf8().unwrap());
    println!("{:?}", percent_decode_str("%FF%FE").decode_utf8().is_err());
    println!("{:?}", percent_decode_str("100%").collect::<Vec<u8>>());
}
