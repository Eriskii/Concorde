use unicode_normalization::UnicodeNormalization;

fn main() {
    for s in ["e\u{301}", "\u{e9}", "Å", "ﬁ", "한국어", "\u{1e9b}\u{323}"] {
        let nfc: String = s.nfc().collect();
        let nfd: String = s.nfd().collect();
        let nfkc: String = s.nfkc().collect();
        println!("{:?} nfc={:?} nfd={:?} nfkc={:?}", s, nfc, nfd.chars().count(), nfkc);
    }
    println!("{}", unicode_normalization::is_nfc("abc\u{301}"));
    let (bytes, enc, bad) = encoding_rs::SHIFT_JIS.encode("日本語テキスト");
    println!("{:?} {} {}", bytes, enc.name(), bad);
    let (text, enc2, bad2) = encoding_rs::SHIFT_JIS.decode(&bytes);
    println!("{} {} {}", text, enc2.name(), bad2);
    let (t, _, bad3) = encoding_rs::WINDOWS_1252.decode(&[0x80, 0x41, 0xe9, 0x9f]);
    println!("{:?} {}", t, bad3);
    let (u, _, bad4) = encoding_rs::UTF_8.decode(&[0x61, 0xff, 0x62]);
    println!("{:?} {}", u, bad4);
    println!("{:?}", encoding_rs::Encoding::for_label(b"latin1").map(|e| e.name()));
    let (g, _, _) = encoding_rs::GBK.encode("中文");
    println!("{:?}", g);
}
