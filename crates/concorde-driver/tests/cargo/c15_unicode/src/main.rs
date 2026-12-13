use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

fn main() {
    for c in ['a', '_', '1', 'é', 'λ', '中', '😀', '\u{200d}'] {
        println!("{c:?} start={} cont={}", unicode_ident::is_xid_start(c), unicode_ident::is_xid_continue(c));
    }
    for s in ["hello", "中文字", "😀👍", "e\u{301}", "\t"] {
        println!("{s:?} width={} cjk={}", s.width(), s.width_cjk());
    }
    let text = "The quick (\"brown\") fox can't jump 32.3 feet, right? 🇺🇸👨‍👩‍👧";
    let words: Vec<&str> = text.unicode_words().collect();
    println!("{words:?}");
    let graphemes: Vec<&str> = "a̐éö̲\r\n🇺🇸👨‍👩‍👧".graphemes(true).collect();
    println!("{graphemes:?} {}", graphemes.len());
    let sentences: Vec<&str> = "One. Two? Three! Four".unicode_sentences().collect();
    println!("{sentences:?}");
    let bounds: Vec<(usize, &str)> = "ab cd".split_word_bound_indices().collect();
    println!("{bounds:?}");
}
