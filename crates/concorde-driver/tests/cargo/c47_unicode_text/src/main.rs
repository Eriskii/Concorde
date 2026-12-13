use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

fn main() {
    let s = "héllo wörld, 你好! 👨‍👩‍👧 e\u{301}";
    let g: Vec<&str> = s.graphemes(true).collect();
    println!("{} graphemes: {:?}", g.len(), g);
    let w: Vec<&str> = s.unicode_words().collect();
    println!("{:?}", w);
    println!("{:?}", "Hello, world. How are you?".split_sentence_bounds().collect::<Vec<_>>());
    println!("{:?}", s.split_word_bound_indices().take(5).collect::<Vec<_>>());
    for t in ["abc", "你好", "👨‍👩‍👧", "e\u{301}", "\t"] {
        println!("{:?} width {}", t, t.width());
    }
    let text = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs.";
    for line in textwrap::wrap(text, 20) {
        println!("|{line}|");
    }
    println!("{}", textwrap::fill("你好世界 这是一个测试 of wrapping mixed text", 12));
    println!("{}", textwrap::indent("a\nb\n", "> "));
    println!("{}", textwrap::dedent("    x\n      y\n"));
    let opts = textwrap::Options::new(16).initial_indent("* ").subsequent_indent("  ");
    println!("{}", textwrap::fill(text, &opts));
}
