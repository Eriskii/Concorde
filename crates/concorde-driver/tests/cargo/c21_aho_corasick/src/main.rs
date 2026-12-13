use aho_corasick::{AhoCorasick, MatchKind};

fn main() {
    let patterns = ["apple", "maple", "snapple", "app"];
    let hay = "Nobody likes maple in their apple flavored Snapple. app!";
    let ac = AhoCorasick::new(patterns).unwrap();
    for m in ac.find_iter(hay) {
        println!("{} {}..{} {}", m.pattern().as_usize(), m.start(), m.end(), &hay[m.start()..m.end()]);
    }
    let ac2 = AhoCorasick::builder().ascii_case_insensitive(true).match_kind(MatchKind::LeftmostLongest).build(patterns).unwrap();
    let found: Vec<_> = ac2.find_iter(hay).map(|m| (m.pattern().as_usize(), m.start())).collect();
    println!("{found:?}");
    let replaced = ac.replace_all(hay, &["fruit", "tree", "drink", "program"]);
    println!("{replaced}");
    let overlapping: Vec<_> = ac.find_overlapping_iter("snapple").map(|m| m.pattern().as_usize()).collect();
    println!("{overlapping:?}");
    println!("{}", ac.is_match("xx app xx"));
}
