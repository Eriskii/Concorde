// docs/SIZING.md "strings": String building, formatting, split, parse, chars.
fn main() {
    let mut s = String::new();
    for i in 0..5 {
        s.push_str(&format!("{}-", i));
    }
    s.pop();
    println!("{}", s);
    let parts: Vec<&str> = s.split('-').collect();
    println!("{:?} {}", parts, parts.len());
    let nums: Vec<i32> = parts.iter().map(|p| p.parse().unwrap()).collect();
    println!("{:?}", nums);
    let text = "Hello, Wörld! héllo";
    println!("{} {} {}", text.len(), text.chars().count(), text.to_uppercase());
    let words: Vec<String> = text.split_whitespace().map(|w| w.chars().rev().collect()).collect();
    println!("{}", words.join(" "));
    println!("{:>8}|{:<6}|{:^7}|{:08.3}", "right", "left", "mid", 3.14159);
    println!("{}", text.replace("llo", "LLO"));
    let found = text.find("Wörld");
    println!("{:?} {}", found, text.starts_with("Hello"));
}
