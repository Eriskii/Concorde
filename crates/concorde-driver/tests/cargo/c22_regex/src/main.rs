use regex::Regex;

fn main() {
    let re = Regex::new(r"(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})").unwrap();
    let text = "dates: 2024-01-15, 1999-12-31 and 2000-02-29.";
    for c in re.captures_iter(text) {
        println!("{} / {} / {}", &c["d"], &c["m"], &c["y"]);
    }
    println!("{}", re.replace_all(text, "$d.$m.$y"));
    let words = Regex::new(r"\b\w+\b").unwrap();
    println!("{}", words.find_iter("the cat sat on the mat").count());
    let ws = Regex::new(r"\s+").unwrap();
    println!("{:?}", ws.split("a  b\tc\n d").collect::<Vec<_>>());
    let set = regex::RegexSet::new([r"\d+", r"[a-z]+", r"^x"]).unwrap();
    println!("{:?}", set.matches("x123").into_iter().collect::<Vec<_>>());
    let ci = Regex::new(r"(?i)concorde").unwrap();
    println!("{} {:?}", ci.is_match("CONCORDE flies"), ci.find("the Concorde").map(|m| m.range()));
    println!("{:?}", Regex::new(r"(").map_err(|e| e.to_string().lines().count()));
    let bytes = regex::bytes::Regex::new(r"[\x00-\x1f]").unwrap();
    println!("{}", bytes.find_iter(b"a\x01b\x02c\n").count());
}
