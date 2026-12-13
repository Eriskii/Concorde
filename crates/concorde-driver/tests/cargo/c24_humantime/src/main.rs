use std::time::Duration;

fn main() {
    for d in [Duration::from_secs(0), Duration::from_millis(1500), Duration::from_secs(3661), Duration::from_secs(86400 * 400 + 5), Duration::new(1, 7)] {
        println!("{}", humantime::format_duration(d));
    }
    for s in ["1h 30m", "2days 3hours", "15ms", "1y", "nonsense", "5 min"] {
        println!("{s}: {:?}", humantime::parse_duration(s).map_err(|e| e.to_string()));
    }
    let t = std::time::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    println!("{}", humantime::format_rfc3339_seconds(t));
    println!("{:?}", humantime::parse_rfc3339("2024-02-29T12:00:00Z").map(|t| t.duration_since(std::time::UNIX_EPOCH).unwrap().as_secs()));
}
