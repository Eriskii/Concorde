use jiff::{Span, Timestamp, ToSpan, civil};

fn main() {
    let d1 = civil::date(2026, 2, 28);
    let d2 = d1.checked_add(3.days()).unwrap();
    let dt = d2.at(14, 30, 15, 500_000_000);
    let dt2 = dt.checked_add(2.hours().minutes(45)).unwrap();
    let span: Span = d1.until(d2).unwrap();

    let ts: Timestamp = "2026-12-15T18:30:00Z".parse().unwrap();
    let ts2 = ts.checked_add(90.minutes()).unwrap();
    let diff = ts.until(ts2).unwrap();
    println!("d1={d1} d2={d2} dt2={dt2} span={span} ts2={ts2} diff_secs={}", diff.get_seconds());
}
