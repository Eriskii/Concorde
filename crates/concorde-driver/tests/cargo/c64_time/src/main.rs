use time::macros::{date, datetime, format_description, time};
use time::{Date, Duration, Month, OffsetDateTime, PrimitiveDateTime, UtcOffset, Weekday};

fn main() {
    let d = date!(2024 - 02 - 28);
    println!("{} {} {:?} {}", d, d.next_day().unwrap(), d.weekday(), d.ordinal());
    println!("{}", d + Duration::days(2));
    let dt = datetime!(2026-12-13 08:45:30.25);
    println!("{} {:?}", dt, dt.month());
    let fmt = format_description!("[year]/[month]/[day] [hour]:[minute]:[second]");
    println!("{}", dt.format(&fmt).unwrap());
    let p = PrimitiveDateTime::parse("1999/12/31 23:59:59", &fmt).unwrap();
    println!("{} {}", p, (dt - p).whole_days());
    let off = dt.assume_offset(UtcOffset::from_hms(-5, 30, 0).unwrap());
    println!("{} {}", off, off.unix_timestamp());
    println!("{}", OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap());
    let rfc = off.format(&time::format_description::well_known::Rfc3339).unwrap();
    println!("{rfc}");
    println!("{:?}", Date::from_calendar_date(2023, Month::February, 29).is_err());
    println!("{}", Date::from_iso_week_date(2026, 1, Weekday::Monday).unwrap());
    println!("{} {}", time!(23:59:59) + Duration::seconds(2), Duration::minutes(135));
    let fd = time::format_description::parse("[weekday repr:short], [day padding:none] [month repr:long]").unwrap();
    println!("{}", d.format(&fd).unwrap());
}
