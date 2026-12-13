use chrono::{Datelike, Duration, NaiveDate, NaiveDateTime, NaiveTime, Timelike, Weekday};

fn main() {
    let d = NaiveDate::from_ymd_opt(2024, 2, 28).unwrap();
    println!("{d} {} {:?} {}", d.succ_opt().unwrap(), d.weekday(), d.ordinal());
    let later = d + Duration::days(400);
    println!("{later} {} {}", later.year(), (later - d).num_weeks());
    let t = NaiveTime::from_hms_milli_opt(23, 59, 58, 750).unwrap();
    let dt = NaiveDateTime::new(d, t) + Duration::milliseconds(1500);
    println!("{dt} {} {}", dt.hour(), dt.format("%Y-%m-%d %H:%M:%S%.3f %a %j"));
    let parsed = NaiveDateTime::parse_from_str("2001-09-09 01:46:40", "%Y-%m-%d %H:%M:%S").unwrap();
    println!("{} {}", parsed.and_utc().timestamp(), parsed.and_utc().to_rfc3339());
    let mondays = d.iter_days().take(30).filter(|x| x.weekday() == Weekday::Mon).count();
    println!("{mondays} {:?}", NaiveDate::from_isoywd_opt(2020, 53, Weekday::Fri));
    println!("{:?}", "2023-13-01".parse::<NaiveDate>().is_err());
}
