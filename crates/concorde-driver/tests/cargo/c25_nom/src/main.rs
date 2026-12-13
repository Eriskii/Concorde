use nom::branch::alt;
use nom::bytes::complete::{tag, take_while1};
use nom::character::complete::{char, digit1, multispace0};
use nom::combinator::{map, map_res};
use nom::multi::separated_list0;
use nom::sequence::{delimited, preceded, separated_pair};
use nom::IResult;

#[derive(Debug)]
enum Value {
    Num(i64),
    Name(String),
    List(Vec<Value>),
}

fn num(i: &str) -> IResult<&str, Value> {
    map(map_res(digit1, |s: &str| s.parse::<i64>()), Value::Num)(i)
}

fn name(i: &str) -> IResult<&str, Value> {
    map(take_while1(|c: char| c.is_alphabetic()), |s: &str| Value::Name(s.to_string()))(i)
}

fn list(i: &str) -> IResult<&str, Value> {
    map(delimited(char('['), separated_list0(preceded(multispace0, char(',')), preceded(multispace0, value)), char(']')), Value::List)(i)
}

fn value(i: &str) -> IResult<&str, Value> {
    alt((num, name, list))(i)
}

fn main() {
    for s in ["42", "abc", "[1, two, [3, four], []]", "[1,", "key=[9,8]"] {
        println!("{s}: {:?}", value(s));
    }
    let kv = separated_pair(take_while1(|c: char| c.is_alphanumeric()), tag("="), value);
    let mut kv = kv;
    println!("{:?}", kv("key=[9,8]"));
}
