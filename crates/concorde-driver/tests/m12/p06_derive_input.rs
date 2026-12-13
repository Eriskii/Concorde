//@ proc-macro: fieldlist.rs
// What a derive is given: the item configured (`cfg`-false fields and their commas gone, `cfg_attr` replaced by
// what it gives, the `derive` attribute left out, other attributes kept) and its helper attributes, which are inert.
extern crate fieldlist;
use fieldlist::FieldList;

#[derive(FieldList, Debug)]
#[allow(dead_code)]
struct Record {
    id: u64,
    #[skip]
    cache: Vec<u8>,
    #[cfg(any())]
    gone: bool,
    #[cfg_attr(all(), skip)]
    scratch: String,
    #[cfg_attr(any(), skip)]
    name: String,
}

fn main() {
    println!("{:?}", Record::field_list());
    println!("{}", Record::input());
    let r = Record { id: 1, cache: vec![], scratch: String::new(), name: "n".into() };
    println!("{:?}", r);
}
