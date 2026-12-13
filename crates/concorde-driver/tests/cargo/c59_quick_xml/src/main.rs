use quick_xml::events::{BytesEnd, BytesStart, BytesText, Event};
use quick_xml::reader::Reader;
use quick_xml::writer::Writer;
use std::io::Cursor;

fn main() {
    let xml = r#"<?xml version="1.0"?><catalog lang="en"><book id="1" year="2001"><title>Rust &amp; You</title></book><book id="2"><title>Zig</title><!-- c --></book><empty/></catalog>"#;
    let mut r = Reader::from_str(xml);
    r.config_mut().trim_text(true);
    let mut depth = 0;
    loop {
        match r.read_event().unwrap() {
            Event::Start(e) => {
                let attrs: Vec<String> = e
                    .attributes()
                    .map(|a| {
                        let a = a.unwrap();
                        format!("{}={}", a.key.into_inner(), a.unescape_value().unwrap())
                    })
                    .collect();
                println!("{}<{} {:?}>", "  ".repeat(depth), e.name().into_inner(), attrs);
                depth += 1;
            }
            Event::End(_) => depth -= 1,
            Event::Empty(e) => println!("{}<{}/>", "  ".repeat(depth), e.name().into_inner()),
            Event::Text(t) => println!("{}text {:?}", "  ".repeat(depth), t.into_inner()),
            Event::GeneralRef(g) => println!("{}ref {:?}", "  ".repeat(depth), g.into_inner()),
            Event::Comment(c) => println!("{}comment {:?}", "  ".repeat(depth), c.into_inner()),
            Event::Decl(d) => println!("decl {:?}", d.version().ok()),
            Event::Eof => break,
            other => println!("other {:?}", other),
        }
    }
    let mut w = Writer::new_with_indent(Cursor::new(Vec::new()), b' ', 2);
    let mut start = BytesStart::new("root");
    start.push_attribute(("k", "v<1>"));
    w.write_event(Event::Start(start)).unwrap();
    w.write_event(Event::Text(BytesText::new("a & b"))).unwrap();
    w.write_event(Event::End(BytesEnd::new("root"))).unwrap();
    println!("{}", String::from_utf8(w.into_inner().into_inner()).unwrap());
    let mut bad = Reader::from_str("<a><b></a>");
    let mut n = 0;
    loop {
        match bad.read_event() {
            Ok(Event::Eof) => break,
            Ok(_) => n += 1,
            Err(e) => {
                println!("error after {n}: {e}");
                break;
            }
        }
    }
}
