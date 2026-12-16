use object::write::{Object, StandardSection, Symbol, SymbolSection};
use object::{Architecture, BinaryFormat, Endianness, Object as _, ObjectSection as _, ObjectSymbol as _, SymbolFlags, SymbolKind, SymbolScope};

fn main() {
    let mut obj = Object::new(BinaryFormat::MachO, Architecture::Aarch64, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);
    let sym_name = b"_ZN8concorde4demo3run17h1234567890abcdefE";
    let code: [u8; 8] = [0x00, 0x00, 0x80, 0xd2, 0xc0, 0x03, 0x5f, 0xd6]; // mov x0, #0; ret
    let off = obj.append_section_data(text, &code, 4);
    obj.add_symbol(Symbol {
        name: sym_name.to_vec(),
        value: off,
        size: code.len() as u64,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text),
        flags: SymbolFlags::None,
    });
    let bytes = obj.write().expect("write macho");

    let file = object::File::parse(bytes.as_slice()).expect("parse macho");
    let mut syms: Vec<(String, String, u64)> = file
        .symbols()
        .filter_map(|s| {
            let n = s.name().ok()?;
            let dem = format!("{:#}", rustc_demangle::demangle(n));
            Some((n.to_string(), dem, s.address()))
        })
        .collect();
    syms.sort();
    let text_len = file.section_by_name("__text").map(|s| s.data().unwrap().len()).unwrap_or(0);
    println!("macho_bytes={} text_len={text_len} syms={syms:?}", bytes.len());
}
