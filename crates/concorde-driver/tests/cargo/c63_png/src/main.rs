fn main() {
    let (w, h) = (17u32, 9u32);
    let mut data = Vec::new();
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&[(x * 15) as u8, (y * 28) as u8, ((x + y) * 7) as u8, 255]);
        }
    }
    let mut out = Vec::new();
    {
        let mut e = png::Encoder::new(&mut out, w, h);
        e.set_color(png::ColorType::Rgba);
        e.set_depth(png::BitDepth::Eight);
        e.add_text_chunk("Title".to_string(), "c63".to_string()).unwrap();
        let mut wr = e.write_header().unwrap();
        wr.write_image_data(&data).unwrap();
    }
    println!("png bytes {} sig {:?}", out.len(), &out[..8]);
    let dec = png::Decoder::new(std::io::Cursor::new(&out[..]));
    let mut reader = dec.read_info().unwrap();
    let info = reader.info();
    println!("{}x{} {:?} {:?} texts {:?}", info.width, info.height, info.color_type, info.bit_depth,
        info.uncompressed_latin1_text.iter().map(|t| (t.keyword.clone(), t.text.clone())).collect::<Vec<_>>());
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buf).unwrap();
    println!("{:?} {}", frame.color_type, buf[..frame.buffer_size()] == data[..]);
    let sum: u64 = buf.iter().map(|&b| b as u64).sum();
    println!("{sum}");
    let bad = png::Decoder::new(std::io::Cursor::new(&b"\x89PNG\r\n\x1a\nbroken"[..])).read_info();
    println!("{}", bad.is_err());
}
