use std::io::{Read, Seek, SeekFrom, Write};

fn main() {
    let mut f = tempfile::tempfile().unwrap();
    writeln!(f, "hello temp").unwrap();
    f.seek(SeekFrom::Start(0)).unwrap();
    let mut s = String::new();
    f.read_to_string(&mut s).unwrap();
    print!("{s}");
    let dir = tempfile::Builder::new().prefix("c52-").tempdir().unwrap();
    let name = dir.path().file_name().unwrap().to_string_lossy().to_string();
    println!("prefix ok: {}", name.starts_with("c52-"));
    let mut nf = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
    nf.write_all(b"named").unwrap();
    let p = nf.path().to_path_buf();
    println!("exists {}", p.exists());
    println!("{:?}", std::fs::read_to_string(&p).unwrap());
    let kept = nf.into_temp_path();
    drop(kept);
    println!("exists after drop {}", p.exists());
    let dp = dir.path().to_path_buf();
    dir.close().unwrap();
    println!("dir exists {}", dp.exists());
}
