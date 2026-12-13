//! A small container for the workloads `dump` writes and the benchmarks replay: named sections of `u32` or `u8`
//! words, written and read whole. Not a format anything else reads; it only has to be quick and checked.

use std::collections::BTreeMap;
use std::io::{Read, Write};

const MAGIC: &[u8; 8] = b"CGPU2v01";

#[derive(Default)]
pub struct Sections {
    pub words: BTreeMap<String, Vec<u32>>,
    pub bytes: BTreeMap<String, Vec<u8>>,
}

impl Sections {
    pub fn put(&mut self, name: &str, v: Vec<u32>) {
        self.words.insert(name.to_string(), v);
    }

    pub fn put_bytes(&mut self, name: &str, v: Vec<u8>) {
        self.bytes.insert(name.to_string(), v);
    }

    pub fn get(&self, name: &str) -> Result<&[u32], String> {
        self.words.get(name).map(|v| v.as_slice()).ok_or_else(|| format!("section {name} missing"))
    }

    pub fn get_bytes(&self, name: &str) -> Result<&[u8], String> {
        self.bytes.get(name).map(|v| v.as_slice()).ok_or_else(|| format!("section {name} missing"))
    }

    pub fn write(&self, path: &std::path::Path) -> Result<(), String> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        let mut put = |name: &str, width: u8, data: &[u8], n: u64| {
            out.push(name.len() as u8);
            out.extend_from_slice(name.as_bytes());
            out.push(width);
            out.extend_from_slice(&n.to_le_bytes());
            out.extend_from_slice(data);
        };
        for (k, v) in &self.words {
            let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
            put(k, 4, &bytes, v.len() as u64);
        }
        for (k, v) in &self.bytes {
            put(k, 1, v, v.len() as u64);
        }
        let mut f = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        f.write_all(&out).map_err(|e| e.to_string())
    }

    pub fn read(path: &std::path::Path) -> Result<Sections, String> {
        let mut buf = Vec::new();
        std::fs::File::open(path)
            .and_then(|mut f| f.read_to_end(&mut buf))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if buf.len() < 8 || &buf[..8] != MAGIC {
            return Err(format!("{}: not a gpu2 dump", path.display()));
        }
        let mut s = Sections::default();
        let mut p = 8usize;
        let take = |p: &mut usize, n: usize| -> Result<std::ops::Range<usize>, String> {
            let r = *p..*p + n;
            if r.end > buf.len() {
                return Err("truncated dump".to_string());
            }
            *p = r.end;
            Ok(r)
        };
        while p < buf.len() {
            let nl = buf[take(&mut p, 1)?][0] as usize;
            let name = String::from_utf8_lossy(&buf[take(&mut p, nl)?]).to_string();
            let width = buf[take(&mut p, 1)?][0];
            let n = u64::from_le_bytes(buf[take(&mut p, 8)?].try_into().unwrap()) as usize;
            match width {
                4 => {
                    let r = take(&mut p, 4 * n)?;
                    let v = buf[r].as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
                    s.words.insert(name, v);
                }
                1 => {
                    let r = take(&mut p, n)?;
                    s.bytes.insert(name, buf[r].to_vec());
                }
                w => return Err(format!("section {name}: width {w}")),
            }
        }
        Ok(s)
    }
}
