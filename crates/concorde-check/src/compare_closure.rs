//! Closure kinds and captures against the oracle's `closure` and `capture` records (matched by closure def path).

use crate::compare::Report;
use crate::oracle::OBody;
use crate::result::BodyResult;

fn kind_name(k: u8) -> &'static str {
    ["Fn", "FnMut", "FnOnce"][k.min(2) as usize]
}

fn cap_name(k: u8) -> &'static str {
    ["ref", "ref_unique", "ref_mut", "value"][k.min(3) as usize]
}

impl Report {
    /// Returns whether every closure of the body matches exactly.
    pub fn closures(&mut self, path: &str, r: &BodyResult, o: &OBody) -> bool {
        let mut exact = true;
        for c in &r.closures {
            let Some(tk) = o.closures.get(&c.path) else {
                self.cl[4] += 1;
                continue;
            };
            self.cl[0] += 1;
            let oi = ["Fn", "FnMut", "FnOnce"].iter().position(|x| x == tk).unwrap_or(0);
            self.cl_kind[oi][c.kind.min(2) as usize] += 1;
            if kind_name(c.kind) == tk {
                self.cl[1] += 1;
            } else {
                exact = false;
                self.note("closure kind differs", format!("{}: ours {} theirs {tk}", c.path, kind_name(c.kind)));
            }
            let ours: Vec<(String, String, String)> =
                c.caps.iter().map(|(p, k, t)| (p.clone(), cap_name(*k).to_string(), t.clone())).collect();
            let theirs = o.captures.get(&c.path).cloned().unwrap_or_default();
            if ours == theirs {
                self.cl[2] += 1;
            } else {
                exact = false;
                let key = |v: &[(String, String, String)]| {
                    let mut x: Vec<(String, String)> = v.iter().map(|a| (a.0.clone(), a.1.clone())).collect();
                    x.sort();
                    x
                };
                if key(&ours) == key(&theirs) {
                    self.cl[3] += 1;
                    self.note(
                        "captures: same set, order/type differs",
                        format!("{path} {}: {ours:?} vs {theirs:?}", c.path),
                    );
                } else {
                    self.note("captures differ", format!("{} ours {ours:?} theirs {theirs:?}", c.path));
                }
            }
        }
        exact
    }

    fn note(&mut self, k: &str, s: String) {
        let v = self.examples.entry(k.to_string()).or_default();
        if v.len() < 12 {
            v.push(s);
        }
    }

    pub fn print_closures(&self) -> String {
        let c = &self.cl;
        let mut s = format!(
            "closures: {} compared | kind exact {} | captures exact {} | same (place,kind) set but order/type differs {} | no oracle record {}\n",
            c[0], c[1], c[2], c[3], c[4]
        );
        s += "  kind matrix (oracle row: ours Fn / FnMut / FnOnce):\n";
        for (i, n) in ["Fn", "FnMut", "FnOnce"].iter().enumerate() {
            s += &format!("    {n:<7} {:>5} {:>5} {:>5}\n", self.cl_kind[i][0], self.cl_kind[i][1], self.cl_kind[i][2]);
        }
        s
    }
}
