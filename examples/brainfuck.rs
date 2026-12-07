#![allow(unused)]

// Real Brainfuck interpreter written in Rust: executes a BF program that computes
// ASCII output & numeric results on a 256-cell byte tape.

fn run_bf(program: &str) -> i64 {
    let code = program.as_bytes();
    let code_len = code.len();
    let mut tape: [u8; 256] = [0; 256];
    let mut pc: usize = 0;
    let mut dp: usize = 0;
    let mut out_hash: i64 = 0;
    let mut out_count: i64 = 0;

    while pc < code_len {
        let op = code[pc];
        if op == b'>' as u8 {
            dp = (dp + 1) & 255;
        } else if op == b'<' as u8 {
            dp = (dp + 255) & 255;
        } else if op == b'+' as u8 {
            tape[dp] = (((tape[dp] as i64) + 1) & 255) as u8;
        } else if op == b'-' as u8 {
            tape[dp] = (((tape[dp] as i64) + 255) & 255) as u8;
        } else if op == b'.' as u8 {
            let ch = tape[dp] as i64;
            out_hash = (out_hash * 131 + ch) & 0x7FFF_FFFF;
            out_count += 1;
        } else if op == b'[' as u8 {
            if tape[dp] == 0 {
                let mut depth: i64 = 1;
                while depth > 0 {
                    pc += 1;
                    if code[pc] == b'[' as u8 {
                        depth += 1;
                    } else if code[pc] == b']' as u8 {
                        depth -= 1;
                    }
                }
            }
        } else if op == b']' as u8 {
            if tape[dp] != 0 {
                let mut depth: i64 = 1;
                while depth > 0 {
                    pc -= 1;
                    if code[pc] == b']' as u8 {
                        depth += 1;
                    } else if code[pc] == b'[' as u8 {
                        depth -= 1;
                    }
                }
            }
        }
        pc += 1;
    }

    println!("bf emitted {} chars, hash = {}", out_count, out_hash);
    out_hash
}

fn main() {
    // Classic BF program that outputs "Hello World!\n" (13 chars)
    let hello_bf =
        "++++++++[>++++[>++>+++>+++>+<<<<-]>+>+>->>+[<]<-]>>.>---.+++++++..+++.>>.<-.<.+++.------.--------.>>+.>++.";
    let h = run_bf(hello_bf);
    println!("done: {}", h);
}
