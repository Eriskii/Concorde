use async_trait::async_trait;
use num_enum::{IntoPrimitive, TryFromPrimitive};

#[derive(Debug, Eq, PartialEq, Copy, Clone, IntoPrimitive, TryFromPrimitive)]
#[repr(u8)]
enum Op {
    Add = 1,
    Mul = 2,
    Sub = 3,
}

#[async_trait]
trait Evaluator: Send + Sync {
    async fn eval(&self, op: Op, a: i64, b: i64) -> i64;
}

struct Calc {
    bias: i64,
}

#[async_trait]
impl Evaluator for Calc {
    async fn eval(&self, op: Op, a: i64, b: i64) -> i64 {
        let base = match op {
            Op::Add => a + b,
            Op::Mul => a * b,
            Op::Sub => a - b,
        };
        base + self.bias
    }
}

fn main() {
    let ev: Box<dyn Evaluator> = Box::new(Calc { bias: 5 });
    let results = pollster::block_on(async {
        let mut out = Vec::new();
        for raw in [1u8, 2, 3, 99] {
            match Op::try_from(raw) {
                Ok(op) => {
                    let v = ev.eval(op, 12, 4).await;
                    let code: u8 = op.into();
                    out.push(format!("{op:?}({code})={v}"));
                }
                Err(_) => out.push(format!("invalid({raw})")),
            }
        }
        out
    });
    println!("{}", results.join(", "));
}
