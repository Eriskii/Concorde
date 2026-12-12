// A hand-written join of two futures and a tiny task queue: futures that return `Pending` and are polled again,
// borrowing locals across awaits, `Box<dyn Future>` and `Pin<Box<..>>`.
use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

struct YieldNow(u32);
impl Future for YieldNow {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        if self.0 == 0 {
            Poll::Ready(())
        } else {
            self.0 -= 1;
            Poll::Pending
        }
    }
}

async fn worker(id: u32, log: Rc<RefCell<Vec<String>>>, rounds: u32) -> u32 {
    let mut sum = 0;
    let local = vec![id; 3];
    let view = &local;
    for r in 0..rounds {
        log.borrow_mut().push(format!("w{id} round {r}"));
        YieldNow(1).await;
        sum += view.iter().sum::<u32>();
    }
    sum
}

fn run_all(mut tasks: Vec<Pin<Box<dyn Future<Output = u32>>>>) -> Vec<u32> {
    let mut cx = Context::from_waker(Waker::noop());
    let mut out = vec![None; tasks.len()];
    let mut live = tasks.len();
    while live > 0 {
        for (i, t) in tasks.iter_mut().enumerate() {
            if out[i].is_some() {
                continue;
            }
            if let Poll::Ready(v) = t.as_mut().poll(&mut cx) {
                out[i] = Some(v);
                live -= 1;
            }
        }
    }
    out.into_iter().map(|x| x.unwrap()).collect()
}

fn main() {
    let log = Rc::new(RefCell::new(vec![]));
    let tasks: Vec<Pin<Box<dyn Future<Output = u32>>>> = vec![
        Box::pin(worker(1, log.clone(), 2)),
        Box::pin(worker(2, log.clone(), 3)),
        Box::pin(async { 100 }),
    ];
    let res = run_all(tasks);
    println!("{res:?}");
    for l in log.borrow().iter() {
        println!("{l}");
    }
}
