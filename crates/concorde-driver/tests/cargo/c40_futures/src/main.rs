use futures::channel::{mpsc, oneshot};
use futures::executor::{block_on, LocalPool};
use futures::future::{self, join, join_all, select, Either, FutureExt};
use futures::stream::{self, StreamExt};
use futures::task::LocalSpawnExt;
use futures::SinkExt;
use std::cell::RefCell;
use std::rc::Rc;

async fn add(a: u32, b: u32) -> u32 {
    a + b
}

async fn chain(n: u32) -> u32 {
    let mut t = 0;
    for i in 0..n {
        t += add(i, 1).await;
    }
    t
}

fn main() {
    println!("{}", block_on(add(2, 3)));
    let (a, b) = block_on(join(add(1, 1), async { 10 }));
    println!("{a} {b}");
    println!("{:?}", block_on(join_all((0..5).map(|i| add(i, i)))));
    let s: Vec<u32> = block_on(stream::iter(1..=8).map(|x| x * 3).filter(|x| future::ready(x % 2 == 1)).collect());
    println!("{:?}", s);
    let (tx, rx) = oneshot::channel::<&str>();
    tx.send("hi").unwrap();
    println!("{:?}", block_on(rx));
    let (mut tx, rx) = mpsc::channel::<i32>(4);
    block_on(async move {
        for i in 0..3 {
            tx.send(i).await.unwrap();
        }
    });
    println!("{:?}", block_on(rx.collect::<Vec<_>>()));
    let r = block_on(async { futures::join!(add(1, 2), chain(4)) });
    println!("{:?}", r);
    let sel = block_on(select(future::ready(1).boxed(), future::pending::<i32>().boxed()));
    match sel {
        Either::Left((v, _)) => println!("left {v}"),
        Either::Right(_) => println!("right"),
    }
    let sum = block_on(stream::iter(vec![1, 2, 3]).fold(0, |acc, x| async move { acc + x }));
    println!("{sum}");
    let mut pool = LocalPool::new();
    let log = Rc::new(RefCell::new(Vec::new()));
    for i in 0..3 {
        let log = log.clone();
        pool.spawner().spawn_local(async move { log.borrow_mut().push(i * 100) }).unwrap();
    }
    pool.run();
    println!("{:?}", log.borrow());
    let res = block_on(async {
        let mut f = Box::pin(add(5, 5).fuse());
        let mut g = Box::pin(future::ready(1).fuse());
        let mut out = vec![];
        loop {
            futures::select! {
                x = f => out.push(x),
                y = g => out.push(y),
                complete => break,
            }
        }
        out.sort();
        out
    });
    println!("{:?}", res);
    let chunks: Vec<Vec<i32>> = block_on(stream::iter(0..7).chunks(3).collect());
    println!("{:?}", chunks);
}
