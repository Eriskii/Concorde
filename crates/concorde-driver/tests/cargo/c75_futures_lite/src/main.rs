use async_lock::{Mutex, RwLock};
use futures_lite::{future, stream, StreamExt};

fn main() {
    let out = future::block_on(async {
        let (tx, rx) = async_channel::bounded::<u32>(4);
        let shared = Mutex::new(Vec::new());
        let rw = RwLock::new(100u32);

        let producer = async {
            for i in 1..=8u32 {
                tx.send(i * i).await.unwrap();
            }
            drop(tx);
        };
        let consumer = async {
            while let Ok(v) = rx.recv().await {
                shared.lock().await.push(v);
            }
            *rw.write().await += 23;
        };
        future::zip(producer, consumer).await;

        let s = stream::iter(1..=6u32).filter(|x| x % 2 == 0).map(|x| x * 10);
        let evens: Vec<u32> = s.collect().await;
        let first = future::or(future::ready(7u32), future::pending::<u32>()).await;
        let items = shared.into_inner();
        let rw_val = *rw.read().await;
        (items, rw_val, evens, first)
    });
    println!("items={:?} rw={} evens={:?} first={}", out.0, out.1, out.2, out.3);
}
