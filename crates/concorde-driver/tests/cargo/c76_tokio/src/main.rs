use std::sync::Arc;
use tokio::sync::{Mutex, mpsc, oneshot};

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let (tx, mut rx) = mpsc::channel::<u32>(8);
    let acc = Arc::new(Mutex::new(0u64));
    let acc2 = acc.clone();

    let prod = tokio::spawn(async move {
        for i in 1..=10u32 {
            tx.send(i * 3).await.unwrap();
        }
    });

    let cons = tokio::spawn(async move {
        let mut collected = Vec::new();
        while let Some(v) = rx.recv().await {
            *acc2.lock().await += v as u64;
            collected.push(v);
        }
        collected
    });

    let (otx, orx) = oneshot::channel::<&'static str>();
    let _ = otx.send("tokio-ok");
    let (p_res, c_res, o_res) = tokio::join!(prod, cons, orx);
    p_res.unwrap();
    let collected = c_res.unwrap();
    let msg = o_res.unwrap();
    let total = *acc.lock().await;
    println!("msg={msg} total={total} count={} items={collected:?}", collected.len());
}
