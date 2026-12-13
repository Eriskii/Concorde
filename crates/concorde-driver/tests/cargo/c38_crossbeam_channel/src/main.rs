use crossbeam_channel::{after, bounded, never, select, unbounded};
use std::thread;
use std::time::Duration;

fn main() {
    let (s, r) = unbounded();
    let h = thread::spawn(move || {
        for i in 0..10 {
            s.send(i).unwrap();
        }
    });
    h.join().unwrap();
    let v: Vec<i32> = r.iter().collect();
    println!("{:?}", v);

    let (s, r) = bounded(2);
    let p = thread::spawn(move || {
        for i in 0..5 {
            s.send(i * i).unwrap();
        }
    });
    let got: Vec<i32> = r.iter().collect();
    p.join().unwrap();
    println!("{:?}", got);

    let (s1, r1) = unbounded::<&str>();
    let (s2, r2) = unbounded::<i32>();
    s2.send(7).unwrap();
    select! {
        recv(r1) -> m => println!("r1 {:?}", m),
        recv(r2) -> m => println!("r2 {:?}", m),
    }
    drop(s1);
    select! {
        recv(r1) -> m => println!("r1 {:?}", m),
        default => println!("none"),
    }
    let t = after(Duration::from_millis(5));
    select! {
        recv(t) -> _ => println!("timeout"),
        recv(never::<i32>()) -> _ => println!("never"),
    }

    let (tx, rx) = bounded::<u64>(0);
    let (rtx, rrx) = unbounded();
    let ws: Vec<_> = (0..4)
        .map(|_| {
            let rx = rx.clone();
            let rtx = rtx.clone();
            thread::spawn(move || {
                for x in rx {
                    rtx.send(x * 2).unwrap();
                }
            })
        })
        .collect();
    drop(rtx);
    for i in 0..20 {
        tx.send(i).unwrap();
    }
    drop(tx);
    for w in ws {
        w.join().unwrap();
    }
    let mut res: Vec<u64> = rrx.iter().collect();
    res.sort();
    println!("{:?}", res);
    println!("{:?} {:?}", r2.try_recv(), r2.recv_timeout(Duration::from_millis(1)));
    drop(s2);
    println!("{:?} len {} cap {:?}", r2.recv(), r2.len(), r2.capacity());
}
