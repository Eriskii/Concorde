// Output capture follows threads a test spawns (libtest's spawn hook), a panic in a spawned thread is seen through
// `join`, and the tests run on libtest's own threads (`thread::current().name()` is the test's name).
use std::sync::mpsc;
use std::thread;

#[test]
fn spawned_output() {
    let h = thread::spawn(|| {
        println!("from a spawned thread");
        7
    });
    assert_eq!(h.join().unwrap(), 8);
}

#[test]
fn child_panic_is_an_error() {
    let r = thread::spawn(|| panic!("child")).join();
    assert!(r.is_err());
}

#[test]
fn channel() {
    let (tx, rx) = mpsc::channel();
    for i in 0..4 {
        let tx = tx.clone();
        thread::spawn(move || tx.send(i * i).unwrap());
    }
    drop(tx);
    let mut v: Vec<i32> = rx.iter().collect();
    v.sort();
    assert_eq!(v, [0, 1, 4, 9]);
}

#[test]
fn thread_name() {
    println!("running as {:?}", thread::current().name());
    assert_eq!(thread::current().name(), Some("thread_name"));
    panic!("show the output");
}
