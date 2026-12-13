//! Pool: every worker runs every job once, barriers, panics, QoS, parking and shutdown.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use concorde_cpu::{Pool, PoolConfig, Qos};

#[test]
fn every_worker_runs_each_job_once() {
    for threads in [1, 2, 3, 7, 18] {
        let pool = Pool::new(threads);
        assert_eq!(pool.threads(), threads);
        let hits: Vec<AtomicUsize> = (0..threads).map(|_| AtomicUsize::new(0)).collect();
        for _ in 0..500 {
            pool.run(&|id| {
                hits[id].fetch_add(1, Ordering::Relaxed);
            });
        }
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 500), "threads={threads}");
    }
}

#[test]
fn jobs_run_before_the_tree_start_finished() {
    // The very first job right after `new` must still reach workers that have not started yet.
    for _ in 0..50 {
        let pool = Pool::new(18);
        let sum = AtomicUsize::new(0);
        pool.run(&|id| {
            sum.fetch_add(id + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 18 * 19 / 2);
    }
}

#[test]
fn barrier_orders_phases() {
    let pool = Pool::new(8);
    let slots: Vec<AtomicUsize> = (0..8).map(|_| AtomicUsize::new(0)).collect();
    let bad = AtomicUsize::new(0);
    for round in 1..=200 {
        pool.run(&|id| {
            slots[id].store(round, Ordering::Relaxed);
            assert!(pool.barrier());
            if slots[(id + 1) % 8].load(Ordering::Relaxed) != round {
                bad.fetch_add(1, Ordering::Relaxed);
            }
            assert!(pool.barrier());
        });
    }
    assert_eq!(bad.load(Ordering::Relaxed), 0);
}

#[test]
fn a_panic_is_reported_and_the_pool_keeps_working() {
    let pool = Pool::new(6);
    let gave_up = AtomicBool::new(false);
    let err = pool
        .broadcast(&|id| {
            if id == 3 {
                panic!("boom {id}");
            }
            // The others wait at a barrier the panicking worker never reaches; the abort flag frees them.
            if !pool.barrier() {
                gave_up.store(true, Ordering::Relaxed);
            }
        })
        .unwrap_err();
    assert!(err.contains("boom 3"), "{err}");
    assert!(gave_up.load(Ordering::Relaxed));
    let n = AtomicUsize::new(0);
    pool.run(&|_| {
        n.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(n.load(Ordering::Relaxed), 6);
}

#[test]
fn workers_park_and_wake() {
    let pool = Pool::with_config(PoolConfig { spin: Duration::from_millis(1), ..PoolConfig::new(6) });
    let n = AtomicUsize::new(0);
    for _ in 0..5 {
        std::thread::sleep(Duration::from_millis(30));
        let t = Instant::now();
        pool.run(&|_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert!(t.elapsed() < Duration::from_millis(20), "wake took {:?}", t.elapsed());
    }
    assert_eq!(n.load(Ordering::Relaxed), 30);
}

#[test]
fn qos_is_applied_to_workers_and_can_be_changed() {
    if !cfg!(target_vendor = "apple") {
        return;
    }
    let pool = Pool::new(4);
    let seen = |pool: &Pool| -> Vec<Option<Qos>> {
        let v = std::sync::Mutex::new(vec![None; pool.threads()]);
        pool.run(&|id| v.lock().unwrap()[id] = Qos::current());
        v.into_inner().unwrap()
    };
    let workers = seen(&pool);
    assert!(workers[1..].iter().all(|&q| q == Some(Qos::Utility)), "{workers:?}");
    let before = Qos::UserInitiated.set_current();
    pool.set_qos(Qos::UserInitiated);
    assert!(seen(&pool).iter().all(|&q| q == Some(Qos::UserInitiated)));
    pool.set_qos(Qos::Utility);
    assert_eq!(Qos::current(), Some(Qos::Utility));
    if let Some(q) = before {
        q.set_current();
    }
}

#[test]
fn dropping_a_pool_joins_its_workers() {
    for _ in 0..20 {
        let t = Instant::now();
        drop(Pool::new(18));
        assert!(t.elapsed() < Duration::from_millis(500));
    }
}

#[test]
fn the_shared_pool_is_one_pool() {
    let a = concorde_cpu::shared_pool() as *const Pool;
    let b = concorde_cpu::shared_pool() as *const Pool;
    assert_eq!(a, b);
    let n = AtomicUsize::new(0);
    concorde_cpu::shared_pool().run(&|_| {
        n.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(n.load(Ordering::Relaxed), concorde_cpu::shared_pool().threads());
}

/// Jobs that capture different state, back to back from several threads (one pool each), on more threads than cores:
/// every worker must run the closure of its own job. (The job pointer used to live in a block of `broadcast` that had
/// ended by the time a late worker read it, so such a worker called whatever the frame held next: a crash that came
/// and went with unrelated changes to the function.)
#[test]
fn every_worker_runs_the_closure_of_its_own_job_under_load() {
    let callers = 6;
    std::thread::scope(|s| {
        for c in 0..callers {
            s.spawn(move || {
                let pool = Pool::new(12);
                for round in 0..3000usize {
                    let tag = c * 1_000_000 + round;
                    let sum = AtomicUsize::new(0);
                    pool.run(&|id| {
                        // Reads the captured values, so a wrong closure or a stale environment shows.
                        sum.fetch_add(tag + id, Ordering::Relaxed);
                    });
                    let want: usize = (0..pool.threads()).map(|id| tag + id).sum();
                    assert_eq!(sum.load(Ordering::Relaxed), want, "caller {c}, round {round}");
                }
            });
        }
    });
}

#[test]
fn a_claimed_job_does_all_its_work_on_any_threads_that_join() {
    // Claimed jobs mixed with broadcasts and barriers: every item done exactly once, every broadcast on every worker.
    for threads in [1, 2, 5, 18] {
        let pool = Pool::new(threads);
        let hits: Vec<AtomicUsize> = (0..threads).map(|_| AtomicUsize::new(0)).collect();
        for round in 0..300 {
            let n = [0, 1, 3, 64, 1000][round % 5];
            let done: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            let next = AtomicUsize::new(0);
            pool.run_claimed(&|_| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    done[i].fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(done.iter().all(|d| d.load(Ordering::Relaxed) == 1), "threads={threads} round={round}");
            if round % 7 == 0 {
                pool.run(&|id| {
                    hits[id].fetch_add(1, Ordering::Relaxed);
                    assert!(pool.barrier());
                });
            }
        }
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 43), "threads={threads}");
    }
}

#[test]
fn a_claimed_job_returns_without_waiting_for_sleeping_workers() {
    // The caller's share takes everything: it must not wait for the parked workers to wake (they skip the job).
    let pool = Pool::new(8);
    let ran = AtomicUsize::new(0);
    for _ in 0..200 {
        std::thread::sleep(Duration::from_micros(300));
        pool.run_claimed(&|_| {
            ran.fetch_add(1, Ordering::Relaxed);
        });
    }
    // At least the caller each time; workers that woke in time too, but never more than one run per thread per job.
    let r = ran.load(Ordering::Relaxed);
    assert!((200..=200 * 8).contains(&r), "{r}");
}

#[test]
fn a_panic_in_a_claimed_job_is_reported() {
    let pool = Pool::new(6);
    let err = pool.broadcast_claimed(&|id| {
        if id == 0 {
            panic!("boom");
        }
    });
    assert!(err.is_err_and(|e| e.contains("boom")));
    let sum = AtomicUsize::new(0);
    pool.run(&|id| {
        sum.fetch_add(id + 1, Ordering::Relaxed);
    });
    assert_eq!(sum.load(Ordering::Relaxed), 21);
}

#[test]
fn for_each_claimed_runs_every_index_once() {
    for threads in [1, 4] {
        let pool = Pool::new(threads);
        for (n, par_min) in [(0, 0), (1, 2), (5, 2), (1000, 64), (1000, 2000)] {
            let done: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.for_each_claimed(n, par_min, |i| {
                done[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(done.iter().all(|d| d.load(Ordering::Relaxed) == 1), "threads={threads} n={n}");
        }
    }
}
