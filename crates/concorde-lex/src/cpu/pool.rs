//! The lexer runs on the shared pool of `concorde_cpu`: `run` calls one closure on every thread (the caller is thread 0)
//! and returns when all are done, threads start in a tree, run at utility priority (the device's own threads then
//! lose ~0.6 ms instead of ~8 ms), spin briefly for the next job and then park. Closures synchronize through
//! `Pool::barrier`. `lower_current_thread_priority` puts the calling thread in the same class, which callers should
//! do for the thread that calls into the lexer.

pub use concorde_cpu::{Pool, lower_current_thread_priority};
