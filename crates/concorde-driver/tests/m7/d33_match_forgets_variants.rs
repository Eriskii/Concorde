//@ editions: 2021 2024
// rustc's drop elaboration forgets an enum's other variants along a `match`'s edge to one (`MaybeInitializedPlaces`),
// and takes a mutable borrow or raw address of a place as initializing everything under it again: a variant written
// behind a local's back after such a `match` is not dropped where a part of it was moved out (tests/ui
// `drop/issue-90752-raw-ptr-shenanigans`). An `if let` guard's let chain drops its bindings and scrutinee temporaries
// in creation order, as an `if let` chain does.
#![allow(unused)]
use std::cell::RefCell;

struct S<'a>(i32, &'a RefCell<Vec<i32>>);
impl Drop for S<'_> {
    fn drop(&mut self) {
        self.1.borrow_mut().push(self.0);
    }
}
fn run(name: &str, f: impl Fn(&RefCell<Vec<i32>>)) {
    let d = RefCell::new(vec![]);
    f(&d);
    println!("{name}: {:?}", d.into_inner());
}

fn main() {
    run("raw pointer", |d| {
        let mut foo = None;
        let pfoo: *mut _ = &mut foo;
        match foo {
            None => (),
            _ => return,
        }
        unsafe { *pfoo = Some((S(0, d), S(1, d))) }
        match foo {
            Some((_x, _)) => {}
            _ => {}
        }
    });
    run("borrowed again", |d| {
        let mut foo = None;
        match foo {
            None => (),
            _ => return,
        }
        foo.insert((S(0, d), S(1, d)));
        match foo {
            Some((_x, _)) => {}
            _ => {}
        }
    });
    run("assigned", |d| {
        let mut foo = None;
        match foo {
            None => (),
            _ => return,
        }
        foo = Some((S(0, d), S(1, d)));
        match foo {
            Some((_x, _)) => {}
            _ => {}
        }
    });
    run("if let", |d| {
        let mut foo = None;
        let pfoo: *mut _ = &mut foo;
        if let None = foo {
        } else {
            return;
        }
        unsafe { *pfoo = Some((S(0, d), S(1, d))) }
        match foo {
            Some((_x, _)) => {}
            _ => {}
        }
    });
    run("a field", |d| {
        let mut foo: (u8, Option<(S, S)>) = (1, None);
        let pfoo: *mut _ = &mut foo.1;
        match foo.1 {
            None => (),
            _ => return,
        }
        unsafe { *pfoo = Some((S(0, d), S(1, d))) }
        match foo.1 {
            Some((_x, _)) => {}
            _ => {}
        }
    });
    run("result", |d| {
        let mut r: Result<(S, S), S> = Err(S(9, d));
        let pr: *mut _ = &mut r;
        match r {
            Err(_) => (),
            _ => return,
        }
        unsafe { std::ptr::write(pr, Ok((S(0, d), S(1, d)))) }
        match r {
            Ok((_x, _)) => {}
            _ => {}
        }
    });
    run("still there", |d| {
        let foo = Some((S(5, d), S(6, d)));
        match foo {
            Some(_) => (),
            None => return,
        }
        match foo {
            Some((_x, _)) => {}
            _ => {}
        }
    });
    run("guard let chain", |d| {
        let ok = |n| Ok::<S, S>(S(n, d));
        match () {
            () if ok(1).is_ok()
                && let Ok(_v) = ok(8)
                && let Ok(_) = ok(7)
                && let Ok(_) = ok(6).as_ref()
                && ok(2).is_ok()
                && let Ok(_v) = ok(5)
                && let Ok(_) = ok(4).as_ref() =>
            {
                d.borrow_mut().push(3);
            }
            _ => {}
        }
    });
}
