//@ edition: 2024
// `async fn` in traits (default bodies calling overridden methods, generic impls, `Self` futures) and `impl Trait`
// in trait methods' and `async fn`s' return types.
use std::fmt::Display;
use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

trait Service {
    fn name(&self) -> String;
    async fn handle(&self, x: u32) -> u32 {
        println!("default handle in {}", self.name());
        x + 1
    }
    async fn twice(&self, x: u32) -> u32 {
        let a = self.handle(x).await;
        self.handle(a).await
    }
    fn label(&self) -> impl Display {
        format!("<{}>", self.name())
    }
    fn evens(&self, n: u32) -> impl Iterator<Item = u32> {
        (0..n).filter(|x| x % 2 == 0)
    }
}

struct Plain;
impl Service for Plain {
    fn name(&self) -> String {
        "plain".into()
    }
}

struct Doubler(u32);
impl Service for Doubler {
    fn name(&self) -> String {
        format!("doubler{}", self.0)
    }
    async fn handle(&self, x: u32) -> u32 {
        x * self.0
    }
    fn label(&self) -> impl Display {
        self.0 * 100
    }
    fn evens(&self, n: u32) -> impl Iterator<Item = u32> {
        (0..n).map(|x| x * 2)
    }
}

struct Wrap<T>(T);
impl<T: Display> Service for Wrap<T> {
    fn name(&self) -> String {
        format!("wrap {}", self.0)
    }
    async fn twice(&self, x: u32) -> u32 {
        println!("wrap twice");
        self.handle(x).await * 10
    }
}

async fn run<S: Service>(s: &S) {
    println!("{} {} {:?}", s.label(), s.twice(3).await, s.evens(5).collect::<Vec<_>>());
}

async fn shown(a: u32, b: &str) -> impl Display {
    format!("{b}={a}")
}

async fn pair<'a>(a: &'a str, b: &'a str) -> impl Iterator<Item = &'a str> {
    [a, b].into_iter()
}

fn main() {
    block_on(async {
        run(&Plain).await;
        run(&Doubler(3)).await;
        run(&Wrap("w")).await;
        println!("{}", shown(4, "four").await);
        println!("{:?}", pair("x", "y").await.collect::<Vec<_>>());
    });
}
