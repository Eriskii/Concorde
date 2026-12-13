// `mem::replace(&mut x.ast, e)` with `x.ast: Box<Ast>` and `e: Ast` (regex-syntax's `Ast` drop, which empties a tree
// through a heap stack): rustc's expected output makes `T` the `Ast` and the first argument deref-coerces through the
// box. The checker decided `T` from the field's type when the field was typed after the call (`Box<Ast>`), so `replace`
// wrote a 16-byte `Ast` over the 8-byte box: a crash in safe code.
use std::mem;

#[derive(Debug)]
enum Ast {
    Empty(Box<u32>),
    Lit(Box<char>),
    Rep(Box<Rep>),
    Concat(Box<Concat>),
}

#[derive(Debug)]
struct Rep {
    greedy: bool,
    ast: Box<Ast>,
}

#[derive(Debug)]
struct Concat {
    asts: Vec<Ast>,
}

impl Ast {
    fn has_subexprs(&self) -> bool {
        matches!(self, Ast::Rep(_) | Ast::Concat(_))
    }
}

impl Drop for Ast {
    fn drop(&mut self) {
        match *self {
            Ast::Empty(_) | Ast::Lit(_) => return,
            Ast::Rep(ref x) if !x.ast.has_subexprs() => return,
            Ast::Concat(ref x) if x.asts.is_empty() => return,
            _ => {}
        }
        let empty = || Ast::Empty(Box::new(0));
        let mut stack = vec![mem::replace(self, empty())];
        let mut n = 0;
        while let Some(mut ast) = stack.pop() {
            n += 1;
            match ast {
                Ast::Empty(_) | Ast::Lit(_) => {}
                Ast::Rep(ref mut x) => stack.push(mem::replace(&mut x.ast, empty())),
                Ast::Concat(ref mut x) => stack.extend(x.asts.drain(..)),
            }
        }
        println!("dropped a tree of {n} nodes through the stack");
    }
}

fn lit(c: char) -> Ast {
    Ast::Lit(Box::new(c))
}

fn rep(a: Ast) -> Ast {
    Ast::Rep(Box::new(Rep { greedy: true, ast: Box::new(a) }))
}

struct Holder {
    inner: Box<Vec<u64>>,
    tag: u64,
}

fn main() {
    let a = Ast::Concat(Box::new(Concat { asts: vec![rep(lit('a')), rep(rep(lit('b')))] }));
    println!("{:?}", a);
    drop(a);
    drop(rep(rep(rep(lit('c')))));

    let mut r = Rep { greedy: false, ast: Box::new(lit('x')) };
    let x = &mut r;
    let old: Ast = mem::replace(&mut x.ast, lit('y'));
    println!("{:?} {:?} {}", old, r.ast, r.greedy);

    let mut h = Holder { inner: Box::new(vec![1, 2, 3]), tag: 7 };
    let hr = &mut h;
    let taken: Vec<u64> = mem::replace(&mut hr.inner, vec![4, 5]);
    println!("{:?} {:?} {}", taken, h.inner, h.tag);
}
