struct Frame(Vec<i32>);
impl Frame {
    fn visible<'s, 'f>(&'f self, scratch: &'s mut Vec<i32>) -> impl DoubleEndedIterator<Item = &'f i32> + 's
    where 'f: 's {
        scratch.push(0);
        self.0.iter().filter(move |x| !scratch.contains(x))
    }
    fn base<'s, 'f>(&'f self, scratch: &'s [i32]) -> impl DoubleEndedIterator<Item = &'f i32> + 's
    where 'f: 's {
        self.0.iter().filter(move |x| !scratch.contains(x))
    }
}
fn last(f: &Frame) -> Option<&i32> {
    let mut scratch = vec![];
    f.visible(&mut scratch).next_back()
}
fn find(fs: &[Frame]) -> Option<&i32> {
    let mut scratch = vec![];
    for f in fs {
        let found = f.visible(&mut scratch).rev().find_map(|x| Some(x));
        if found.is_some() { return found; }
    }
    fs[0].base(&scratch).rev().find_map(|x| Some(x))
}
fn gather(fs: &[Frame]) -> Vec<&i32> {
    let mut scratch = vec![];
    let mut out = vec![];
    for f in fs {
        for item in f.visible(&mut scratch).rev() { out.push(item); }
    }
    for item in fs[0].base(&scratch).rev() { out.push(item); }
    out
}
fn main() {
    let fs = [Frame(vec![1, 0, 2]), Frame(vec![3])];
    println!("{:?} {:?} {:?}", last(&fs[0]), find(&fs), gather(&fs));
}
