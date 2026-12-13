// An opaque `impl FnMut(&str) -> Option<O>` unsized to `&mut dyn FnMut(&str) -> Option<T>` decides `O` through the
// object's `Output` binding, which belongs to the supertrait `FnOnce<(&str,)>` (derive_more's format parser:
// `alt(&mut [&mut map(str("{{"), |i| (i, None)), ..])`): bindings of a supertrait with parameters of its own were
// skipped, and the closures' `None` stayed `Option<_>`.
type LeftToParse<'a> = &'a str;
#[derive(Debug)]
struct Format<'a> {
    arg: Option<&'a str>,
}
fn alt<'p, 'i, T: 'i>(
    parsers: &'p mut [&'p mut dyn FnMut(&'i str) -> Option<T>],
) -> impl FnMut(&'i str) -> Option<T> + 'p {
    move |input| parsers.iter_mut().find_map(|p| (**p)(input))
}
fn map<'i, I: 'i, O: 'i>(
    mut parser: impl FnMut(&'i str) -> Option<I>,
    mut f: impl FnMut(I) -> O,
) -> impl FnMut(&'i str) -> Option<O> {
    move |input| parser(input).map(&mut f)
}
fn str(s: &str) -> impl FnMut(&str) -> Option<LeftToParse<'_>> + '_ {
    move |input| input.starts_with(s).then(|| &input[s.len()..])
}
fn format(input: &str) -> Option<(LeftToParse<'_>, Format<'_>)> {
    let rest = input.strip_prefix("{}")?;
    Some((rest, Format { arg: None }))
}
fn maybe_format(input: &str) -> Option<(LeftToParse<'_>, Option<Format<'_>>)> {
    alt(&mut [
        &mut map(str("{{"), |i| (i, None)),
        &mut map(str("}}"), |i| (i, None)),
        &mut map(format, |(i, format)| (i, Some(format))),
    ])(input)
}
fn main() {
    for s in ["{{x", "}}y", "{}z", "w"] {
        println!("{:?}", maybe_format(s));
    }
}
