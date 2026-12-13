// Doc comments in the input of a `macro_rules!` macro are `#[doc = r".."]` attributes to its matcher and transcriber,
// as in rustc (`desugar_doc_comments`): syn's `define_delimiters! { Brace pub struct Brace /// `{`...`}` .. }` against
// `$($delim:ident pub struct $name:ident #[$doc:meta])*` defined nothing before (the matcher skipped the comment, no
// arm matched, and nothing was reported), so `token::Paren` was unresolved all over syn.
pub mod token {
    macro_rules! define_delimiters {
        ($($delim:ident pub struct $name:ident #[$doc:meta])*) => {
            $(
                #[$doc]
                pub struct $name {
                    pub span: u32,
                }
                #[allow(non_snake_case)]
                pub fn $name(span: u32) -> $name {
                    $name { span }
                }
            )*
        };
    }
    define_delimiters! {
        Brace pub struct Brace /// `{`...`}`
        Parenthesis pub struct Paren #[doc = "parens"]
        Bracket pub struct Bracket /** `[`...`]` */
    }
}

macro_rules! count_tts {
    () => { 0usize };
    ($head:tt $($tail:tt)*) => { 1usize + count_tts!($($tail)*) };
}

macro_rules! docs_of {
    ($(#[doc = $d:literal])* fn $name:ident() {}) => {
        fn $name() -> Vec<&'static str> {
            vec![$($d),*]
        }
    };
}

docs_of! {
    /// first line
    /// second "quoted" line
    #[doc = "third"]
    fn documented() {}
}

macro_rules! items {
    ($($i:item)*) => { $($i)* };
}

items! {
    /// A documented const.
    const SEVEN: u32 = 7;
    /// A documented fn.
    fn eight() -> u32 { 8 }
}

fn main() {
    println!("{} {} {}", token::Paren(1).span, token::Brace(2).span, token::Bracket(3).span);
    println!("{}", count_tts!(/// doc
        a b));
    println!("{:?}", documented());
    println!("{}", SEVEN + eight());
    // In a body too.
    macro_rules! local {
        (#[$m:meta] $e:expr) => { stringify!($m).len() + $e };
    }
    println!("{}", local!(/// x
        5));
}
