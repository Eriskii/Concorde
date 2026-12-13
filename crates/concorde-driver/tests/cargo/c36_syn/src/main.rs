use quote::ToTokens;

fn main() {
    let srcs = [
        "struct Unit;",
        "struct P { x: i32, y: i32 }",
        "#[derive(Error, Debug)] pub enum DataError { #[error(\"data store disconnected: {0}\")] Disconnect(String), Unknown }",
        "#[error(\"wrapped: {source}\")] pub struct Wrapped { #[from] source: std::fmt::Error }",
        "enum E<'a, T: Clone> where T: Copy { A(&'a T), B { x: Vec<T> } }",
    ];
    for s in srcs {
        let ts: proc_macro2::TokenStream = s.parse().unwrap();
        println!("tokens: {}", ts);
        match syn::parse2::<syn::DeriveInput>(ts) {
            Ok(d) => {
                println!("ok {} attrs={} generics={}", d.ident, d.attrs.len(), d.generics.params.len());
                match &d.data {
                    syn::Data::Struct(st) => println!("  struct fields {}", st.fields.len()),
                    syn::Data::Enum(en) => {
                        for v in &en.variants {
                            println!("  variant {} fields {} attrs {}", v.ident, v.fields.len(), v.attrs.len());
                        }
                    }
                    syn::Data::Union(_) => println!("  union"),
                }
                println!("  back: {}", d.to_token_stream());
            }
            Err(e) => println!("err {}", e),
        }
    }
    let e: syn::Expr = syn::parse_str("a + b * (c - 1)").unwrap();
    println!("{}", e.to_token_stream());
    let ty: syn::Type = syn::parse_str("Option<&'static [u8]>").unwrap();
    println!("{}", ty.to_token_stream());
}
