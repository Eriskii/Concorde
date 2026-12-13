use heck::{ToKebabCase, ToLowerCamelCase, ToShoutySnakeCase, ToSnakeCase, ToTitleCase, ToUpperCamelCase};

fn main() {
    let pairs = [("kitten", "sitting"), ("flaw", "lawn"), ("", "abc"), ("rust", "rust"), ("concorde", "condor")];
    for (a, b) in pairs {
        println!(
            "{a}/{b}: lev={} dlev={} ham={:?} jaro={:.4} jw={:.4} sd={:.4}",
            strsim::levenshtein(a, b),
            strsim::damerau_levenshtein(a, b),
            strsim::hamming(a, b).ok(),
            strsim::jaro(a, b),
            strsim::jaro_winkler(a, b),
            strsim::sorensen_dice(a, b)
        );
    }
    for s in ["HelloWorld", "hello_world", "XMLHttpRequest", "some-kebab case", "ABC123def"] {
        println!(
            "{s}: {} {} {} {} {} {}",
            s.to_snake_case(),
            s.to_kebab_case(),
            s.to_upper_camel_case(),
            s.to_lower_camel_case(),
            s.to_shouty_snake_case(),
            s.to_title_case()
        );
    }
}
