// Tests in nested modules, a module file-less tree and tests a macro writes: names are module paths, the run order
// is by name (not by declaration), and the program's own `main` is not the entry point under `--test`.

fn main() {
    panic!("the harness's main runs, not this one");
}

fn helper(x: u32) -> u32 {
    x * 2
}

#[test]
fn zeta() {
    assert_eq!(helper(2), 4);
}

#[test]
fn alpha() {}

mod outer {
    #[test]
    fn beta() {
        assert!(super::helper(3) == 6);
    }

    pub mod inner {
        #[test]
        fn gamma() {
            println!("inner output");
            assert!(false, "inner fails");
        }

        #[test]
        fn delta() {}
    }

    mod private {
        #[test]
        fn hidden() {}
    }
}

macro_rules! make_tests {
    ($($name:ident: $val:expr,)*) => {
        $(
            #[test]
            fn $name() {
                assert!($val > 0, "{} is not positive", stringify!($name));
            }
        )*
    };
}

make_tests! {
    made_one: 1,
    made_two: 2,
    made_zero: 0,
}

macro_rules! test_mod {
    ($m:ident) => {
        mod $m {
            #[test]
            fn in_macro_module() {}
        }
    };
}

test_mod!(generated);

// A test called `main` is an ordinary test.
mod named {
    #[test]
    fn main() {}
}
