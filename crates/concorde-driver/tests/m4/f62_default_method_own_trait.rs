// A default method's `self.parse_ref(..)` is the method of the trait's own `Self: TypedValueParser`, not the
// same-named method of another trait in scope that a blanket impl gives every implementor (clap's `AnyValueParser`).
use std::any::Any;

pub trait TypedValueParser: Clone + 'static {
    type Value: Clone + std::fmt::Debug + 'static;
    fn parse_ref(&self, value: &str) -> Result<Self::Value, String>;
    fn parse_ref_(&self, value: &str, _source: u8) -> Result<Self::Value, String> {
        self.parse_ref(value)
    }
}
trait AnyValueParser {
    fn parse_ref(&self, value: &str) -> Result<Box<dyn Any>, String>;
    fn parse_ref_(&self, value: &str, source: u8) -> Result<Box<dyn Any>, String>;
}
impl<T: Clone + std::fmt::Debug + 'static, P: TypedValueParser<Value = T>> AnyValueParser for P {
    fn parse_ref(&self, value: &str) -> Result<Box<dyn Any>, String> {
        let v = TypedValueParser::parse_ref(self, value)?;
        Ok(Box::new(v))
    }
    fn parse_ref_(&self, value: &str, source: u8) -> Result<Box<dyn Any>, String> {
        let v = TypedValueParser::parse_ref_(self, value, source)?;
        println!("typed {v:?}");
        Ok(Box::new(v))
    }
}
#[derive(Clone)]
struct U8P;
impl TypedValueParser for U8P {
    type Value = u8;
    fn parse_ref(&self, value: &str) -> Result<u8, String> { value.parse().map_err(|e| format!("{e}")) }
}
fn generic<P: TypedValueParser>(p: &P, v: &str) -> Result<P::Value, String> {
    p.parse_ref(v)
}
fn main() {
    let p: Box<dyn AnyValueParser> = Box::new(U8P);
    let r = p.parse_ref_("7", 1).unwrap();
    println!("{:?}", r.downcast_ref::<u8>());
    println!("{:?} {:?}", generic(&U8P, "9"), generic(&U8P, "x").is_err());
}
