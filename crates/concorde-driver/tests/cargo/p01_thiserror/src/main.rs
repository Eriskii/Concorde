use thiserror::Error;

#[derive(Error, Debug)]
pub enum DataError {
    #[error("data store disconnected: {0}")]
    Disconnect(String),
    #[error("the data for key `{0}` is not available")]
    Redaction(String),
    #[error("invalid header (expected {expected:?}, found {found:?})")]
    InvalidHeader { expected: String, found: String },
    #[error("unknown data store error")]
    Unknown,
}

#[derive(Error, Debug)]
#[error("wrapped: {source}")]
pub struct Wrapped {
    #[from]
    source: std::fmt::Error,
}

fn main() {
    let errs = vec![
        DataError::Disconnect("db1".into()),
        DataError::Redaction("k".into()),
        DataError::InvalidHeader { expected: "a".into(), found: "b".into() },
        DataError::Unknown,
    ];
    for e in &errs {
        println!("{e} / {e:?}");
    }
    let w: Wrapped = std::fmt::Error.into();
    println!("{w}");
    let src = std::error::Error::source(&w).map(|s| s.to_string());
    println!("{:?}", src);
}
