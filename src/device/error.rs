#[derive(Debug)]
pub enum ZenError {
    Execution(String),
}

impl std::fmt::Display for ZenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ZenError::Execution(msg) => write!(f, "zengpu execution error: {msg}"),
        }
    }
}

impl std::error::Error for ZenError {}

pub type Result<T> = std::result::Result<T, ZenError>;

pub(crate) fn err(s: impl Into<String>) -> ZenError {
    ZenError::Execution(s.into())
}
