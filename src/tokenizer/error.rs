use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::io;
use std::path::PathBuf;

use crate::json::JsonParseError;

/// Errors from reading a tokenizer or encoding text.
#[derive(Debug)]
pub enum TokenizerError {
    Io { path: PathBuf, source: io::Error },
    Json(JsonParseError),
    MissingField { field: &'static str },
    BadField { field: &'static str },
    UnsupportedModel { kind: String },
    MergeOutsideVocab { rank: usize },
    UnknownSymbol { symbol: char },
}

impl Display for TokenizerError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            TokenizerError::Io { path, source } => write!(f, "{}: {source}", path.display()),
            TokenizerError::Json(error) => write!(f, "tokenizer file: {error}"),
            TokenizerError::MissingField { field } => write!(f, "tokenizer has no {field}"),
            TokenizerError::BadField { field } => write!(f, "tokenizer field {field} is malformed"),
            TokenizerError::UnsupportedModel { kind } => {
                write!(f, "tokenizer model {kind} is not byte-level BPE")
            }
            TokenizerError::MergeOutsideVocab { rank } => {
                write!(f, "merge {rank} joins tokens missing from the vocabulary")
            }
            TokenizerError::UnknownSymbol { symbol } => {
                write!(f, "symbol {symbol:?} is not in the vocabulary")
            }
        }
    }
}

impl Error for TokenizerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            TokenizerError::Io { source, .. } => Some(source),
            TokenizerError::Json(error) => Some(error),
            _ => None,
        }
    }
}

/// Result alias for [`TokenizerError`].
pub type TokenizerResult<T> = Result<T, TokenizerError>;
