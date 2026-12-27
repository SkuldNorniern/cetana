use std::fs;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use super::dataset::Dataset;
use super::error::{DataError, DataResult};
use super::sample::{Field, Sample};

/// Bytes per token in a token file; values are little-endian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TokenWidth {
    U8,
    U16,
    U32,
}

impl TokenWidth {
    pub fn bytes(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }
}

/// A shared run of token ids; splits and datasets built from it reuse the same memory.
#[derive(Clone)]
pub struct TokenBuffer {
    tokens: Arc<[i32]>,
    range: Range<usize>,
}

impl TokenBuffer {
    pub fn from_tokens(tokens: Vec<i32>) -> DataResult<TokenBuffer> {
        if let Some((index, &value)) = tokens.iter().enumerate().find(|(_, t)| **t < 0) {
            return Err(DataError::TokenOutOfRange {
                index,
                value: value as u64,
                limit: i32::MAX as u64 + 1,
            });
        }
        let range = 0..tokens.len();
        Ok(TokenBuffer {
            tokens: tokens.into(),
            range,
        })
    }

    pub fn from_bytes(bytes: &[u8], width: TokenWidth) -> DataResult<TokenBuffer> {
        let step = width.bytes();
        let mut tokens = Vec::with_capacity(bytes.len() / step);
        for (index, chunk) in bytes.chunks_exact(step).enumerate() {
            let value = chunk
                .iter()
                .rev()
                .fold(0u64, |acc, &byte| (acc << 8) | u64::from(byte));
            let token = i32::try_from(value).map_err(|_| DataError::TokenOutOfRange {
                index,
                value,
                limit: i32::MAX as u64 + 1,
            })?;
            tokens.push(token);
        }
        TokenBuffer::from_tokens(tokens)
    }

    pub fn from_file(path: impl AsRef<Path>, width: TokenWidth) -> DataResult<TokenBuffer> {
        let path = path.as_ref();
        let bytes = fs::read(path).map_err(|source| DataError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if bytes.len() % width.bytes() != 0 {
            return Err(DataError::FileSize {
                path: path.to_path_buf(),
                len: bytes.len(),
                width: width.bytes(),
            });
        }
        TokenBuffer::from_bytes(&bytes, width)
    }

    pub fn len(&self) -> usize {
        self.range.len()
    }

    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }

    fn tokens(&self) -> &[i32] {
        &self.tokens[self.range.clone()]
    }

    /// Fail on any token id at or above `vocab`.
    pub fn check_vocab(&self, vocab: usize) -> DataResult<()> {
        match self
            .tokens()
            .iter()
            .enumerate()
            .find(|&(_, &t)| t as usize >= vocab)
        {
            Some((index, &value)) => Err(DataError::TokenOutOfRange {
                index,
                value: value as u64,
                limit: vocab as u64,
            }),
            None => Ok(()),
        }
    }

    /// Split into `[0, at)` and `[at, len)`.
    pub fn split(&self, at: usize) -> DataResult<(TokenBuffer, TokenBuffer)> {
        if at > self.len() {
            return Err(DataError::SplitOutOfRange {
                at,
                len: self.len(),
            });
        }
        let mid = self.range.start + at;
        Ok((
            TokenBuffer {
                tokens: Arc::clone(&self.tokens),
                range: self.range.start..mid,
            },
            TokenBuffer {
                tokens: Arc::clone(&self.tokens),
                range: mid..self.range.end,
            },
        ))
    }
}

enum Windows {
    Sequential {
        count: usize,
    },
    Random {
        starts: usize,
        count: usize,
        seed: u64,
    },
}

/// Language-modelling windows of `block + 1` tokens, returned as inputs `[block]` and next-token
/// targets `[block]`, both `I32`.
pub struct TokenDataset {
    buffer: TokenBuffer,
    block: usize,
    windows: Windows,
}

fn mix(seed: u64, index: u64) -> u64 {
    let mut z = seed.wrapping_add(index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl TokenDataset {
    fn check(buffer: &TokenBuffer, block: usize) -> DataResult<usize> {
        if block == 0 {
            return Err(DataError::ZeroBlock);
        }
        let needed = block.checked_add(1).ok_or(DataError::ZeroBlock)?;
        if buffer.len() < needed {
            return Err(DataError::TooFewTokens {
                tokens: buffer.len(),
                needed,
            });
        }
        Ok(buffer.len() - block)
    }

    /// Back-to-back windows starting at multiples of `block`.
    pub fn sequential(buffer: TokenBuffer, block: usize) -> DataResult<TokenDataset> {
        Self::check(&buffer, block)?;
        let count = (buffer.len() - 1) / block;
        Ok(TokenDataset {
            buffer,
            block,
            windows: Windows::Sequential { count },
        })
    }

    /// `count` windows at start positions drawn from `seed`; the same index always gives the
    /// same window.
    pub fn random(
        buffer: TokenBuffer,
        block: usize,
        count: usize,
        seed: u64,
    ) -> DataResult<TokenDataset> {
        let starts = Self::check(&buffer, block)?;
        Ok(TokenDataset {
            buffer,
            block,
            windows: Windows::Random {
                starts,
                count,
                seed,
            },
        })
    }
}

impl Dataset for TokenDataset {
    fn len(&self) -> usize {
        match self.windows {
            Windows::Sequential { count } | Windows::Random { count, .. } => count,
        }
    }

    fn get(&self, index: usize) -> DataResult<Sample> {
        if index >= self.len() {
            return Err(DataError::IndexOutOfRange {
                index,
                len: self.len(),
            });
        }
        let start = match self.windows {
            Windows::Sequential { .. } => index * self.block,
            Windows::Random { starts, seed, .. } => {
                (mix(seed, index as u64) % starts as u64) as usize
            }
        };
        let tokens = self.buffer.tokens();
        let window =
            tokens
                .get(start..start + self.block + 1)
                .ok_or(DataError::IndexOutOfRange {
                    index: start,
                    len: tokens.len(),
                })?;
        Ok(Sample(vec![
            Field::new(&window[..self.block], &[self.block])?,
            Field::new(&window[1..], &[self.block])?,
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_files_are_bounds_checked() {
        assert!(TokenBuffer::from_bytes(&[1, 0, 0, 0xff], TokenWidth::U32).is_err());
        assert!(
            TokenBuffer::from_bytes(&[1, 0, 0], TokenWidth::U16)
                .unwrap()
                .len()
                == 1
        );
        let buffer = TokenBuffer::from_bytes(&[1, 2, 3, 250], TokenWidth::U8).unwrap();
        assert!(buffer.check_vocab(250).is_err());
        assert!(buffer.check_vocab(251).is_ok());
        assert!(TokenDataset::sequential(buffer.clone(), 4).is_err());
        assert!(TokenDataset::sequential(buffer.clone(), 0).is_err());
        assert!(TokenDataset::random(buffer.clone(), usize::MAX, 1, 0).is_err());
        assert!(buffer.split(5).is_err());
        let windows = TokenDataset::sequential(buffer, 3).unwrap();
        assert_eq!(windows.len(), 1);
        assert!(windows.get(1).is_err());
        let sample = windows.get(0).unwrap();
        assert_eq!(sample.0[0].bytes(), [1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]);
        assert_eq!(sample.0[1].bytes(), [2, 0, 0, 0, 3, 0, 0, 0, 250, 0, 0, 0]);
    }
}
