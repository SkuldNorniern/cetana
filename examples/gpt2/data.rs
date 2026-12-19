use std::fs;

use cetana::device::Device;
use cetana::tensor::Tensor;

use crate::Failure;

pub struct Corpus {
    tokens: Vec<i32>,
    split: usize,
    state: u64,
}

impl Corpus {
    /// Byte-level tokens from `path`, or from generated sentences when there is no file.
    pub fn load(path: Option<&str>, seed: u64) -> Result<Corpus, Failure> {
        let bytes = match path {
            Some(path) => fs::read(path).map_err(|e| Failure(format!("{path}: {e}")))?,
            None => generated(200_000, seed).into_bytes(),
        };
        let tokens: Vec<i32> = bytes.iter().map(|&b| i32::from(b)).collect();
        let split = tokens.len() / 10 * 9;
        Ok(Corpus {
            tokens,
            split,
            state: seed | 1,
        })
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    /// Random windows of `block + 1` tokens from the train or validation part, split into
    /// inputs and next-token targets.
    ///
    /// Every rank draws the windows of the whole global batch (`batch * world` of them) from
    /// the same generator and keeps its own `batch`, so `world` ranks see exactly the rows
    /// one rank sees with a batch of `batch * world`.
    pub fn batch(
        &mut self,
        batch: usize,
        block: usize,
        validation: bool,
        shard: (usize, usize),
        device: &Device,
    ) -> Result<(Tensor, Tensor), Failure> {
        let (rank, world) = shard;
        let (lo, hi) = if validation {
            (self.split, self.tokens.len())
        } else {
            (0, self.split)
        };
        if hi - lo <= block + 1 {
            return Err(Failure("corpus too small for this block size".into()));
        }
        let mut ids = Vec::with_capacity(batch * block);
        let mut targets = Vec::with_capacity(batch * block);
        for row in 0..batch * world {
            let start = lo + (self.next_u64() as usize) % (hi - lo - block - 1);
            if row / batch != rank {
                continue;
            }
            ids.extend_from_slice(&self.tokens[start..start + block]);
            targets.extend_from_slice(&self.tokens[start + 1..start + block + 1]);
        }
        Ok((
            Tensor::from_vec(ids, &[batch, block], device)?,
            Tensor::from_vec(targets, &[batch, block], device)?,
        ))
    }
}

const SUBJECTS: [&str; 6] = [
    "the cat",
    "a small dog",
    "the old robot",
    "my sister",
    "the farmer",
    "a tired bird",
];
const VERBS: [&str; 6] = [
    "watches",
    "follows",
    "finds",
    "carries",
    "remembers",
    "paints",
];
const OBJECTS: [&str; 6] = [
    "the red ball",
    "a quiet river",
    "the broken lamp",
    "some warm bread",
    "the long road",
    "a silver key",
];
const ENDINGS: [&str; 4] = [" today", " at night", " near the house", " without a sound"];

fn generated(len: usize, seed: u64) -> String {
    let mut state = seed
        .wrapping_mul(2862933555777941757)
        .wrapping_add(3037000493)
        | 1;
    let mut pick = |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as usize % n
    };
    let mut text = String::with_capacity(len + 80);
    while text.len() < len {
        text.push_str(SUBJECTS[pick(SUBJECTS.len())]);
        text.push(' ');
        text.push_str(VERBS[pick(VERBS.len())]);
        text.push(' ');
        text.push_str(OBJECTS[pick(OBJECTS.len())]);
        text.push_str(ENDINGS[pick(ENDINGS.len())]);
        text.push_str(".\n");
    }
    text
}
