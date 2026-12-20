//! Generated sentences used when no `--data` file is given.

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

pub fn generated(len: usize, seed: u64) -> String {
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
