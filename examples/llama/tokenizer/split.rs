//! The GPT-4 style split pattern shared by Llama 3 and Qwen, hand-matched:
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//! ```
//!
//! Letters are `char::is_alphabetic` and digits `char::is_numeric`, which agree with
//! `\p{L}` and `\p{N}` outside a few combining marks.

/// How many digits one piece may hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Digits {
    One,
    UpToThree,
}

fn letter(c: char) -> bool {
    c.is_alphabetic()
}

fn digit(c: char) -> bool {
    c.is_numeric()
}

fn newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

fn contraction(rest: &[char]) -> usize {
    if rest.first() != Some(&'\'') {
        return 0;
    }
    let lower: Vec<char> = rest[1..]
        .iter()
        .take(2)
        .flat_map(|c| c.to_lowercase())
        .collect();
    match lower.as_slice() {
        ['r', 'e', ..] | ['v', 'e', ..] | ['l', 'l', ..] => 3,
        ['s' | 't' | 'm' | 'd', ..] => 2,
        _ => 0,
    }
}

fn run(rest: &[char], from: usize, test: impl Fn(char) -> bool) -> usize {
    rest[from..].iter().take_while(|&&c| test(c)).count()
}

fn match_at(rest: &[char], digits: Digits) -> usize {
    let n = contraction(rest);
    if n > 0 {
        return n;
    }
    let c = rest[0];
    if letter(c) {
        return run(rest, 0, letter);
    }
    if !newline(c) && !digit(c) && rest.get(1).is_some_and(|&n| letter(n)) {
        return 1 + run(rest, 1, letter);
    }
    if digit(c) {
        let max = match digits {
            Digits::One => 1,
            Digits::UpToThree => 3,
        };
        return run(rest, 0, digit).min(max);
    }
    let symbol = |c: char| !c.is_whitespace() && !letter(c) && !digit(c);
    let start = usize::from(c == ' ' && rest.get(1).is_some_and(|&n| symbol(n)));
    let symbols = run(rest, start, symbol);
    if symbols > 0 {
        let end = start + symbols;
        return end + run(rest, end, newline);
    }
    let spaces = run(rest, 0, char::is_whitespace);
    if let Some(last) = rest[..spaces].iter().rposition(|&c| newline(c)) {
        return last + 1;
    }
    if spaces == rest.len() || spaces == 1 {
        return spaces;
    }
    spaces - 1
}

/// Pieces of `text` in order; together they are all of it.
pub(super) fn pieces(text: &str, digits: Digits) -> Vec<&str> {
    let chars: Vec<char> = text.chars().collect();
    let mut offsets: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    offsets.push(text.len());
    let mut out = Vec::new();
    let mut at = 0;
    while at < chars.len() {
        let len = match_at(&chars[at..], digits).max(1);
        out.push(&text[offsets[at]..offsets[at + len]]);
        at += len;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_like_the_reference_pattern() {
        let got = pieces(
            "Hello world's  end!!\n\n  x 12345 (ok)   ",
            Digits::UpToThree,
        );
        let want = [
            "Hello", " world", "'s", " ", " end", "!!\n\n", " ", " x", " ", "123", "45", " (",
            "ok", ")", "   ",
        ];
        assert_eq!(got, want);
        assert_eq!(pieces("a12", Digits::One), ["a", "1", "2"]);
    }
}
