//! Byte-level BPE tokenizer read from a Hugging Face `tokenizer.json`, as used by GPT-2,
//! Llama 3 and Qwen.

mod error;
mod split;

use std::cmp::Reverse;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub use error::{TokenizerError, TokenizerResult};
use split::{Digits, pieces};

use crate::json::Json;

/// An added token such as `<|im_start|>`, matched in text before any other splitting.
#[derive(Debug, Clone, PartialEq)]
struct Added {
    content: String,
    id: u32,
    special: bool,
}

/// Byte-level BPE: text is split by the GPT-style pattern, each piece's bytes map to
/// printable characters, and merges join adjacent symbols lowest rank first.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    tokens: Vec<Option<String>>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    added: Vec<Added>,
    byte_chars: [char; 256],
    char_bytes: HashMap<char, u8>,
    digits: Digits,
    ignore_merges: bool,
    prefix: Vec<u32>,
}

fn byte_chars() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut extra = 0u32;
    for (b, slot) in table.iter_mut().enumerate() {
        let printable = matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
        let code = if printable {
            b as u32
        } else {
            extra += 1;
            255 + extra
        };
        *slot = char::from_u32(code).unwrap_or('\0');
    }
    table
}

fn field<'a>(doc: &'a Json, name: &'static str) -> TokenizerResult<&'a Json> {
    doc.get(name)
        .ok_or(TokenizerError::MissingField { field: name })
}

fn id_of(value: &Json, name: &'static str) -> TokenizerResult<u32> {
    value
        .as_usize()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or(TokenizerError::BadField { field: name })
}

/// Whether the pre-tokenizer splits digits one by one (Qwen) or in runs of up to three
/// (Llama 3, GPT-4).
fn digits_of(doc: &Json) -> Digits {
    let mut text = String::new();
    collect_patterns(doc, &mut text);
    if text.contains("\\p{N}{1,3}") {
        Digits::UpToThree
    } else {
        Digits::One
    }
}

fn collect_patterns(doc: &Json, out: &mut String) {
    match doc {
        Json::Object(members) => {
            for (key, value) in members {
                if key == "Regex" {
                    out.push_str(value.as_str().unwrap_or(""));
                } else {
                    collect_patterns(value, out);
                }
            }
        }
        Json::Array(items) => items.iter().for_each(|item| collect_patterns(item, out)),
        _ => {}
    }
}

fn prefix_of(doc: &Json, added: &[Added]) -> Vec<u32> {
    let Some(single) = doc
        .get("post_processor")
        .filter(|p| p.get("type").and_then(Json::as_str) == Some("TemplateProcessing"))
        .and_then(|p| p.get("single"))
        .and_then(Json::as_array)
    else {
        return Vec::new();
    };
    single
        .iter()
        .map_while(|part| part.get("SpecialToken")?.get("id")?.as_str())
        .filter_map(|name| added.iter().find(|a| a.content == name).map(|a| a.id))
        .collect()
}

impl Tokenizer {
    /// Read a `tokenizer.json`.
    pub fn load(path: impl AsRef<Path>) -> TokenizerResult<Tokenizer> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|source| TokenizerError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let doc = Json::parse(&text).map_err(TokenizerError::Json)?;
        Tokenizer::from_json(&doc)
    }

    /// Tokenizer from a parsed `tokenizer.json` with a byte-level BPE model.
    pub fn from_json(doc: &Json) -> TokenizerResult<Tokenizer> {
        let model = field(doc, "model")?;
        let kind = model.get("type").and_then(Json::as_str).unwrap_or("");
        if kind != "BPE" {
            return Err(TokenizerError::UnsupportedModel {
                kind: kind.to_string(),
            });
        }
        let entries = field(model, "vocab")?
            .as_object()
            .ok_or(TokenizerError::BadField { field: "vocab" })?;
        let mut vocab = HashMap::with_capacity(entries.len());
        let mut tokens: Vec<Option<String>> = Vec::new();
        let mut place = |text: &str, id: u32, vocab: &mut HashMap<String, u32>| {
            vocab.insert(text.to_string(), id);
            let at = id as usize;
            if tokens.len() <= at {
                tokens.resize(at + 1, None);
            }
            tokens[at] = Some(text.to_string());
        };
        for (text, id) in entries {
            place(text, id_of(id, "vocab")?, &mut vocab);
        }
        let mut added = Vec::new();
        if let Some(list) = doc.get("added_tokens").and_then(Json::as_array) {
            for token in list {
                let content = field(token, "content")?
                    .as_str()
                    .ok_or(TokenizerError::BadField { field: "content" })?;
                let id = id_of(field(token, "id")?, "id")?;
                place(content, id, &mut vocab);
                added.push(Added {
                    content: content.to_string(),
                    id,
                    special: token
                        .get("special")
                        .and_then(Json::as_bool)
                        .unwrap_or(false),
                });
            }
        }
        added.sort_by_key(|a| Reverse(a.content.len()));
        let list = field(model, "merges")?
            .as_array()
            .ok_or(TokenizerError::BadField { field: "merges" })?;
        let mut merges = HashMap::with_capacity(list.len());
        for (rank, merge) in list.iter().enumerate() {
            let (left, right) = match merge {
                Json::String(pair) => pair
                    .split_once(' ')
                    .ok_or(TokenizerError::BadField { field: "merges" })?,
                Json::Array(pair) => match pair.as_slice() {
                    [Json::String(a), Json::String(b)] => (a.as_str(), b.as_str()),
                    _ => return Err(TokenizerError::BadField { field: "merges" }),
                },
                _ => return Err(TokenizerError::BadField { field: "merges" }),
            };
            let look = |s: &str| vocab.get(s).copied();
            let joined = format!("{left}{right}");
            let (Some(a), Some(b), Some(c)) = (look(left), look(right), look(&joined)) else {
                return Err(TokenizerError::MergeOutsideVocab { rank });
            };
            merges.entry((a, b)).or_insert((rank as u32, c));
        }
        let byte_chars = byte_chars();
        let char_bytes = byte_chars
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        let prefix = prefix_of(doc, &added);
        Ok(Tokenizer {
            vocab,
            tokens,
            merges,
            added,
            byte_chars,
            char_bytes,
            digits: digits_of(field(doc, "pre_tokenizer")?),
            ignore_merges: model
                .get("ignore_merges")
                .and_then(Json::as_bool)
                .unwrap_or(false),
            prefix,
        })
    }

    /// Number of ids, counting gaps below the largest.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Id of an exact token string such as `<|im_end|>`.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// Ids of `text`, with the special tokens the tokenizer's template puts in front
    /// (such as Llama 3's `<|begin_of_text|>`) when `with_template`. Added tokens in the
    /// text are matched exactly. Text is not NFC-normalised.
    pub fn encode(&self, text: &str, with_template: bool) -> TokenizerResult<Vec<u32>> {
        let mut ids = if with_template {
            self.prefix.clone()
        } else {
            Vec::new()
        };
        let mut rest = text;
        while !rest.is_empty() {
            let found = rest.char_indices().find_map(|(at, _)| {
                self.added
                    .iter()
                    .find(|a| rest[at..].starts_with(&a.content))
                    .map(|a| (at, a))
            });
            let (plain, next) = match found {
                Some((at, added)) => (&rest[..at], Some(added)),
                None => (rest, None),
            };
            for piece in pieces(plain, self.digits) {
                self.encode_piece(piece, &mut ids)?;
            }
            match next {
                Some(added) => {
                    ids.push(added.id);
                    rest = &rest[plain.len() + added.content.len()..];
                }
                None => break,
            }
        }
        Ok(ids)
    }

    fn encode_piece(&self, piece: &str, ids: &mut Vec<u32>) -> TokenizerResult<()> {
        let mapped: String = piece.bytes().map(|b| self.byte_chars[b as usize]).collect();
        if self.ignore_merges {
            if let Some(&id) = self.vocab.get(&mapped) {
                ids.push(id);
                return Ok(());
            }
        }
        let mut symbols = Vec::with_capacity(mapped.len());
        let mut buf = [0u8; 4];
        for c in mapped.chars() {
            let id = self
                .vocab
                .get(c.encode_utf8(&mut buf) as &str)
                .copied()
                .ok_or(TokenizerError::UnknownSymbol { symbol: c })?;
            symbols.push(id);
        }
        loop {
            let best = symbols
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| self.merges.get(&(w[0], w[1])).map(|&(r, id)| (r, i, id)))
                .min();
            let Some((_, at, id)) = best else { break };
            symbols[at] = id;
            symbols.remove(at + 1);
        }
        ids.extend(symbols);
        Ok(())
    }

    /// Text of `ids`; bytes that are not valid UTF-8 become U+FFFD. Special added tokens
    /// are left out when `skip_special`; unknown ids are always left out.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(added) = self.added.iter().find(|a| a.id == id) {
                if !(skip_special && added.special) {
                    bytes.extend_from_slice(added.content.as_bytes());
                }
                continue;
            }
            let Some(Some(token)) = self.tokens.get(id as usize) else {
                continue;
            };
            for c in token.chars() {
                match self.char_bytes.get(&c) {
                    Some(&b) => bytes.push(b),
                    None => bytes.extend_from_slice(c.encode_utf8(&mut [0u8; 4]).as_bytes()),
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use std::env;

    use super::*;

    #[test]
    fn synthetic_merges_and_added_tokens() {
        let doc = r#"{"added_tokens":[{"id":9,"content":"<s>","special":true}],
            "pre_tokenizer":{"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"}},
            "model":{"type":"BPE","vocab":{"a":0,"b":1,"Ġ":2,"ab":3,"Ġab":4,"1":5,"2":6,"12":7},
            "merges":["a b",["Ġ","ab"],"1 2"]}}"#;
        let tok = Tokenizer::from_json(&Json::parse(doc).unwrap()).unwrap();
        let ids = tok.encode("ab ab<s>12b", false).unwrap();
        assert_eq!(ids, [3, 4, 9, 7, 1]);
        assert_eq!(tok.decode(&ids, false), "ab ab<s>12b");
        assert_eq!(tok.decode(&ids, true), "ab ab12b");
        assert!(matches!(
            tok.encode("c", false),
            Err(TokenizerError::UnknownSymbol { .. })
        ));
    }

    const MIXED: &str = "  Héllo\t\tworld!!\n\n\n  it's 2024... naïve café ☕ 🚀🚀 é";

    fn check(var: &str, cases: &[(&str, &[u32])]) {
        let Ok(path) = env::var(var) else {
            println!("skipping: {var} is not set");
            return;
        };
        let tok = Tokenizer::load(path).unwrap();
        for (text, want) in cases {
            let got = tok.encode(text, true).unwrap();
            assert_eq!(&got, want, "{text}");
            let bare = tok.encode(text, false).unwrap();
            assert_eq!(tok.decode(&bare, false), *text);
        }
    }

    #[test]
    fn qwen_tokenizer_matches_reference_ids() {
        check(
            "CETANA_TEST_QWEN_TOKENIZER",
            &[
                ("The capital of France is", &[785, 6722, 315, 9625, 374]),
                (
                    "def fibonacci(n):\n    if n < 2:",
                    &[750, 75698, 1445, 982, 262, 421, 308, 366, 220, 17, 25],
                ),
                (
                    "안녕하세요, 저는 Cetana입니다. 1234567 apples! <|im_start|>user\nhi<|im_end|>",
                    &[
                        126246, 144370, 91145, 11, 134561, 356, 295, 3362, 78952, 13, 220, 16, 17,
                        18, 19, 20, 21, 22, 40676, 0, 220, 151644, 872, 198, 6023, 151645,
                    ],
                ),
                (
                    MIXED,
                    &[
                        220, 472, 18503, 385, 197, 76508, 2928, 1406, 220, 432, 594, 220, 17, 15,
                        17, 19, 1112, 94880, 586, 51950, 25125, 243, 11162, 248, 222, 145836, 3958,
                    ],
                ),
            ],
        );
    }

    #[test]
    fn llama3_tokenizer_matches_reference_ids() {
        check(
            "CETANA_TEST_LLAMA3_TOKENIZER",
            &[
                (
                    "The capital of France is",
                    &[128000, 791, 6864, 315, 9822, 374],
                ),
                (
                    MIXED,
                    &[
                        128000, 220, 473, 19010, 385, 197, 77608, 3001, 1432, 220, 433, 596, 220,
                        2366, 19, 1131, 95980, 588, 53050, 26182, 243, 11410, 248, 222, 9468, 248,
                        222, 4046,
                    ],
                ),
                (
                    "<|begin_of_text|>x<|eot_id|>  ",
                    &[128000, 128000, 87, 128009, 256],
                ),
            ],
        );
    }
}
