//! A small JSON reader and writer for configs, tokenizer files, checkpoint headers and
//! profiler traces.

use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::str;

const MAX_DEPTH: usize = 64;

/// A parsed JSON value. Objects keep their members in file order.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    /// A literal without sign, fraction or exponent, kept exact.
    Integer(u64),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

/// What went wrong while reading JSON.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonSyntax {
    UnexpectedEnd,
    UnexpectedByte(u8),
    InvalidEscape,
    InvalidUnicode,
    InvalidNumber,
    NumberTooLarge,
    TooDeep,
    TrailingData,
}

/// A JSON syntax error at a byte offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsonParseError {
    pub offset: usize,
    pub syntax: JsonSyntax,
}

impl Display for JsonParseError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "bad JSON at byte {}: {:?}", self.offset, self.syntax)
    }
}

impl Error for JsonParseError {}

impl Display for Json {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Json::Null => f.write_str("null"),
            Json::Bool(value) => write!(f, "{value}"),
            Json::Integer(value) => write!(f, "{value}"),
            Json::Number(value) if !value.is_finite() => f.write_str("null"),
            Json::Number(value) => write!(f, "{value}"),
            Json::String(text) => write_string(f, text),
            Json::Array(items) => {
                f.write_str("[")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{item}")?;
                }
                f.write_str("]")
            }
            Json::Object(members) => {
                f.write_str("{")?;
                for (i, (key, value)) in members.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write_string(f, key)?;
                    write!(f, ":{value}")?;
                }
                f.write_str("}")
            }
        }
    }
}

fn write_string(f: &mut Formatter<'_>, text: &str) -> FmtResult {
    f.write_str("\"")?;
    for c in text.chars() {
        match c {
            '"' => f.write_str("\\\"")?,
            '\\' => f.write_str("\\\\")?,
            '\n' => f.write_str("\\n")?,
            '\r' => f.write_str("\\r")?,
            '\t' => f.write_str("\\t")?,
            c if (c as u32) < 0x20 => write!(f, "\\u{:04x}", c as u32)?,
            c => write!(f, "{c}")?,
        }
    }
    f.write_str("\"")
}

impl Json {
    /// Parse one JSON document.
    pub fn parse(text: &str) -> Result<Json, JsonParseError> {
        let mut reader = Reader {
            bytes: text.as_bytes(),
            at: 0,
        };
        let value = reader.value(0)?;
        reader.skip_space();
        if reader.at != reader.bytes.len() {
            return reader.fail(JsonSyntax::TrailingData);
        }
        Ok(value)
    }

    /// Member `key` of an object.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Number(n) => Some(*n),
            Json::Integer(n) => Some(*n as f64),
            _ => None,
        }
    }

    /// An [`Integer`](Json::Integer) literal.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Integer(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        usize::try_from(self.as_u64()?).ok()
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Object(members) => Some(members),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn fail<T>(&self, syntax: JsonSyntax) -> Result<T, JsonParseError> {
        Err(JsonParseError {
            offset: self.at,
            syntax,
        })
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn skip_space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn next(&mut self) -> Result<u8, JsonParseError> {
        match self.peek() {
            Some(byte) => {
                self.at += 1;
                Ok(byte)
            }
            None => self.fail(JsonSyntax::UnexpectedEnd),
        }
    }

    fn expect(&mut self, want: u8) -> Result<(), JsonParseError> {
        let byte = self.next()?;
        if byte != want {
            self.at -= 1;
            return self.fail(JsonSyntax::UnexpectedByte(byte));
        }
        Ok(())
    }

    fn word(&mut self, word: &[u8], value: Json) -> Result<Json, JsonParseError> {
        if self.bytes[self.at..].starts_with(word) {
            self.at += word.len();
            Ok(value)
        } else {
            self.fail(JsonSyntax::UnexpectedByte(self.bytes[self.at]))
        }
    }

    fn value(&mut self, depth: usize) -> Result<Json, JsonParseError> {
        if depth >= MAX_DEPTH {
            return self.fail(JsonSyntax::TooDeep);
        }
        self.skip_space();
        match self.peek() {
            None => self.fail(JsonSyntax::UnexpectedEnd),
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b't') => self.word(b"true", Json::Bool(true)),
            Some(b'f') => self.word(b"false", Json::Bool(false)),
            Some(b'n') => self.word(b"null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(byte) => self.fail(JsonSyntax::UnexpectedByte(byte)),
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json, JsonParseError> {
        self.expect(b'{')?;
        let mut members = Vec::new();
        self.skip_space();
        if self.peek() == Some(b'}') {
            self.at += 1;
            return Ok(Json::Object(members));
        }
        loop {
            self.skip_space();
            let key = self.string()?;
            self.skip_space();
            self.expect(b':')?;
            members.push((key, self.value(depth + 1)?));
            self.skip_space();
            match self.next()? {
                b',' => {}
                b'}' => return Ok(Json::Object(members)),
                byte => {
                    self.at -= 1;
                    return self.fail(JsonSyntax::UnexpectedByte(byte));
                }
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Json, JsonParseError> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_space();
        if self.peek() == Some(b']') {
            self.at += 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.skip_space();
            match self.next()? {
                b',' => {}
                b']' => return Ok(Json::Array(items)),
                byte => {
                    self.at -= 1;
                    return self.fail(JsonSyntax::UnexpectedByte(byte));
                }
            }
        }
    }

    fn number(&mut self) -> Result<Json, JsonParseError> {
        let start = self.at;
        while matches!(
            self.peek(),
            Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        ) {
            self.at += 1;
        }
        let text = str::from_utf8(&self.bytes[start..self.at]).unwrap_or("");
        let digits = text.strip_prefix('-').unwrap_or(text);
        let leading_zero = digits.len() > 1
            && digits.starts_with('0')
            && !digits[1..].starts_with(['.', 'e', 'E']);
        if !leading_zero && !text.contains(['-', '+', '.', 'e', 'E']) {
            return match text.parse::<u64>() {
                Ok(n) => Ok(Json::Integer(n)),
                Err(_) => {
                    self.at = start;
                    self.fail(JsonSyntax::NumberTooLarge)
                }
            };
        }
        match text.parse::<f64>() {
            Ok(n)
                if n.is_finite()
                    && !leading_zero
                    && digits.starts_with(|c: char| c.is_ascii_digit()) =>
            {
                Ok(Json::Number(n))
            }
            _ => {
                self.at = start;
                self.fail(JsonSyntax::InvalidNumber)
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, JsonParseError> {
        let mut code = 0u32;
        for _ in 0..4 {
            let byte = self.next()?;
            let Some(digit) = char::from(byte).to_digit(16) else {
                self.at -= 1;
                return self.fail(JsonSyntax::InvalidEscape);
            };
            code = code * 16 + digit;
        }
        Ok(code)
    }

    fn string(&mut self) -> Result<String, JsonParseError> {
        self.expect(b'"')?;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let run = self.bytes[self.at..]
                .iter()
                .position(|&b| b == b'"' || b == b'\\' || b < 0x20)
                .unwrap_or(self.bytes.len() - self.at);
            out.extend_from_slice(&self.bytes[self.at..self.at + run]);
            self.at += run;
            let byte = self.next()?;
            match byte {
                b'"' => break,
                b'\\' => {
                    let escaped = match self.next()? {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => self.unicode()?,
                        _ => {
                            self.at -= 1;
                            return self.fail(JsonSyntax::InvalidEscape);
                        }
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(escaped.encode_utf8(&mut buf).as_bytes());
                }
                _ => {
                    self.at -= 1;
                    return self.fail(JsonSyntax::UnexpectedByte(byte));
                }
            }
        }
        String::from_utf8(out).or_else(|_| self.fail(JsonSyntax::InvalidUnicode))
    }

    fn unicode(&mut self) -> Result<char, JsonParseError> {
        let high = self.hex4()?;
        let code = if (0xD800..0xDC00).contains(&high) {
            if self.next()? != b'\\' || self.next()? != b'u' {
                return self.fail(JsonSyntax::InvalidUnicode);
            }
            let low = self.hex4()?;
            if !(0xDC00..0xE000).contains(&low) {
                return self.fail(JsonSyntax::InvalidUnicode);
            }
            0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)
        } else {
            high
        };
        match char::from_u32(code) {
            Some(c) => Ok(c),
            None => self.fail(JsonSyntax::InvalidUnicode),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn written_text_parses_back() {
        let doc = Json::Object(vec![
            (
                "a\"b".to_string(),
                Json::Array(vec![Json::Number(1.5), Json::Integer(7), Json::Null]),
            ),
            ("c".to_string(), Json::String("x\n\u{1}\u{e9}".to_string())),
        ]);
        assert_eq!(Json::parse(&doc.to_string()).unwrap(), doc);
    }

    #[test]
    fn reads_values_and_rejects_malformed_text() {
        let doc = Json::parse(
            r#" {"a": [1, -2.5e3, true, false, null], "b": "x\u00e9\ud83d\ude00\n", "c": {}} "#,
        )
        .unwrap();
        let a = doc.get("a").unwrap().as_array().unwrap();
        assert_eq!(a[0].as_usize(), Some(1));
        assert_eq!(
            Json::parse("18446744073709551615").unwrap().as_u64(),
            Some(u64::MAX)
        );
        assert_eq!(
            Json::parse("18446744073709551616").unwrap_err().syntax,
            JsonSyntax::NumberTooLarge
        );
        assert_eq!(Json::parse("2.0").unwrap().as_usize(), None);
        assert_eq!(a[1].as_f64(), Some(-2500.0));
        assert_eq!(a[2].as_bool(), Some(true));
        assert!(a[4].is_null());
        assert_eq!(doc.get("b").unwrap().as_str(), Some("xé😀\n"));
        for bad in [
            "",
            "{",
            "[1,]",
            "01",
            "1 2",
            "\"\\x\"",
            "tru",
            "-",
            "\"\\ud800\"",
        ] {
            assert!(Json::parse(bad).is_err(), "{bad}");
        }
        let deep = "[".repeat(100) + &"]".repeat(100);
        assert_eq!(Json::parse(&deep).unwrap_err().syntax, JsonSyntax::TooDeep);
    }
}
