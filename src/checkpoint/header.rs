use std::collections::{BTreeMap, HashSet};

use numina::DType;

use super::error::{CheckpointError, CheckpointResult, Field};
use crate::json::Json;

pub(super) const METADATA_KEY: &str = "__metadata__";
pub(super) const MAX_HEADER_LEN: u64 = 100_000_000;

const DTYPES: [(&str, DType); 8] = [
    ("F32", DType::F32),
    ("F16", DType::F16),
    ("BF16", DType::BF16),
    ("F64", DType::F64),
    ("I32", DType::I32),
    ("I64", DType::I64),
    ("U8", DType::U8),
    ("BOOL", DType::Bool),
];

pub(super) fn dtype_name(dtype: DType) -> Option<&'static str> {
    DTYPES.iter().find(|(_, d)| *d == dtype).map(|(n, _)| *n)
}

/// One tensor entry with offsets relative to the start of the data buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Entry {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub begin: usize,
    pub end: usize,
}

#[derive(Debug, Default)]
pub(super) struct Header {
    pub entries: Vec<Entry>,
    pub metadata: BTreeMap<String, String>,
}

fn bad(name: Option<&str>, field: Field) -> CheckpointError {
    CheckpointError::BadField {
        name: name.map(str::to_owned),
        field,
    }
}

fn to_usize(name: &str, field: Field, value: &Json) -> CheckpointResult<usize> {
    value.as_usize().ok_or_else(|| bad(Some(name), field))
}

/// Members of an object, rejecting a key given twice.
fn members(value: Json, field: Field, name: Option<&str>) -> CheckpointResult<Vec<(String, Json)>> {
    let Json::Object(members) = value else {
        return Err(bad(name, field));
    };
    let mut seen = HashSet::new();
    for (key, _) in &members {
        if !seen.insert(key.as_str()) {
            return Err(CheckpointError::DuplicateKey { name: key.clone() });
        }
    }
    Ok(members)
}

fn entry(name: &str, value: Json) -> CheckpointResult<Entry> {
    let members = members(value, Field::Entry, Some(name))?;
    let (mut dtype, mut shape, mut offsets) = (None, None, None);
    for (key, value) in members {
        let slot = match key.as_str() {
            "dtype" => &mut dtype,
            "shape" => &mut shape,
            "data_offsets" => &mut offsets,
            _ => return Err(bad(Some(name), Field::Entry)),
        };
        *slot = Some(value);
    }
    let (Some(dtype), Some(shape), Some(offsets)) = (dtype, shape, offsets) else {
        return Err(bad(Some(name), Field::Entry));
    };
    let Json::String(dtype_text) = dtype else {
        return Err(bad(Some(name), Field::DType));
    };
    let Some((_, dtype)) = DTYPES.iter().find(|(n, _)| *n == dtype_text) else {
        return Err(CheckpointError::UnknownDType {
            name: name.to_owned(),
            dtype: dtype_text,
        });
    };
    let Json::Array(dims) = shape else {
        return Err(bad(Some(name), Field::Shape));
    };
    let shape = dims
        .iter()
        .map(|d| to_usize(name, Field::Shape, d))
        .collect::<CheckpointResult<Vec<usize>>>()?;
    let Json::Array(pair) = offsets else {
        return Err(bad(Some(name), Field::DataOffsets));
    };
    let [begin, end] = pair.as_slice() else {
        return Err(bad(Some(name), Field::DataOffsets));
    };
    Ok(Entry {
        name: name.to_owned(),
        dtype: *dtype,
        shape,
        begin: to_usize(name, Field::DataOffsets, begin)?,
        end: to_usize(name, Field::DataOffsets, end)?,
    })
}

fn metadata(value: Json) -> CheckpointResult<BTreeMap<String, String>> {
    members(value, Field::Metadata, None)?
        .into_iter()
        .map(|(key, value)| match value {
            Json::String(text) => Ok((key, text)),
            _ => Err(bad(None, Field::Metadata)),
        })
        .collect()
}

/// Bytes a tensor of `dtype` and `shape` occupies, or `None` on overflow.
pub(super) fn byte_size(dtype: DType, shape: &[usize]) -> Option<usize> {
    let numel = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    dtype.byte_len(numel).ok()
}

/// Parse and validate a header against a data buffer of `data_len` bytes. Entries come back
/// ordered by position in the buffer.
pub(super) fn parse(json: &str, data_len: usize) -> CheckpointResult<Header> {
    let root = Json::parse(json).map_err(CheckpointError::Json)?;
    let members = members(root, Field::Header, None)?;
    let mut header = Header::default();
    for (name, value) in members {
        if name == METADATA_KEY {
            header.metadata = metadata(value)?;
        } else {
            header.entries.push(entry(&name, value)?);
        }
    }
    validate(&mut header.entries, data_len)?;
    Ok(header)
}

fn validate(entries: &mut [Entry], data_len: usize) -> CheckpointResult<()> {
    for e in entries.iter() {
        let expected =
            byte_size(e.dtype, &e.shape).ok_or_else(|| CheckpointError::ShapeOverflow {
                name: e.name.clone(),
            })?;
        if e.end < e.begin {
            return Err(CheckpointError::OffsetsReversed {
                name: e.name.clone(),
                begin: e.begin,
                end: e.end,
            });
        }
        if e.end > data_len {
            return Err(CheckpointError::OutOfRange {
                name: e.name.clone(),
                end: e.end,
                data_len,
            });
        }
        if e.end - e.begin != expected {
            return Err(CheckpointError::SizeMismatch {
                name: e.name.clone(),
                expected,
                got: e.end - e.begin,
            });
        }
    }
    entries.sort_by_key(|e| (e.begin, e.end));
    let mut cursor = 0;
    for e in entries.iter() {
        if e.begin < cursor {
            return Err(CheckpointError::Overlap {
                name: e.name.clone(),
            });
        }
        if e.begin > cursor {
            return Err(CheckpointError::Hole {
                at: cursor,
                next: e.begin,
            });
        }
        cursor = e.end;
    }
    if cursor != data_len {
        return Err(CheckpointError::Hole {
            at: cursor,
            next: data_len,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::str;

    use super::*;

    const GOOD: &str = r#"{"__metadata__":{"k":"v\u00e9"},"b":{"dtype":"U8","shape":[3],"data_offsets":[4,7]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}   "#;

    #[test]
    fn parses_and_orders_entries() {
        let header = parse(GOOD, 7).unwrap();
        assert_eq!(header.metadata["k"], "vé");
        let names: Vec<&str> = header.entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["a", "b"]);
        assert_eq!(header.entries[0].dtype, DType::F32);
        assert_eq!(parse("{}", 0).unwrap().entries.len(), 0);
    }

    #[test]
    fn rejects_malformed_headers() {
        let t = |name: &str, shape: &str, off: &str, dtype: &str| {
            format!(r#"{{"{name}":{{"dtype":"{dtype}","shape":{shape},"data_offsets":{off}}}}}"#)
        };
        let json_error = |text: &str| matches!(parse(text, 4), Err(CheckpointError::Json(_)));
        for text in [
            format!("{}1{}", "[".repeat(40), "]".repeat(40)).as_str(),
            "",
            "[]",
            "{",
            "{\"a\"}",
            "{} x",
            "{\"a\":01}",
            "{\"a\":-1}",
            "{\"a\":1.5}",
            r#"{"a":{"dtype":"U8","dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        ] {
            assert!(parse(text, 4).is_err(), "{text}");
        }
        assert!(json_error("{\"a\":\"\\q\"}"));
        assert!(json_error("{\"a\":\"\\ud800\"}"));
        assert!(json_error("{\"a\":\"x\ny\"}"));
        assert!(json_error(&"{\"a\":".repeat(40)));
        assert!(json_error("{\"a\":99999999999999999999999}"));
        assert!(matches!(
            parse(
                r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":1}"#,
                1
            ),
            Err(CheckpointError::DuplicateKey { .. })
        ));
        assert!(matches!(
            parse(&t("a", "[1]", "[0,4]", "F8"), 4),
            Err(CheckpointError::UnknownDType { .. })
        ));
        assert!(matches!(
            parse(&t("a", "[2]", "[0,4]", "F32"), 4),
            Err(CheckpointError::SizeMismatch { .. })
        ));
        assert!(matches!(
            parse(&t("a", "[18446744073709551615,2]", "[0,0]", "F32"), 0),
            Err(CheckpointError::ShapeOverflow { .. })
        ));
        assert!(matches!(
            parse(&t("a", "[1]", "[0,4]", "F32"), 3),
            Err(CheckpointError::OutOfRange { .. })
        ));
        assert!(matches!(
            parse(&t("a", "[1]", "[4,0]", "F32"), 4),
            Err(CheckpointError::OffsetsReversed { .. })
        ));
        assert!(matches!(
            parse(&t("a", "[1]", "[0,4]", "F32"), 8),
            Err(CheckpointError::Hole { .. })
        ));
        assert!(matches!(
            parse(&t("a", "[1]", "[0,4,5]", "F32"), 4),
            Err(CheckpointError::BadField { .. })
        ));
        let overlap = r#"{"a":{"dtype":"U8","shape":[3],"data_offsets":[0,3]},"b":{"dtype":"U8","shape":[3],"data_offsets":[2,5]}}"#;
        assert!(matches!(
            parse(overlap, 5),
            Err(CheckpointError::Overlap { .. })
        ));
        let hole = r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"U8","shape":[1],"data_offsets":[2,3]}}"#;
        assert!(matches!(parse(hole, 3), Err(CheckpointError::Hole { .. })));
    }

    #[test]
    fn arbitrary_bytes_never_panic() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..2000 {
            let mut text = GOOD.as_bytes().to_vec();
            for _ in 0..4 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let at = (state >> 33) as usize % text.len();
                text[at] = (state >> 17) as u8 & 0x7f;
            }
            if let Ok(text) = str::from_utf8(&text) {
                let _ = parse(text, 7);
            }
        }
    }
}
