use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::str;

use super::error::{CheckpointError, CheckpointResult};
use super::header::{self, MAX_HEADER_LEN};
use crate::device::Device;
use crate::tensor::Tensor;

/// Tensors and string metadata of a checkpoint.
pub type Loaded = (BTreeMap<String, Tensor>, BTreeMap<String, String>);

/// Read a safetensors file and place every tensor on `device`.
pub fn load(path: impl AsRef<Path>, device: &Device) -> CheckpointResult<Loaded> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|source| CheckpointError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    parse(&bytes, device)
}

pub(super) fn parse(bytes: &[u8], device: &Device) -> CheckpointResult<Loaded> {
    let Some((prefix, rest)) = bytes.split_first_chunk::<8>() else {
        return Err(CheckpointError::FileTooShort { len: bytes.len() });
    };
    let header_len = u64::from_le_bytes(*prefix);
    if header_len > MAX_HEADER_LEN {
        return Err(CheckpointError::HeaderTooLarge {
            header_len,
            limit: MAX_HEADER_LEN,
        });
    }
    let truncated = CheckpointError::HeaderTruncated {
        header_len,
        file_len: bytes.len(),
    };
    let Ok(header_len) = usize::try_from(header_len) else {
        return Err(truncated);
    };
    if header_len > rest.len() {
        return Err(truncated);
    }
    let (json, data) = rest.split_at(header_len);
    let json = str::from_utf8(json).map_err(|_| CheckpointError::HeaderNotUtf8)?;
    let header = header::parse(json, data.len())?;
    let mut tensors = BTreeMap::new();
    for entry in header.entries {
        let tensor = Tensor::from_bytes(
            entry.dtype,
            &entry.shape,
            &data[entry.begin..entry.end],
            device,
        )?;
        tensors.insert(entry.name, tensor);
    }
    Ok((tensors, header.metadata))
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;

    fn file(json: &str, data: &[u8]) -> Vec<u8> {
        let mut json = json.to_owned();
        while json.len() % 8 != 0 {
            json.push(' ');
        }
        let mut out = (json.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(json.as_bytes());
        out.extend_from_slice(data);
        out
    }

    const TWO: &str = r#"{"__metadata__":{"format":"pt"},"b":{"dtype":"BOOL","shape":[2],"data_offsets":[8,10]},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;

    fn two_data() -> Vec<u8> {
        let mut data = Vec::new();
        data.extend_from_slice(&1.5f32.to_le_bytes());
        data.extend_from_slice(&(-2.0f32).to_le_bytes());
        data.extend_from_slice(&[1, 0]);
        data
    }

    #[test]
    fn reads_hand_built_fixture() {
        let cpu = Device::cpu();
        let (tensors, metadata) = parse(&file(TWO, &two_data()), &cpu).unwrap();
        assert_eq!(metadata["format"], "pt");
        assert_eq!(tensors["a"].dtype(), DType::F32);
        assert_eq!(tensors["a"].to_vec::<f32>().unwrap(), [1.5, -2.0]);
        assert_eq!(tensors["b"].to_vec::<bool>().unwrap(), [true, false]);
    }

    #[test]
    fn rejects_malformed_files() {
        let cpu = Device::cpu();
        let good = file(TWO, &two_data());
        let err = |bytes: &[u8]| parse(bytes, &cpu).unwrap_err();
        assert!(matches!(err(&[]), CheckpointError::FileTooShort { .. }));
        assert!(matches!(
            err(&good[..5]),
            CheckpointError::FileTooShort { .. }
        ));
        assert!(matches!(
            err(&good[..good.len() - 1]),
            CheckpointError::OutOfRange { .. }
        ));
        assert!(matches!(
            err(&good[..20]),
            CheckpointError::HeaderTruncated { .. }
        ));
        let mut huge = good.clone();
        huge[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(err(&huge), CheckpointError::HeaderTooLarge { .. }));
        let mut long = good.clone();
        long[..8].copy_from_slice(&(good.len() as u64).to_le_bytes());
        assert!(matches!(
            err(&long),
            CheckpointError::HeaderTruncated { .. }
        ));
        let mut not_utf8 = 8u64.to_le_bytes().to_vec();
        not_utf8.extend_from_slice(&[0xff; 8]);
        assert!(matches!(err(&not_utf8), CheckpointError::HeaderNotUtf8));
        assert!(matches!(
            err(&file("{oops}", &[])),
            CheckpointError::Json(_)
        ));
        let dup = r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        assert!(matches!(
            err(&file(dup, &[0])),
            CheckpointError::DuplicateKey { .. }
        ));
        let overlap = r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}}"#;
        assert!(matches!(
            err(&file(overlap, &[0; 3])),
            CheckpointError::Overlap { .. }
        ));
        let hole = r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"U8","shape":[1],"data_offsets":[2,3]}}"#;
        assert!(matches!(
            err(&file(hole, &[0; 3])),
            CheckpointError::Hole { .. }
        ));
        let range = r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;
        assert!(matches!(
            err(&file(range, &[0; 2])),
            CheckpointError::OutOfRange { .. }
        ));
        let size = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#;
        assert!(matches!(
            err(&file(size, &[0; 4])),
            CheckpointError::SizeMismatch { .. }
        ));
        let dtype = r#"{"a":{"dtype":"F8","shape":[1],"data_offsets":[0,1]}}"#;
        assert!(matches!(
            err(&file(dtype, &[0])),
            CheckpointError::UnknownDType { .. }
        ));
        let bool_byte = r#"{"a":{"dtype":"BOOL","shape":[1],"data_offsets":[0,1]}}"#;
        assert!(matches!(
            err(&file(bool_byte, &[7])),
            CheckpointError::Tensor(_)
        ));
    }

    #[test]
    fn mutated_files_never_panic() {
        let cpu = Device::cpu();
        let good = file(TWO, &two_data());
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..3000 {
            let mut bytes = good.clone();
            for _ in 0..3 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let at = (state >> 33) as usize % bytes.len();
                bytes[at] = (state >> 11) as u8;
            }
            let cut = (state >> 40) as usize % (bytes.len() + 1);
            let _ = parse(&bytes, &cpu);
            let _ = parse(&bytes[..cut], &cpu);
        }
    }

    #[test]
    fn missing_file_is_io_error() {
        let result = load("/nonexistent/dir/model.safetensors", &Device::cpu());
        assert!(matches!(result, Err(CheckpointError::Io { .. })));
    }
}
