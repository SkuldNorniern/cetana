use std::collections::BTreeMap;
use std::fmt::Write as _;
#[cfg(unix)]
use std::fs::File;
use std::fs::{self, OpenOptions};
use std::io::{Error, ErrorKind, Write as _};
use std::path::Path;
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};

use super::error::{CheckpointError, CheckpointResult};
use super::header::{METADATA_KEY, dtype_name};
use crate::tensor::Tensor;

fn push_string(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Serialize tensors and metadata into safetensors bytes.
pub(super) fn encode(
    tensors: &BTreeMap<String, Tensor>,
    metadata: Option<&BTreeMap<String, String>>,
) -> CheckpointResult<Vec<u8>> {
    let mut json = String::from("{");
    let mut data: Vec<u8> = Vec::new();
    if let Some(metadata) = metadata.filter(|m| !m.is_empty()) {
        push_string(&mut json, METADATA_KEY);
        json.push_str(":{");
        for (i, (key, value)) in metadata.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            push_string(&mut json, key);
            json.push(':');
            push_string(&mut json, value);
        }
        json.push_str("},");
    }
    for (name, tensor) in tensors {
        if name == METADATA_KEY {
            return Err(CheckpointError::ReservedName);
        }
        let dtype = tensor.dtype();
        let Some(dtype_text) = dtype_name(dtype) else {
            return Err(CheckpointError::UnsupportedDType {
                name: name.clone(),
                dtype,
            });
        };
        let begin = data.len();
        data.extend_from_slice(&tensor.to_bytes()?);
        push_string(&mut json, name);
        let _ = write!(json, ":{{\"dtype\":\"{dtype_text}\",\"shape\":[");
        for (i, dim) in tensor.dims().iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let _ = write!(json, "{dim}");
        }
        let _ = write!(json, "],\"data_offsets\":[{begin},{}]}},", data.len());
    }
    if json.ends_with(',') {
        json.pop();
    }
    json.push('}');
    while json.len() % 8 != 0 {
        json.push(' ');
    }
    let mut out = Vec::with_capacity(8 + json.len() + data.len());
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    out.extend_from_slice(json.as_bytes());
    out.extend_from_slice(&data);
    Ok(out)
}

static NEXT_STAGING: AtomicU64 = AtomicU64::new(0);

/// Write `bytes` to `path` through a uniquely named file beside it, flushed to disk before
/// the rename, and flush the directory afterwards. A failed write leaves any earlier file
/// intact and removes its own staging file.
pub(super) fn write_atomically(path: &Path, bytes: &[u8]) -> CheckpointResult<()> {
    let io = |source| CheckpointError::Io {
        path: path.to_path_buf(),
        source,
    };
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let name = path
        .file_name()
        .ok_or_else(|| io(Error::new(ErrorKind::InvalidInput, "path has no file name")))?;
    let mut staging_name = name.to_owned();
    staging_name.push(format!(
        ".{}.{}.tmp",
        process::id(),
        NEXT_STAGING.fetch_add(1, Ordering::Relaxed)
    ));
    let staging = parent.join(staging_name);
    let written = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staging)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&staging, path)?;
        // Windows cannot open a directory as a file, and NTFS journals the rename.
        #[cfg(unix)]
        File::open(parent)?.sync_all()?;
        Ok(())
    })();
    if written.is_err() {
        let _ = fs::remove_file(&staging);
    }
    written.map_err(io)
}

/// Write `tensors` to `path` as a safetensors file, atomically: the data is flushed to a
/// uniquely named file beside `path` which then replaces it, so a failed or interrupted
/// save leaves any earlier file intact.
pub fn save(
    path: impl AsRef<Path>,
    tensors: &BTreeMap<String, Tensor>,
    metadata: Option<&BTreeMap<String, String>>,
) -> CheckpointResult<()> {
    let bytes = encode(tensors, metadata)?;
    write_atomically(path.as_ref(), &bytes)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use numina::{BFloat16, DType, Float16};

    use super::super::temp_path;
    use super::*;
    use crate::device::Device;
    use crate::nn::gpu_device;

    fn round_trip(tensors: &BTreeMap<String, Tensor>, device: &Device) -> BTreeMap<String, Tensor> {
        let path = temp_path("round");
        save(&path, tensors, None).unwrap();
        let (loaded, _) = super::super::load(&path, device).unwrap();
        let _ = fs::remove_file(&path);
        loaded
    }

    #[test]
    fn writer_matches_spec_bytes() {
        let cpu = Device::cpu();
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "b".to_owned(),
            Tensor::from_vec(vec![true, false], &[2], &cpu).unwrap(),
        );
        tensors.insert(
            "a".to_owned(),
            Tensor::from_vec(vec![1.5f32, -2.0], &[2], &cpu).unwrap(),
        );
        let metadata = BTreeMap::from([("format".to_owned(), "pt".to_owned())]);
        let got = encode(&tensors, Some(&metadata)).unwrap();

        let mut json = String::from(
            r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"BOOL","shape":[2],"data_offsets":[8,10]}}"#,
        );
        while json.len() % 8 != 0 {
            json.push(' ');
        }
        let mut want = (json.len() as u64).to_le_bytes().to_vec();
        want.extend_from_slice(json.as_bytes());
        want.extend_from_slice(&[0, 0, 0xc0, 0x3f, 0, 0, 0, 0xc0, 1, 0]);
        assert_eq!(got, want);

        assert_eq!(encode(&BTreeMap::new(), None).unwrap(), {
            let mut empty = 8u64.to_le_bytes().to_vec();
            empty.extend_from_slice(b"{}      ");
            empty
        });
    }

    #[test]
    fn round_trips_every_dtype_empty_and_scalar() {
        let cpu = Device::cpu();
        let mut tensors = BTreeMap::new();
        let mut add = |name: &str, tensor: Tensor| {
            tensors.insert(name.to_owned(), tensor);
        };
        add(
            "f32",
            Tensor::from_vec(vec![1.0f32, -0.5, 3.25, 7.0, 8.0, 9.0], &[2, 3], &cpu).unwrap(),
        );
        add(
            "f64",
            Tensor::from_vec(vec![PI, -1e300], &[2], &cpu).unwrap(),
        );
        add(
            "f16",
            Tensor::from_vec(
                vec![Float16::from_f32(1.5), Float16::from_f32(-2.0)],
                &[2],
                &cpu,
            )
            .unwrap(),
        );
        add(
            "bf16",
            Tensor::from_vec(
                vec![BFloat16::from_f32(0.5), BFloat16::from_f32(4.0)],
                &[2],
                &cpu,
            )
            .unwrap(),
        );
        add(
            "i32",
            Tensor::from_vec(vec![i32::MIN, 0, i32::MAX], &[3], &cpu).unwrap(),
        );
        add(
            "i64",
            Tensor::from_vec(vec![i64::MIN, i64::MAX], &[2], &cpu).unwrap(),
        );
        add(
            "u8",
            Tensor::from_vec(vec![0u8, 255, 7, 9], &[2, 2], &cpu).unwrap(),
        );
        add(
            "bool",
            Tensor::from_vec(vec![true, false, true], &[3], &cpu).unwrap(),
        );
        add("empty", Tensor::zeros(&[0, 4], DType::F32, &cpu).unwrap());
        add("scalar", Tensor::from_vec(vec![42i32], &[], &cpu).unwrap());
        add(
            "strided",
            Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2], &cpu)
                .unwrap()
                .transpose(0, 1)
                .unwrap(),
        );
        let loaded = round_trip(&tensors, &cpu);
        assert_eq!(loaded.len(), tensors.len());
        for (name, want) in &tensors {
            let got = &loaded[name];
            assert_eq!(
                (got.dtype(), got.dims()),
                (want.dtype(), want.dims()),
                "{name}"
            );
            assert_eq!(got.to_bytes().unwrap(), want.to_bytes().unwrap(), "{name}");
        }
        assert_eq!(
            loaded["strided"].to_vec::<f32>().unwrap(),
            [1.0, 3.0, 2.0, 4.0]
        );
        assert_eq!(loaded["scalar"].item::<i32>().unwrap(), 42);
    }

    #[test]
    fn gpu_tensors_round_trip() {
        let Some(gpu) = gpu_device() else { return };
        let cpu = Device::cpu();
        let t = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2], &cpu).unwrap();
        let tensors = BTreeMap::from([("w".to_owned(), t.to(&gpu).unwrap())]);
        let loaded = round_trip(&tensors, &gpu);
        assert_eq!(loaded["w"].device(), gpu);
        assert_eq!(loaded["w"].to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn metadata_and_names_survive_escaping() {
        let cpu = Device::cpu();
        let name = "layer\"0\\\n.weight é";
        let tensors = BTreeMap::from([(
            name.to_owned(),
            Tensor::from_vec(vec![1u8], &[1], &cpu).unwrap(),
        )]);
        let metadata = BTreeMap::from([("k\t".to_owned(), "line\none \u{1}".to_owned())]);
        let path = temp_path("meta");
        save(&path, &tensors, Some(&metadata)).unwrap();
        let (loaded, got) = super::super::load(&path, &cpu).unwrap();
        let _ = fs::remove_file(&path);
        assert!(loaded.contains_key(name));
        assert_eq!(got, metadata);
    }

    #[test]
    fn rejects_unwritable_tensors() {
        let cpu = Device::cpu();
        let reserved = BTreeMap::from([(
            METADATA_KEY.to_owned(),
            Tensor::from_vec(vec![1u8], &[1], &cpu).unwrap(),
        )]);
        assert!(matches!(
            encode(&reserved, None),
            Err(CheckpointError::ReservedName)
        ));
        let int8 = BTreeMap::from([(
            "x".to_owned(),
            Tensor::zeros(&[1], DType::I8, &cpu).unwrap(),
        )]);
        assert!(matches!(
            encode(&int8, None),
            Err(CheckpointError::UnsupportedDType { .. })
        ));
    }

    #[test]
    fn save_replaces_whole_file_and_reports_missing_directory() {
        let cpu = Device::cpu();
        let path = temp_path("replace");
        for value in [1.0f32, 2.0] {
            let tensors = BTreeMap::from([(
                "x".to_owned(),
                Tensor::from_vec(vec![value], &[1], &cpu).unwrap(),
            )]);
            save(&path, &tensors, None).unwrap();
        }
        let (loaded, _) = super::super::load(&path, &cpu).unwrap();
        assert_eq!(loaded["x"].to_vec::<f32>().unwrap(), [2.0]);
        let _ = fs::remove_file(&path);
        let missing = temp_path("absent-dir").join("file.safetensors");
        assert!(matches!(
            save(&missing, &BTreeMap::new(), None),
            Err(CheckpointError::Io { .. })
        ));
    }
}
