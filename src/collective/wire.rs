use std::io::{Error as IoError, Read, Write};
use std::net::TcpStream;

use aes_gcm::Aes256Gcm;
use aes_gcm::aead::{AeadInOut, KeyInit, Nonce, Tag};
use numina::DType;

use super::error::{CollectiveError, CollectiveResult, IoContext};

pub(super) const FRAME_MAGIC: [u8; 4] = *b"CTNF";
pub(super) const HEADER_LEN: usize = 20;
/// Largest payload a single frame may carry.
pub(super) const FRAME_CAP: usize = 4 << 20;
/// Payload size the sender splits chunks into so receive, reduce and send overlap.
pub(super) const PIECE: usize = 1 << 20;

/// Bytes of authentication tag that follow every sealed frame payload.
pub(super) const TAG_LEN: usize = 16;

/// AES-256-GCM state for the frames of one direction of one stream. The nonce is the
/// frame's sequence number, which both ends count, so a key never sees a nonce twice and
/// a replayed or reordered frame fails to open.
pub(super) struct FrameCipher(Box<Aes256Gcm>);

fn frame_nonce(seq: u64) -> Nonce<Aes256Gcm> {
    let mut out = [0u8; 12];
    out[..8].copy_from_slice(&seq.to_le_bytes());
    Nonce::<Aes256Gcm>::from(out)
}

impl FrameCipher {
    pub(super) fn new(key: [u8; 32]) -> Self {
        Self(Box::new(Aes256Gcm::new(&key.into())))
    }

    /// Encrypt `payload` in place, binding `header`, and return the tag.
    pub(super) fn seal(
        &self,
        seq: u64,
        header: &[u8],
        payload: &mut [u8],
    ) -> CollectiveResult<[u8; TAG_LEN]> {
        let len = payload.len();
        let tag = self
            .0
            .encrypt_inout_detached(&frame_nonce(seq), header, payload.into())
            .map_err(|_| CollectiveError::FrameTooLarge {
                len,
                cap: FRAME_CAP,
            })?;
        let mut out = [0u8; TAG_LEN];
        out.copy_from_slice(&tag);
        Ok(out)
    }

    /// Decrypt `payload` in place if `tag` matches; false leaves it unusable.
    pub(super) fn open(&self, seq: u64, header: &[u8], payload: &mut [u8], tag: &[u8]) -> bool {
        let Ok(tag) = Tag::<Aes256Gcm>::try_from(tag) else {
            return false;
        };
        self.0
            .decrypt_inout_detached(&frame_nonce(seq), header, payload.into(), &tag)
            .is_ok()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Kind {
    ReduceScatter = 1,
    AllGather = 2,
    Broadcast = 3,
    Barrier = 4,
}

impl Kind {
    pub(super) fn from_code(code: u8) -> CollectiveResult<Self> {
        match code {
            1 => Ok(Self::ReduceScatter),
            2 => Ok(Self::AllGather),
            3 => Ok(Self::Broadcast),
            4 => Ok(Self::Barrier),
            kind => Err(CollectiveError::UnknownFrameKind { kind }),
        }
    }
}

pub(super) struct Header {
    pub(super) kind: Kind,
    pub(super) dtype: DType,
    pub(super) seq: u64,
    pub(super) len: usize,
}

pub(super) fn dtype_from_code(code: u8) -> CollectiveResult<DType> {
    [DType::F32, DType::BF16, DType::I32, DType::I64]
        .into_iter()
        .find(|dtype| *dtype as u8 == code)
        .ok_or(CollectiveError::UnknownFrameKind { kind: code })
}

pub(super) fn encode_header(kind: Kind, dtype: DType, seq: u64, len: usize) -> [u8; HEADER_LEN] {
    let mut out = [0u8; HEADER_LEN];
    out[..4].copy_from_slice(&FRAME_MAGIC);
    out[4] = kind as u8;
    out[5] = dtype as u8;
    out[8..16].copy_from_slice(&seq.to_le_bytes());
    out[16..20].copy_from_slice(&(len as u32).to_le_bytes());
    out
}

pub(super) fn decode_header(raw: &[u8; HEADER_LEN]) -> CollectiveResult<Header> {
    let mut magic = [0u8; 4];
    magic.copy_from_slice(&raw[..4]);
    if magic != FRAME_MAGIC {
        return Err(CollectiveError::BadMagic { got: magic });
    }
    let mut seq = [0u8; 8];
    seq.copy_from_slice(&raw[8..16]);
    let mut len = [0u8; 4];
    len.copy_from_slice(&raw[16..20]);
    let len = u32::from_le_bytes(len) as usize;
    if len > FRAME_CAP {
        return Err(CollectiveError::FrameTooLarge {
            len,
            cap: FRAME_CAP,
        });
    }
    Ok(Header {
        kind: Kind::from_code(raw[4])?,
        dtype: dtype_from_code(raw[5])?,
        seq: u64::from_le_bytes(seq),
        len,
    })
}

pub(super) fn map_io(error: IoError, context: IoContext, peer: usize) -> CollectiveError {
    use std::io::ErrorKind::*;
    match error.kind() {
        WouldBlock | TimedOut => CollectiveError::Timeout { peer },
        UnexpectedEof | ConnectionReset | ConnectionAborted | BrokenPipe => {
            CollectiveError::PeerClosed { peer }
        }
        kind => CollectiveError::Io { kind, context },
    }
}

pub(super) fn read_exact(
    stream: &mut TcpStream,
    buf: &mut [u8],
    context: IoContext,
    peer: usize,
) -> CollectiveResult<()> {
    stream
        .read_exact(buf)
        .map_err(|error| map_io(error, context, peer))
}

pub(super) fn write_all(
    stream: &mut TcpStream,
    buf: &[u8],
    context: IoContext,
    peer: usize,
) -> CollectiveResult<()> {
    stream
        .write_all(buf)
        .map_err(|error| map_io(error, context, peer))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_round_trips_and_rejects_garbage() {
        let raw = encode_header(Kind::AllGather, DType::BF16, 7, 1234);
        let header = decode_header(&raw).unwrap();
        assert_eq!(header.kind, Kind::AllGather);
        assert_eq!(header.dtype, DType::BF16);
        assert_eq!((header.seq, header.len), (7, 1234));

        let mut bad_magic = raw;
        bad_magic[0] = b'X';
        assert!(matches!(
            decode_header(&bad_magic),
            Err(CollectiveError::BadMagic { .. })
        ));
        let huge = encode_header(Kind::Barrier, DType::F32, 0, FRAME_CAP + 1);
        assert!(matches!(
            decode_header(&huge),
            Err(CollectiveError::FrameTooLarge { .. })
        ));
        let mut bad_kind = raw;
        bad_kind[4] = 99;
        assert!(matches!(
            decode_header(&bad_kind),
            Err(CollectiveError::UnknownFrameKind { kind: 99 })
        ));
    }
}
