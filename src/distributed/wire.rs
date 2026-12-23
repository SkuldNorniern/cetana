use std::io::{Error as IoError, ErrorKind, Read, Write};
use std::net::TcpStream;

use aes_gcm::Aes256Gcm;
use aes_gcm::aead::{AeadInOut, KeyInit, Nonce, Tag as AeadTag};

use super::error::{DistributedError, DistributedResult, FrameFault, IoContext};

const FRAME_MAGIC: [u8; 4] = *b"CTNF";
pub(super) const HEADER_LEN: usize = 28;
/// Largest payload one frame may carry.
pub(super) const FRAME_CAP: usize = 4 << 20;
/// Payload size messages are cut into, so receive, reduce and send overlap.
pub(super) const PIECE: usize = 1 << 20;
/// Bytes of authentication tag after every sealed payload.
pub(super) const SEAL_LEN: usize = 16;

/// Which step of which collective a message belongs to. A receiver that finds another
/// tag than it waits for knows the ranks fell out of step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Op {
    ReduceScatter = 1,
    AllGather = 2,
    Broadcast = 3,
    Barrier = 4,
    Point = 5,
    Exchange = 6,
}

/// What a frame header says.
pub(super) struct Header {
    pub(super) op: u8,
    pub(super) lane: u64,
    pub(super) seq: u64,
    pub(super) len: usize,
}

pub(super) fn encode_header(op: Op, lane: u64, seq: u64, len: usize) -> [u8; HEADER_LEN] {
    let mut out = [0u8; HEADER_LEN];
    out[..4].copy_from_slice(&FRAME_MAGIC);
    out[4] = op as u8;
    out[8..16].copy_from_slice(&lane.to_le_bytes());
    out[16..24].copy_from_slice(&seq.to_le_bytes());
    out[24..28].copy_from_slice(&(len as u32).to_le_bytes());
    out
}

pub(super) fn decode_header(raw: &[u8; HEADER_LEN]) -> Result<Header, FrameFault> {
    if raw[..4] != FRAME_MAGIC {
        return Err(FrameFault::Malformed);
    }
    let word = |at: usize| {
        let mut out = [0u8; 8];
        out.copy_from_slice(&raw[at..at + 8]);
        u64::from_le_bytes(out)
    };
    let len = u32::from_le_bytes([raw[24], raw[25], raw[26], raw[27]]) as usize;
    if len > FRAME_CAP {
        return Err(FrameFault::TooLarge);
    }
    Ok(Header {
        op: raw[4],
        lane: word(8),
        seq: word(16),
        len,
    })
}

/// AES-256-GCM for the frames of one direction of one stream. The nonce is the frame's
/// sequence number, which both ends count, so a key never sees a nonce twice and a replayed
/// or reordered frame fails to open.
pub(super) struct FrameCipher(Box<Aes256Gcm>);

fn frame_nonce(seq: u64) -> Nonce<Aes256Gcm> {
    let mut out = [0u8; 12];
    out[..8].copy_from_slice(&seq.to_le_bytes());
    Nonce::<Aes256Gcm>::from(out)
}

impl FrameCipher {
    pub(super) fn new(key: [u8; 32]) -> FrameCipher {
        FrameCipher(Box::new(Aes256Gcm::new(&key.into())))
    }

    /// Encrypt `payload` in place, binding `header`, and return the tag.
    pub(super) fn seal(
        &self,
        seq: u64,
        header: &[u8],
        payload: &mut [u8],
    ) -> Result<[u8; SEAL_LEN], FrameFault> {
        let tag = self
            .0
            .encrypt_inout_detached(&frame_nonce(seq), header, payload.into())
            .map_err(|_| FrameFault::TooLarge)?;
        let mut out = [0u8; SEAL_LEN];
        out.copy_from_slice(&tag);
        Ok(out)
    }

    /// Decrypt `payload` in place if `tag` matches; false leaves it unusable.
    pub(super) fn open(&self, seq: u64, header: &[u8], payload: &mut [u8], tag: &[u8]) -> bool {
        let Ok(tag) = AeadTag::<Aes256Gcm>::try_from(tag) else {
            return false;
        };
        self.0
            .decrypt_inout_detached(&frame_nonce(seq), header, payload.into(), &tag)
            .is_ok()
    }
}

pub(super) fn map_io(error: IoError, context: IoContext, peer: Option<usize>) -> DistributedError {
    match (error.kind(), peer) {
        (ErrorKind::WouldBlock | ErrorKind::TimedOut, Some(peer)) => {
            DistributedError::Timeout { peer }
        }
        (
            ErrorKind::UnexpectedEof
            | ErrorKind::ConnectionReset
            | ErrorKind::ConnectionAborted
            | ErrorKind::BrokenPipe,
            Some(peer),
        ) => DistributedError::PeerClosed { peer },
        (kind, peer) => DistributedError::Io {
            kind,
            context,
            peer,
        },
    }
}

pub(super) fn read_exact(
    stream: &mut TcpStream,
    buf: &mut [u8],
    context: IoContext,
    peer: Option<usize>,
) -> DistributedResult<()> {
    stream
        .read_exact(buf)
        .map_err(|error| map_io(error, context, peer))
}

pub(super) fn write_all(
    stream: &mut TcpStream,
    buf: &[u8],
    context: IoContext,
    peer: Option<usize>,
) -> DistributedResult<()> {
    stream
        .write_all(buf)
        .map_err(|error| map_io(error, context, peer))
}

/// Byte range of stripe `index` when `len` bytes are split over `count` streams. Bounds
/// fall on multiples of 8 so no element is cut.
pub(super) fn stripe(len: usize, count: usize, index: usize) -> (usize, usize) {
    let units = len / 8;
    let start = |i: usize| 8 * (i * (units / count) + i.min(units % count));
    let end = if index + 1 == count {
        len
    } else {
        start(index + 1)
    };
    (start(index), end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_round_trips_and_rejects_garbage() {
        let raw = encode_header(Op::Point, 0xdead_beef_0102, 7, 1234);
        let header = decode_header(&raw).unwrap();
        assert_eq!(
            (header.op, header.lane, header.seq, header.len),
            (Op::Point as u8, 0xdead_beef_0102, 7, 1234)
        );
        let mut bad = raw;
        bad[0] = b'X';
        assert!(matches!(decode_header(&bad), Err(FrameFault::Malformed)));
        let huge = encode_header(Op::Point, 0, 0, FRAME_CAP + 1);
        assert!(matches!(decode_header(&huge), Err(FrameFault::TooLarge)));
    }

    #[test]
    fn sealed_frames_reject_tampering_and_replay() {
        let cipher = FrameCipher::new([3; 32]);
        let header = encode_header(Op::Point, 1, 5, 4);
        let mut payload = *b"abcd";
        let tag = cipher.seal(5, &header, &mut payload).unwrap();
        let mut copy = payload;
        assert!(!cipher.open(6, &header, &mut copy, &tag));
        let mut copy = payload;
        copy[0] ^= 1;
        assert!(!cipher.open(5, &header, &mut copy, &tag));
        assert!(cipher.open(5, &header, &mut payload, &tag));
        assert_eq!(&payload, b"abcd");
    }

    #[test]
    fn stripes_cover_and_keep_alignment() {
        for (len, count) in [(0, 3), (7, 2), (8000, 3), (1 << 20, 4)] {
            let mut at = 0;
            for i in 0..count {
                let (a, b) = stripe(len, count, i);
                assert_eq!(a, at);
                assert!(a % 8 == 0);
                at = b;
            }
            assert_eq!(at, len);
        }
    }
}
