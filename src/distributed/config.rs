use std::env::var;
use std::net::{SocketAddr, ToSocketAddrs};
use std::time::Duration;

use super::error::{CollectiveFault, ConfigField, DistributedError, DistributedResult, EnvFault};

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);
const DEFAULT_STREAMS: usize = 4;
/// Most processes a group may span.
pub(super) const MAX_PROCESSES: usize = 1 << 16;
/// Most TCP streams per connection.
pub(super) const MAX_STREAMS: usize = 16;

const MASTER: &str = "CETANA_MASTER_ADDR";
const RANK: &str = "CETANA_RANK";
const WORLD: &str = "CETANA_WORLD_SIZE";
const TOKEN: &str = "CETANA_JOIN_TOKEN";

/// How one process joins a group of processes, one per host. Every process brings its local
/// devices to [`Group::join`](super::Group::join); the ranks of the group are those devices,
/// numbered process by process.
#[derive(Debug, Clone)]
pub struct Config {
    /// Address process 0 listens on and every other process dials.
    pub master: SocketAddr,
    /// This process's index, below `processes`.
    pub rank: usize,
    pub processes: usize,
    /// Shared secret every process must hold; joining proves it without sending it.
    pub token: [u8; 32],
    /// Bound on joining, on opening a connection and on every wait for a peer.
    pub timeout: Duration,
    /// TCP streams per connection, 1 to 16; large messages are striped over them.
    pub streams: usize,
    /// Seal every frame with AES-256-GCM under a per-connection key. Turning it off sends
    /// tensors in the clear with no integrity check; only for networks nobody else reaches.
    pub seal: bool,
}

impl Config {
    /// A config with a 120 s timeout, 4 streams and sealed frames.
    pub fn new(master: SocketAddr, rank: usize, processes: usize, token: [u8; 32]) -> Config {
        Config {
            master,
            rank,
            processes,
            token,
            timeout: DEFAULT_TIMEOUT,
            streams: DEFAULT_STREAMS,
            seal: true,
        }
    }

    /// [`new`](Self::new) from the launcher's environment: `CETANA_MASTER_ADDR` (host:port),
    /// `CETANA_RANK` and `CETANA_WORLD_SIZE` (counted in processes) and `CETANA_JOIN_TOKEN`
    /// (64 hex digits). Nothing else is read from the environment.
    pub fn from_env() -> DistributedResult<Config> {
        let master = resolve(&env_value(MASTER)?)?;
        let rank = env_number(RANK)?;
        let processes = env_number(WORLD)?;
        let token = parse_token(&env_value(TOKEN)?).ok_or(DistributedError::Env {
            name: TOKEN,
            fault: EnvFault::Malformed,
        })?;
        let config = Config::new(master, rank, processes, token);
        config.validate()?;
        Ok(config)
    }

    pub(super) fn validate(&self) -> DistributedResult<()> {
        let bad = |field| Err(CollectiveFault::BadConfig { field }.into());
        if self.processes == 0 || self.processes > MAX_PROCESSES {
            return bad(ConfigField::Processes);
        }
        if self.rank >= self.processes {
            return bad(ConfigField::Rank);
        }
        if self.streams == 0 || self.streams > MAX_STREAMS {
            return bad(ConfigField::Streams);
        }
        Ok(())
    }
}

fn env_value(name: &'static str) -> DistributedResult<String> {
    var(name).map_err(|_| DistributedError::Env {
        name,
        fault: EnvFault::Missing,
    })
}

fn env_number(name: &'static str) -> DistributedResult<usize> {
    env_value(name)?
        .trim()
        .parse()
        .map_err(|_| DistributedError::Env {
            name,
            fault: EnvFault::Malformed,
        })
}

fn resolve(text: &str) -> DistributedResult<SocketAddr> {
    let malformed = DistributedError::Env {
        name: MASTER,
        fault: EnvFault::Malformed,
    };
    if let Ok(addr) = text.trim().parse::<SocketAddr>() {
        return Ok(addr);
    }
    text.trim()
        .to_socket_addrs()
        .ok()
        .and_then(|mut addrs| addrs.next())
        .ok_or(malformed)
}

/// 64 hex digits as 32 bytes.
pub(super) fn parse_token(text: &str) -> Option<[u8; 32]> {
    let text = text.trim().as_bytes();
    if text.len() != 64 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    };
    let mut out = [0u8; 32];
    for (slot, pair) in out.iter_mut().zip(text.chunks_exact(2)) {
        *slot = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_parses_hex_only() {
        let hex = "0123456789abcdefABCDEF0123456789abcdef0123456789abcdef0123456789";
        assert_eq!(parse_token(hex).map(|t| t[0]), Some(0x01));
        assert!(parse_token(&hex[1..]).is_none());
        assert!(parse_token(&hex.replace('a', "g")).is_none());
    }
}
