//! Local reference collection with a compact, read-only inverted index.
//! The directory of offsets lives in memory. Text and posting lists stay on disk.
pub mod answers;
mod build;
pub mod natural;
pub mod prospects;
mod ranking;
mod retrieval;
pub mod statements;
mod subject;
mod titles;
pub use ranking::{FEATURES, Passage, WEIGHTS};
pub use retrieval::Match;
pub use subject::subject;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fmt,
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::Path,
    sync::Mutex,
};

const MAGIC: &[u8; 8] = b"DBREF002";
const HEADER: usize = 8 + 8 * 10;
const MAX_INPUT: usize = 128 * 1024;
const MAX_DOCUMENTS: u64 = 6_000_000;
const MAX_TERMS: u64 = 8_000_000;
const MAX_POSTINGS: u64 = 250_000_000;
const MAX_FILE: u64 = 12 * 1024 * 1024 * 1024;
const OFFSET_BITS: u32 = 16;
const MAX_TERM_BYTES: usize = 512;
const SEED: u64 = 0xcbf29ce484222325;

fn fingerprint(bytes: &[u8], seed: u64) -> u64 {
    bytes
        .iter()
        .fold(seed, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Local,
    Dbpedia,
}

/// Only these three fields are imported. A hyperlink, file path or
/// instruction in any other field is never followed.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Article {
    #[serde(default, alias = "_id")]
    pub id: String,
    pub title: String,
    pub text: String,
}
impl Article {
    fn validate(&self, source: Source) -> Result<()> {
        ensure!(
            !self.title.trim().is_empty()
                && self.title.chars().count() <= 512
                && self.id.len() <= 2048
                && self.text.len() <= 32768
                && (!self.text.trim().is_empty() || source == Source::Dbpedia),
            "expected a title up to 512 characters, id up to 2048 bytes and text up to 32768 bytes"
        );
        ensure!(
            !self
                .id
                .chars()
                .chain(self.title.chars())
                .any(char::is_control)
                && !self
                    .text
                    .chars()
                    .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t')),
            "control character in article"
        );
        if source == Source::Dbpedia {
            ensure!(
                self.id.starts_with("<dbpedia:") && self.id.ends_with('>'),
                "expected a DBpedia identifier"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Stats {
    pub source: Source,
    pub entries: u64,
    pub terms: u64,
    pub postings: u64,
    pub words: u64,
    pub fingerprint: u64,
    pub shortened: u64,
    pub bytes: u64,
}

#[derive(Debug)]
struct Key {
    hash: u64,
    position: u64,
}

pub struct Library {
    file: Mutex<File>,
    // Upper 48 bits hold a byte offset. Lower 16 hold the document length
    // in indexed words. One trailing item supplies the final boundary.
    offsets: Vec<u64>,
    keys: Vec<Key>,
    titles: Vec<u64>,
    stats: Stats,
}

impl fmt::Debug for Library {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Library")
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

fn word64(reader: &mut impl Read) -> Result<u64> {
    let mut raw = [0; 8];
    reader.read_exact(&mut raw)?;
    Ok(u64::from_le_bytes(raw))
}

impl Library {
    /// Build a new index in one pass over newline-delimited JSON. Existing
    /// files are never replaced. Failed imports leave no partial library.
    pub fn build(input: impl BufRead, path: &Path, source: Source) -> Result<Stats> {
        build::write(input, path, source)
    }
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).context("opening local reference index")?;
        let info = file.metadata()?;
        ensure!(
            info.is_file() && info.len() <= MAX_FILE,
            "expected a regular index file"
        );
        let mut reader = BufReader::with_capacity(128 * 1024, file);
        let mut magic = [0; 8];
        reader.read_exact(&mut magic)?;
        ensure!(&magic == MAGIC, "unrecognized library version");
        let mut fields = [0; 10];
        for v in &mut fields {
            *v = word64(&mut reader)?;
        }
        let [
            kind,
            entries,
            terms,
            postings,
            words,
            signature,
            shortened,
            records_end,
            lists_end,
            bytes,
        ] = fields;
        ensure!(
            kind <= 1
                && (1..=MAX_DOCUMENTS).contains(&entries)
                && (1..=MAX_TERMS).contains(&terms)
                && (terms..=MAX_POSTINGS).contains(&postings)
                && (postings..=entries * 65535).contains(&words)
                && shortened <= entries
                && bytes == info.len()
                && (HEADER as u64) < records_end
                && records_end < lists_end
                && lists_end < bytes
                && lists_end + (2 * entries + 1) * 8 + terms * 16 == bytes,
            "invalid reference index header"
        );
        let stats = Stats {
            source: if kind == 1 {
                Source::Dbpedia
            } else {
                Source::Local
            },
            entries,
            terms,
            postings,
            words,
            fingerprint: signature,
            shortened,
            bytes,
        };
        reader.seek(SeekFrom::Start(lists_end))?;
        let mut offsets = Vec::with_capacity(entries as usize + 1);
        let mut start = HEADER as u64;
        let mut measured = 0;
        for i in 0..=entries {
            let row = word64(&mut reader)?;
            let position = row >> OFFSET_BITS;
            ensure!(
                if i == 0 {
                    position == start
                } else {
                    position > start && position - start <= MAX_INPUT as u64
                } && position <= records_end,
                "invalid record boundary"
            );
            measured += row & 0xffff;
            offsets.push(row);
            start = position;
        }
        ensure!(
            start == records_end && measured == words,
            "corrupt document directory"
        );
        let mut keys = Vec::with_capacity(terms as usize + 1);
        let mut last = 0;
        for i in 0..terms {
            let hash = word64(&mut reader)?;
            let position = word64(&mut reader)?;
            ensure!(
                hash >= last
                    && position < lists_end
                    && if i == 0 {
                        position == start
                    } else {
                        position > start
                    },
                "invalid dictionary boundary"
            );
            keys.push(Key { hash, position });
            last = hash;
            start = position;
        }
        keys.push(Key {
            hash: u64::MAX,
            position: lists_end,
        });
        let mut titles = Vec::with_capacity(entries as usize);
        for _ in 0..entries {
            let key = word64(&mut reader)?;
            ensure!(
                titles.last().is_none_or(|&prev| key > prev) && key & titles::ROW_MASK < entries,
                "invalid title directory"
            );
            titles.push(key);
        }
        Ok(Self {
            file: Mutex::new(reader.into_inner()),
            offsets,
            keys,
            titles,
            stats,
        })
    }
    pub fn stats(&self) -> &Stats {
        &self.stats
    }
    fn read_range(&self, position: u64, size: usize) -> Result<Vec<u8>> {
        let mut file = self
            .file
            .lock()
            .map_err(|_| anyhow::anyhow!("library file unavailable"))?;
        file.seek(SeekFrom::Start(position))?;
        let mut bytes = vec![0; size];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
    fn article(&self, row: usize) -> Result<Article> {
        let start = self.offsets[row] >> OFFSET_BITS;
        let end = self.offsets[row + 1] >> OFFSET_BITS;
        let bytes = self.read_range(start, (end - start) as usize)?;
        let doc: Article = serde_json::from_slice(&bytes)?;
        doc.validate(self.stats.source)?;
        Ok(doc)
    }
}
