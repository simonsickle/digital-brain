use super::super::index::keywords;
use super::{
    Article, HEADER, Key, MAGIC, MAX_DOCUMENTS, MAX_FILE, MAX_INPUT, MAX_POSTINGS, MAX_TERM_BYTES,
    MAX_TERMS, OFFSET_BITS, SEED, Source, Stats, fingerprint,
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{BufRead, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

/// A posting is one variable-length integer. Six bits are reserved for
/// saturated title and body counts. Documents use positive, one-based gaps.
#[derive(Default)]
struct List {
    bytes: Vec<u8>,
    last: u32,
    gap: u32,
    count: u32,
    title: u32,
    body: u32,
}
impl List {
    fn add(&mut self, doc: u32, in_title: bool) -> bool {
        let fresh = doc != self.last;
        if fresh {
            if self.last != 0 {
                self.flush();
            }
            self.count += 1;
            self.gap = doc - self.last;
            self.last = doc;
            self.title = 0;
            self.body = 0;
        }
        if in_title {
            self.title += 1
        } else {
            self.body += 1
        }
        fresh
    }
    fn flush(&mut self) {
        let mut code = (self.gap << 6) | (self.title.min(3) << 4) | self.body.min(15);
        while code >= 128 {
            self.bytes.push(code as u8 | 128);
            code >>= 7;
        }
        self.bytes.push(code as u8);
    }
}

fn normalize(article: &mut Article) -> bool {
    let mut shorter = false;
    for s in [&mut article.title, &mut article.id, &mut article.text] {
        if s.chars().any(char::is_control) {
            *s = s.replace(char::is_control, " ");
        }
    }
    if article.title.trim().is_empty() {
        article.title = article.id.clone();
    }
    if let Some((i, _)) = article.title.char_indices().nth(512) {
        article.title.truncate(i);
        shorter = true;
    }
    if article.text.len() > 32768 {
        article
            .text
            .truncate(article.text.floor_char_boundary(32768));
        shorter = true;
    }
    shorter
}

fn collect(mut input: impl BufRead, file: &mut File, source: Source) -> Result<Stats> {
    let mut output = BufWriter::with_capacity(1024 * 1024, file);
    output.write_all(&[0; HEADER])?;
    let mut lists: HashMap<String, List> = HashMap::new();
    let mut offsets = Vec::new();
    let mut titles = Vec::new();
    let mut stats = Stats {
        source,
        entries: 0,
        terms: 0,
        postings: 0,
        words: 0,
        fingerprint: SEED,
        shortened: 0,
        bytes: 0,
    };
    let mut line = Vec::new();
    let mut raw = Vec::new();
    let mut at = HEADER as u64;
    let mut line_number = 0;
    loop {
        line.clear();
        let n = input
            .by_ref()
            .take((MAX_INPUT + 1) as u64)
            .read_until(b'\n', &mut line)?;
        if n == 0 {
            break;
        }
        line_number += 1;
        let number = stats.entries + 1;
        ensure!(
            n <= MAX_INPUT && line_number <= MAX_DOCUMENTS,
            "input limit exceeded at record {line_number}"
        );
        let mut doc: Article = serde_json::from_slice(&line)
            .with_context(|| format!("invalid JSON at record {line_number}"))?;
        // The BEIR archive contains one non-entity, a truncated timestamp
        // with "#" for both id and title. It cannot be cited as an article.
        if source == Source::Dbpedia && doc.id == "#" && doc.title == "#" {
            continue;
        }
        if source == Source::Dbpedia && normalize(&mut doc) {
            stats.shortened += 1;
        }
        doc.validate(source)
            .with_context(|| format!("invalid record {line_number}"))?;
        raw.clear();
        serde_json::to_writer(&mut raw, &doc)?;
        ensure!(
            raw.len() <= MAX_INPUT && at + raw.len() as u64 <= MAX_FILE,
            "library too large"
        );
        output.write_all(&raw)?;
        stats.fingerprint = fingerprint(&raw, stats.fingerprint);
        titles.push(super::titles::key(&doc.title) | stats.entries);
        let mut length = 0;
        for (in_title, text) in [(true, &doc.title), (false, &doc.text)] {
            for term in keywords(text) {
                ensure!(term.len() <= MAX_TERM_BYTES, "term too long");
                let fresh = lists.entry(term).or_default().add(number as u32, in_title);
                stats.postings += u64::from(fresh);
                length += 1;
            }
        }
        ensure!(
            length <= 65535 && lists.len() as u64 <= MAX_TERMS && stats.postings <= MAX_POSTINGS,
            "index limit exceeded at record {number}"
        );
        stats.words += length;
        offsets.push((at << OFFSET_BITS) | length);
        at += raw.len() as u64;
        stats.entries = number;
    }
    ensure!(!lists.is_empty(), "no searchable terms");
    let records_end = at;
    offsets.push(at << OFFSET_BITS);
    stats.terms = lists.len() as u64;
    let mut terms = lists
        .into_iter()
        .map(|(term, list)| (fingerprint(term.as_bytes(), SEED), term, list))
        .collect::<Vec<_>>();
    terms.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut keys = Vec::with_capacity(terms.len());
    for (hash, term, mut list) in terms {
        keys.push(Key { hash, position: at });
        list.flush();
        output.write_all(&(term.len() as u16).to_le_bytes())?;
        output.write_all(term.as_bytes())?;
        output.write_all(&list.count.to_le_bytes())?;
        output.write_all(&list.bytes)?;
        at += 6 + (term.len() + list.bytes.len()) as u64;
    }
    let lists_end = at;
    stats.bytes = at + (offsets.len() + titles.len()) as u64 * 8 + keys.len() as u64 * 16;
    ensure!(stats.bytes <= MAX_FILE, "library too large");
    for word in offsets {
        output.write_all(&word.to_le_bytes())?;
    }
    for key in keys {
        output.write_all(&key.hash.to_le_bytes())?;
        output.write_all(&key.position.to_le_bytes())?;
    }
    titles.sort_unstable();
    for title in titles {
        output.write_all(&title.to_le_bytes())?;
    }
    output.seek(SeekFrom::Start(0))?;
    output.write_all(MAGIC)?;
    for word in [
        u64::from(source == Source::Dbpedia),
        stats.entries,
        stats.terms,
        stats.postings,
        stats.words,
        stats.fingerprint,
        stats.shortened,
        records_end,
        lists_end,
        stats.bytes,
    ] {
        output.write_all(&word.to_le_bytes())?;
    }
    output.flush()?;
    output.get_ref().sync_all()?;
    Ok(stats)
}

pub(super) fn write(input: impl BufRead, path: &Path, source: Source) -> Result<Stats> {
    ensure!(!path.try_exists()?, "output already exists");
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".{}.building", std::process::id()));
    let mut create = OpenOptions::new();
    create.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        create.mode(0o600);
    }
    let mut file = create.open(&name)?;
    let result = collect(input, &mut file, source).and_then(|stats| {
        drop(file);
        fs::hard_link(&name, path)
            .context("installing the index without replacing an existing file")?;
        Ok(stats)
    });
    fs::remove_file(&name)?;
    result
}
