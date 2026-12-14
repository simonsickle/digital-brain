use brain::research::{
    index::{Index, Scoring},
    library::{Article, Library, Source},
};
use std::{
    fs,
    io::Write,
    path::PathBuf,
    process::{Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static SEQUENCE: AtomicU32 = AtomicU32::new(0);
        let p = std::env::temp_dir().join(format!(
            "brain-library-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> PathBuf {
        self.0.join("reference.idx")
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
const SIMPLE: &str = r#"{"title":"Kepler","text":"A planet is visible in the small telescope.","extra":"never indexed"}
{"title":"Observatory log","text":"The telescope was built in Marseille in 1924."}
{"title":"Marseille","text":"The port opened a new building."}"#;

#[test]
fn rankings_and_coverage_match_the_in_memory_index_for_unsaturated_counts() {
    let dir = Temp::new();
    let mut memory = Index::default();
    let mut lines = String::new();
    for i in 0..650 {
        let mut doc: Article = serde_json::from_str(SIMPLE.lines().nth(i % 3).unwrap()).unwrap();
        doc.id = i.to_string();
        if i == 0 || i == 1 || i == 633 {
            doc.text.push_str(" A rare sight 三角洲.")
        }
        assert_eq!(memory.add(&doc.title, &doc.text), i);
        lines.push_str(&serde_json::to_string(&doc).unwrap());
        lines.push('\n');
    }
    let stats = Library::build(lines.as_bytes(), &dir.path(), Source::Local).unwrap();
    let l = Library::open(&dir.path()).unwrap();
    assert_eq!(l.stats(), &stats);
    assert_eq!(stats.entries, 650);
    for q in [
        "where was the telescope made?",
        "三角洲",
        "telescope Marseille planet",
        "rare sight telescope 1924",
        "absent",
        "the",
        "rare rare",
        "building port",
        "",
    ] {
        for method in [Scoring::Overlap, Scoring::Bm25] {
            for k in [0, 1, 5, 100] {
                let expected = memory.search(q, method, k);
                let actual = l.rank(q, k, method).unwrap();
                assert_eq!(actual.len(), expected.len());
                for (got, want) in actual.iter().zip(expected) {
                    assert_eq!(got.article.id, want.index.to_string(), "{q}");
                    assert_eq!(got.matched, want.matched);
                    assert!((got.score - want.score).abs() < 1e-12);
                    assert!((got.coverage - want.coverage).abs() < 1e-12);
                }
            }
        }
    }
    assert!(l.search("rare", 101).is_err());
    assert!(l.search(&"界".repeat(513), 2).is_err());
}

#[test]
fn a_failed_or_repeated_import_never_replaces_a_file_or_leaves_partial_articles() {
    let dir = Temp::new();
    for data in [
        "",
        "{}",
        "[]",
        r#"{"title":"a","text":"the"}"#,
        r#"{"title":"aa","text":""}"#,
        r#"{"title":"aa","text":"untrusted\u0000"}"#,
        r#"{"title":"alert\t","text":"hey"}"#,
        r#"{"title":"aa","text":"valid","id":"A","_id":"B"}"#,
        &format!("{SIMPLE}\nnot JSON"),
        &"a".repeat(131073),
    ] {
        assert!(Library::build(data.as_bytes(), &dir.path(), Source::Local).is_err());
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 0);
    }
    Library::build(SIMPLE.as_bytes(), &dir.path(), Source::Local).unwrap();
    let snapshot = fs::read(dir.path()).unwrap();
    assert!(Library::build(SIMPLE.as_bytes(), &dir.path(), Source::Dbpedia).is_err());
    assert_eq!(snapshot, fs::read(dir.path()).unwrap());
    let other = dir.0.join("second.idx");
    Library::build(SIMPLE.as_bytes(), &other, Source::Local).unwrap();
    assert_eq!(snapshot, fs::read(other).unwrap());
}

#[test]
fn malformed_directories_and_postings_fail_closed() {
    let dir = Temp::new();
    let path = dir.path();
    let source = br#"{"title":"Jade","text":"jade"}"#;
    Library::build(&source[..], &path, Source::Local).unwrap();
    let original = fs::read(&path).unwrap();
    for n in 0..original.len() {
        fs::write(&path, &original[..n]).unwrap();
        assert!(Library::open(&path).is_err());
    }
    let lists_end = u64::from_le_bytes(original[72..80].try_into().unwrap()) as usize;
    for location in [
        0,
        8,
        16,
        24,
        32,
        40,
        56,
        64,
        72,
        80,
        lists_end,
        lists_end + 8,
        original.len() - 16,
        original.len() - 8,
    ] {
        let mut damaged = original.clone();
        damaged[location..location + 8].fill(255);
        fs::write(&path, damaged).unwrap();
        assert!(Library::open(&path).is_err(), "{location}");
    }
    for value in [0, 64, 129, 255] {
        let mut damaged = original.clone();
        damaged[lists_end - 1] = value;
        fs::write(&path, damaged).unwrap();
        assert!(Library::open(&path).unwrap().search("jade", 1).is_err());
    }
    // Simulate a dictionary collision. A correct hash alone cannot match.
    let mut damaged = original;
    damaged[lists_end - 9] = b'x';
    fs::write(&path, damaged).unwrap();
    assert!(
        Library::open(&path)
            .unwrap()
            .search("jade", 1)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn dbpedia_skips_the_timestamp_placeholder_and_keeps_actual_ids() {
    let dir = Temp::new();
    let data = format!(
        "{}\n{}\n{}",
        serde_json::json!({"_id":"#","title":"#","text":"timestamp"}),
        serde_json::json!({"_id":"<dbpedia:City>","title":"The city","text":"Marseille\nFrance"}),
        serde_json::json!({"_id":"<dbpedia:District>","title":"B".repeat(1000),"text":"District"})
    );
    let stats = Library::build(data.as_bytes(), &dir.path(), Source::Dbpedia).unwrap();
    assert_eq!((stats.entries, stats.shortened), (2, 1));
    let l = Library::open(&dir.path()).unwrap();
    assert!(l.search("timestamp", 1).unwrap().is_empty());
    let v = l.search("France", 1).unwrap();
    assert_eq!(v[0].article.id, "<dbpedia:City>");
    assert_eq!(v[0].article.text, "Marseille France");
    assert!(Library::build(SIMPLE.as_bytes(), &dir.0.join("bad.idx"), Source::Dbpedia).is_err());
}

#[test]
fn repeated_queries_from_different_workers_do_not_share_file_positions() {
    let dir = Temp::new();
    Library::build(SIMPLE.as_bytes(), &dir.path(), Source::Local).unwrap();
    let shared = Arc::new(Library::open(&dir.path()).unwrap());
    std::thread::scope(|s| {
        for (q, title) in [
            ("Kepler", "Kepler"),
            ("1924", "Observatory log"),
            ("port", "Marseille"),
        ] {
            let l = shared.clone();
            s.spawn(move || {
                for _ in 0..50 {
                    let hits = l.search(q, 1).unwrap();
                    assert_eq!(hits[0].article.title, title);
                    assert!(l.search("never", 1).unwrap().is_empty());
                }
            });
        }
    });
}

#[test]
fn command_line_imports_json_lines_and_returns_ranked_articles() {
    let dir = Temp::new();
    let cli = env!("CARGO_BIN_EXE_brain");
    let mut build = Command::new(cli)
        .arg("index")
        .arg(dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    build
        .stdin
        .take()
        .unwrap()
        .write_all(SIMPLE.as_bytes())
        .unwrap();
    let out = build.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&out.stdout).unwrap()["entries"],
        3
    );
    let find = Command::new(cli)
        .arg("find")
        .arg(dir.path())
        .args(["telescope 1924", "--limit", "1"])
        .output()
        .unwrap();
    assert!(find.status.success());
    let hits: serde_json::Value = serde_json::from_slice(&find.stdout).unwrap();
    assert_eq!(hits.as_array().unwrap().len(), 1);
    assert_eq!(hits[0]["article"]["title"], "Observatory log");
    let find = Command::new(cli)
        .arg("find")
        .arg(dir.path())
        .args(["Observatory log", "--title"])
        .output()
        .unwrap();
    assert!(find.status.success());
    let hits: serde_json::Value = serde_json::from_slice(&find.stdout).unwrap();
    assert_eq!(hits[0]["title"], "Observatory log");
}

#[test]
fn print_a_direct_definition_and_handle_an_early_pipe_close() {
    let dir = Temp::new();
    let text = "Luna is the capital of Faro. The city has a river.";
    let mut data = String::new();
    for i in 0..12 {
        let passage = if i == 0 {
            text.into()
        } else {
            format!("Faro is a place. {}", "history ".repeat(3500))
        };
        let record = serde_json::json!({"title":if i==0{"Luna".to_string()}else{format!("Faro {i}")},"text":passage});
        data.push_str(&format!("{record}\n"));
    }
    Library::build(data.as_bytes(), &dir.path(), Source::Local).unwrap();
    let find = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_brain"));
        cmd.arg("find").arg(dir.path());
        cmd
    };
    let out = find()
        .args(["--definition", "What is the capital of Faro?"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["definitions"][0]["answer"], "Luna");
    assert_eq!(
        value["definitions"][0]["statement"],
        "Luna is the capital of Faro"
    );
    let mut child = find()
        .args(["--limit", "12", "Faro"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn a_mention_or_partial_name_does_not_count_as_the_requested_title() {
    let dir = Temp::new();
    let data = r#"{"id":"film","title":"Ether (film)","text":"A fictional movie."}
{"id":"album","title":"Ether (album)","text":"A fictional album."}
{"id":"paper","title":"How to find ether","text":"Ether Ether Ether"}
{"id":"material","title":"Ether","text":"An organic compound."}
{"id":"name","title":"Ánh Lê-Trần","text":"An artist."}
{"id":"name2","title":"Ánh Lê-Trần","text":"A writer."}
{"id":"language","title":"C++","text":"A programming language."}"#;
    Library::build(data.as_bytes(), &dir.path(), Source::Local).unwrap();
    let l = Library::open(&dir.path()).unwrap();
    let ids = |name: &str, limit: usize| {
        l.titles(name, limit)
            .unwrap()
            .into_iter()
            .map(|d| d.id)
            .collect::<Vec<_>>()
    };
    assert_eq!(ids("ETHER", 4), ["material", "film", "album"]);
    assert_eq!(ids("ether (ALBUM)", 4), ["album"]);
    assert_eq!(ids("ether", 1), ["material"]);
    assert_eq!(ids("ANH Le Tran", 3), ["name", "name2"]);
    assert_eq!(ids("C++", 1), ["language"]);
    assert!(ids("C", 1).is_empty());
    assert!(ids("ether (book)", 2).is_empty());
    assert!(ids("Ether", 0).is_empty());
    assert!(l.titles("Ether", 101).is_err());
}

#[test]
fn a_title_hash_cannot_override_the_full_name_comparison() {
    let a = Temp::new();
    let b = Temp::new();
    for (file, name) in [(&a, "Alpha"), (&b, "Bravo")] {
        let data = serde_json::json!({"title":name,"text":"Otherwise identical."}).to_string();
        Library::build(data.as_bytes(), &file.path(), Source::Local).unwrap();
    }
    let mut corrupted = fs::read(a.path()).unwrap();
    let clean = fs::read(b.path()).unwrap();
    let start = corrupted.len() - 8;
    corrupted[start..].copy_from_slice(&clean[start..]);
    fs::write(a.path(), corrupted).unwrap();
    let l = Library::open(&a.path()).unwrap();
    assert!(l.titles("Bravo", 1).unwrap().is_empty());
    assert_eq!(l.search("identical", 1).unwrap()[0].article.title, "Alpha");
}
