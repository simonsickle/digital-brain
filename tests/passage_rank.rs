use brain::research::library::{Library, Source, subject};
use std::{fs, path::Path, process::Command};

fn with_library(data: &str, source: Source, check: impl FnOnce(&Path, Library)) {
    let name = std::thread::current().name().unwrap().to_owned();
    let path = std::env::temp_dir().join(format!("rank-{}-{}.idx", std::process::id(), name));
    Library::build(data.as_bytes(), &path, source).unwrap();
    check(&path, Library::open(&path).unwrap());
    fs::remove_file(path).unwrap();
}

#[test]
fn name_and_word_matches_merge_without_erasing_distinct_articles() {
    let data = r#"{"id":"one","title":"Lamp","text":"An electrical device."}
{"id":"one","title":"Lamp (film)","text":"A film directed by Kate."}
{"id":"two","title":"Workshop","text":"Repair a lamp on a bench."}"#;
    with_library(data, Source::Local, |path, library| {
        let q = "Who directed Lamp?";
        let pool = library.pool(q).unwrap();
        assert_eq!(pool.len(), 3);
        assert_eq!(pool.iter().filter(|x| x.name_rank != 0).count(), 2);
        assert!(
            pool.iter()
                .all(|v| v.word_rank != 0 && v.features.iter().all(|x| x.is_finite()))
        );
        assert!(!library.calibrated_ranking());
        let sorted = library.passages(q, 2).unwrap();
        assert_eq!(sorted.len(), 2);
        assert!(sorted[0].score >= sorted[1].score);
        let out = Command::new(env!("CARGO_BIN_EXE_brain"))
            .arg("find")
            .arg(path)
            .args([q, "--question", "--limit", "2"])
            .output()
            .unwrap();
        assert!(out.status.success());
        let got: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(got, serde_json::to_value(sorted).unwrap());
        assert!(got[0].get("features").is_none());
    });
}

#[test]
fn a_source_label_alone_never_selects_measured_weights() {
    let data = r#"{"_id":"<dbpedia:Example>","title":"Example","text":"Example example."}"#;
    with_library(data, Source::Dbpedia, |_, library| {
        assert!(!library.calibrated_ranking());
        let hit = library.passages("Who wrote Example?", 1).unwrap();
        assert_eq!(hit[0].score, 1.8);
        assert!(library.passages("the", 3).unwrap().is_empty());
        assert!(library.passages("test", 101).is_err());
    });
}

#[test]
fn arbitrary_unicode_questions_cannot_break_subject_boundaries() {
    for part in [
        "",
        "İ",
        "  ",
        "é",
        "the",
        " the of x",
        "雪の丘",
        "👇",
        "a's house",
        "ወ",
        " “ó” ",
    ] {
        for pattern in [
            "What is ",
            "Where was ",
            "In which city was ",
            "Who is the ",
            "Who is the author of ",
        ] {
            for end in [
                "?",
                " born?",
                " of A?",
                " for ?",
                "’s occupation?",
                " -",
                ".",
            ] {
                let q = format!("{pattern}{part}{end}");
                if let Some(name) = subject(&q) {
                    assert!(!name.is_empty() && q.contains(name));
                }
            }
        }
    }
}

#[test]
#[ignore = "requires scripts/library.sh"]
fn installed_dbpedia_prefers_an_article_about_the_requested_topic() {
    let path = Path::new(".local/references/dbpedia.idx");
    let library = Library::open(path).unwrap();
    assert!(library.calibrated_ranking());
    for (q, expected) in [
        ("Where was Marie Curie born?", "Marie Curie"),
        (
            "Who was the screenwriter for Mahjong?",
            "Mahjong (1996 film)",
        ),
        ("Who is the author of Persuasion?", "Persuasion (novel)"),
    ] {
        let hits = library.passages(q, 3).unwrap();
        assert!(hits.iter().any(|h| h.article.title == expected), "{q}");
        assert!(hits.iter().all(|h| (0.0..=1.0).contains(&h.score)));
        for pair in hits.windows(2) {
            assert!(pair[0].score >= pair[1].score);
        }
    }
}
