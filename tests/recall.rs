//! Recall against a direct ranking that compares every stored word.
use brain::{Memory, clip, terms};
use serde_json::json;
use std::collections::BTreeSet;

type Row = (f64, u64, String);

fn direct(rows: &[(String, f64, f64, u64)], query: &str, mood: f64, limit: usize) -> Vec<String> {
    let keys = terms(query);
    let mut found: Vec<Row> = rows
        .iter()
        .filter_map(|(text, strength, valence, minute)| {
            let n = keys.intersection(&terms(text)).count();
            (n > 0).then(|| {
                let rank = n as f64 + 0.42 * strength + 0.16 * mood * valence;
                (rank, *minute, text.chars().take(200).collect())
            })
        })
        .collect();
    found.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
    let mut seen = BTreeSet::new();
    found.retain(|r| seen.insert(r.2.clone()));
    found.into_iter().take(limit).map(|r| r.2).collect()
}

#[test]
fn recall_matches_a_direct_comparison_of_every_word() {
    // More distinct words than any 64-bit summary of a text can separate.
    let word = |i: usize| match i % 5 {
        0 => format!("lantern{i}"),
        1 => format!("Éclair{i}"),
        2 => format!("東京{i}"),
        _ => format!("w{i}"),
    };
    let mut rows = vec![];
    for i in 0..120_usize {
        let n = 1 + i % 60;
        let mut text = (0..n)
            .map(|j| word((i * 7 + j * 13) % 211))
            .collect::<Vec<_>>()
            .join(" ");
        // Several memories differ only after the part that recall returns.
        if i % 10 == 0 {
            text = format!("{} tail{i} {}", "ü ".repeat(110), word(i % 30));
        }
        let x = (i * 37 % 100) as f64 / 100.;
        rows.push((text, x, 1. - 2. * x, (i / 3) as u64));
    }
    let (long, recent) = rows.split_at(80);
    let memory: Memory = serde_json::from_value(json!({
        "working": [], "compactions": 0, "replays": 0, "last_replay": [], "evicted": 0,
        "long_term": long.iter().map(|(text, x, v, t)| json!({
            "gist": text, "strength": x, "valence": v, "minute": t, "count": 1
        })).collect::<Vec<_>>(),
        "episodic": recent.iter().map(|(text, x, v, t)| json!({
            "text": text, "reply": "", "salience": x, "valence": v, "minute": t
        })).collect::<Vec<_>>(),
    }))
    .unwrap();
    // Recall weighs each memory by what is left of it at the newest minute.
    for (i, (_, x, _, minute)) in rows.iter_mut().enumerate() {
        let salience = if i < 80 { 0. } else { *x };
        let age = (39 - *minute).max(1) as f64;
        *x = age.powf(-0.167 * (1. - 0.15 * salience));
    }
    let mut hits = 0;
    for i in 0..211 {
        let query = format!(
            "{} and {}, {}",
            word(i),
            word(i * 3 % 250),
            word(i * 11 % 97)
        );
        for limit in [1, 3, 200] {
            let expected = direct(&rows, &query, -0.4, limit);
            assert_eq!(memory.recall(&query, -0.4, limit), expected, "{query}");
            hits += expected.len();
        }
    }
    assert!(hits > 1000);
    assert!(memory.recall("absent words only", 0., 5).is_empty());
}

#[test]
fn clipping_counts_characters_not_bytes() {
    for text in [
        "",
        "a",
        "abc",
        "éclair",
        "東京タワー",
        "e\u{301}\u{301}x",
        "𝔘🦀z",
    ] {
        for n in 0..=text.chars().count() + 1 {
            assert_eq!(clip(text, n), text.chars().take(n).collect::<String>());
        }
    }
}
