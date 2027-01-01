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

#[test]
fn being_asked_again_and_again_does_not_bury_the_answer() {
    use brain::{Brain, Stage, Stimulus, cortex::Reflex};
    let fact = "Marta repaired the brass clock in the library";
    let questions = [
        "Who repaired the brass clock?",
        "What did Marta repair in the library?",
        "Where is the brass clock Marta repaired?",
        "Did Marta repair the clock in the library?",
        "Was the brass clock in the library repaired?",
    ];
    let mut b = Brain::default();
    let mut ask = |text: &str| {
        let turn = b.perceive(Stimulus::parse(text), &Reflex).unwrap();
        b.advance(1440);
        while b.body.stage != Stage::Awake {
            b.advance(15);
        }
        turn.context.unwrap().recalled
    };
    ask(fact);
    for day in 0..12 {
        let question = questions[day % questions.len()];
        let recalled = ask(question);
        assert_eq!(
            recalled.first().map(String::as_str),
            Some(fact),
            "day {day}"
        );
    }
    // The questions are still there for someone who wants to know about them.
    let recalled = ask("What did I ask about the brass clock?");
    assert!(
        recalled.first().is_some_and(|r| r.ends_with('?')),
        "{recalled:?}"
    );
    let recalled = b.memory.recall("brass clock library", 0., 3);
    assert_eq!(recalled.len(), 3);
}

#[test]
fn a_fact_told_along_with_a_question_is_still_a_fact() {
    let holding = |texts: &[&str]| -> Memory {
        serde_json::from_value(json!({
            "working": [], "episodic": [], "compactions": 0, "replays": 0,
            "last_replay": [], "evicted": 0,
            "long_term": texts.iter().map(|text| json!({
                "gist": text, "strength": 0.5, "valence": 0., "minute": 9, "count": 1
            })).collect::<Vec<_>>(),
        }))
        .unwrap()
    };
    for (told, question) in [
        (
            "The dentist appointment is on Friday at nine. Can you remember that?",
            "When is the dentist appointment on Friday?",
        ),
        (
            "The spare key is under the green pot on Friday, okay?",
            "Where is the spare key on Friday?",
        ),
        (
            "Did you know the brass clock stops every Friday?",
            "Which clock stops every Friday?",
        ),
        (
            "Can you remember that Will feeds the parrot on Friday?",
            "Who feeds the parrot on Friday?",
        ),
        (
            "Is it late? Marta locks the harbour gate on Friday, right?",
            "Who locks the harbour gate on Friday?",
        ),
    ] {
        let m = holding(&[question, told, "Friday was sunny"]);
        assert_eq!(m.recall(question, 0., 1), [told]);
    }
    // These tell nothing, however they are put.
    for asked in [
        "Where is the spare key on Friday?",
        "Isn't the spare key here on Friday?",
        "What's the spare key for? Who has the spare key on Friday?",
    ] {
        let m = holding(&[asked, "The key turned up on Friday"]);
        let first = &m.recall("Where was the spare key on Friday?", 0., 1)[0];
        assert_eq!(first, "The key turned up on Friday", "{asked}");
    }
}
