//! Paired comparison of two prompts. Preserve incomplete responses and
//! refusals in the denominator. A lexical miss may be a paraphrase.
use super::{
    population::{Profile, Trial},
    stats::validate,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeSet;

fn matched(t: &Trial) -> bool {
    t.reply_words.is_some() && !t.abstained && t.matched
}
fn summary(rows: &[&Trial]) -> Value {
    let mut invalid = 0;
    let mut abstentions = 0;
    let mut mentions = 0;
    let mut exact = 0;
    let mut words = 0;
    let mut unmatched = 0;
    let mut unmatched_words = 0;
    let mut long_misses = 0;
    for r in rows {
        let Some(n) = r.reply_words else {
            invalid += 1;
            continue;
        };
        words += n;
        if r.abstained {
            abstentions += 1;
        } else if matched(r) {
            mentions += 1;
            exact += usize::from(r.exact_alias);
        } else {
            unmatched += 1;
            unmatched_words += n;
            long_misses += usize::from(n >= 12);
        }
    }
    let rate = |x: usize, n: usize| (n > 0).then(|| x as f64 / n as f64);
    json!({
        "n":rows.len(), "invalid":invalid, "abstentions":abstentions,
        "matches":mentions,"exact_alias":exact,"unmatched":unmatched,
        "match_rate":rate(mentions,rows.len()), "match_given_answer":rate(mentions,mentions+unmatched),
        "mean_reply_words":rate(words,rows.len()-invalid),
        "mean_words_if_unmatched":rate(unmatched_words,unmatched),"unmatched_at_least_12_words":long_misses
    })
}

pub fn compare(detailed: &[Trial], direct: &[Trial]) -> Result<Value> {
    validate(detailed, &mut BTreeSet::new())?;
    validate(direct, &mut BTreeSet::new())?;
    ensure!(
        detailed.len() == direct.len()
            && direct[0].dataset == detailed[0].dataset
            && detailed[0].profile == Profile::Detailed
            && matches!(
                direct[0].profile,
                Profile::Direct | Profile::Quiz | Profile::Examples
            ),
        "expected paired detailed and short-answer trials"
    );
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut gained = 0;
    let mut lost = 0;
    for (x, y) in detailed.iter().zip(direct) {
        ensure!(
            (x.index, x.subject, x.echo) == (y.index, y.subject, y.echo),
            "unpaired trial {}",
            x.index
        );
        if x.echo {
            continue;
        }
        a.push(x);
        b.push(y);
        gained += usize::from(!matched(x) && matched(y));
        lost += usize::from(matched(x) && !matched(y));
    }
    ensure!(!a.is_empty(), "no cases after echo exclusion");
    let profile = serde_json::to_value(direct[0].profile)?;
    let name = profile.as_str().expect("profile names are strings");
    Ok(json!({
        "start":detailed[0].index, "pairs":detailed.len(), "echoes":detailed.len()-a.len(),
        "detailed":summary(&a), (name):summary(&b), (format!("only_{name}_matched")):gained,"only_detailed_matched":lost
    }))
}

#[test]
fn the_two_profiles_must_be_paired_and_declined_answers_stay_in_the_denominator() {
    let batch = |profile| {
        (0..5)
            .map(|i| Trial {
                dataset: super::population::Dataset::Popqa,
                index: i,
                subject: i as u64,
                profile,
                reply_words: Some(14),
                echo: i == 3,
                matched: i == 1,
                exact_alias: false,
                abstained: false,
                likelihood: None,
            })
            .collect::<Vec<_>>()
    };
    let mut a = batch(Profile::Detailed);
    let mut b = batch(Profile::Direct);
    b[0].matched = true;
    b[0].exact_alias = true;
    b[1].abstained = true;
    b[2].reply_words = None;
    let result = compare(&a, &b).unwrap();
    assert_eq!(result["only_detailed_matched"], 1);
    assert_eq!(result["only_direct_matched"], 1);
    assert_eq!(result["direct"]["unmatched_at_least_12_words"], 1);
    assert_eq!(result["direct"]["match_given_answer"], 0.5);
    assert_eq!(result["direct"]["match_rate"], 0.25);
    assert_eq!(result["direct"]["invalid"], 1);
    assert_eq!(result["direct"]["exact_alias"], 1);
    for row in &mut b {
        row.profile = Profile::Quiz;
    }
    let quiz = compare(&a, &b).unwrap();
    assert_eq!(quiz["quiz"], result["direct"]);
    assert_eq!(quiz["only_quiz_matched"], result["only_direct_matched"]);
    for row in &mut b {
        row.profile = Profile::Direct;
    }
    a[0].subject = 18;
    assert!(compare(&a, &b).is_err());
    a[0].subject = 0;
    b[2].profile = Profile::Detailed;
    assert!(compare(&a, &b).is_err());
}
