//! Replay an independent second opinion, using only the fast model to
//! decide which questions justify the extra work. No online labels.
use super::{
    population::{Profile, Trial},
    stats,
};
use anyhow::{Result, ensure};
use brain::confidence::{
    Adjustment,
    review::{prefer_second, worth_second},
};
use serde_json::{Value, json};
use std::collections::BTreeSet;

#[derive(Clone, Copy)]
struct Answer {
    hit: bool,
    p: Option<f64>,
}
impl Answer {
    fn from(r: &Trial) -> Self {
        let p = r
            .likelihood
            .filter(|_| !r.abstained)
            .and_then(|l| match r.profile {
                Profile::Fast => l.fast_score(Adjustment::default()),
                Profile::Quiz => l.quiz_score(Adjustment::default()),
                _ => None,
            });
        Self { hit: r.matched, p }
    }
}
struct Pair {
    index: usize,
    first: Answer,
    second: Answer,
}

impl Pair {
    fn replacement(&self) -> Option<Answer> {
        prefer_second(self.first.p?, self.second.p?).then_some(self.second)
    }
}

/// Variation solely from allocating the same number of calls differently.
/// The replies remain fixed. For n measured guesses and k checks, the
/// variance of the total gain is k * (n-k) times the variance of the mean.
fn random_budget(pairs: &[Pair], budget: usize) -> Value {
    let changes = pairs
        .iter()
        .filter(|r| r.first.p.is_some())
        .map(|r| {
            let after = r.replacement().unwrap_or(r.first);
            f64::from(after.hit) - f64::from(r.first.hit)
        })
        .collect::<Vec<_>>();
    let n = changes.len();
    let k = budget as f64;
    let gain = k * changes.iter().sum::<f64>() / n.max(1) as f64;
    let variance = k * (n - budget) as f64 * stats::variance_of_mean(&changes).unwrap_or(0.);
    let before = pairs.iter().filter(|r| r.first.hit).count() as f64;
    json!({"eligible":n, "checks":budget, "expected_gain":gain,
        "expected_matches":before + gain, "standard_deviation":variance.sqrt()})
}

// A deterministic permutation using the finalizer from SplitMix64. Its
// only input is the collection index. This baseline is blind to labels.
fn priority(index: usize) -> u64 {
    let mut z = (index as u64).wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn summary(pairs: &[Pair], check: impl Fn(&Pair) -> bool) -> Value {
    let (mut checks, mut rated_checks, mut adopted, mut adopted_matches) = (0, 0, 0, 0);
    let (mut gained, mut lost, mut hits, mut likely, mut likely_hits) = (0, 0, 0, 0, 0);
    let (mut changes, mut brier, mut scores) = (vec![], vec![], vec![]);
    let (mut rated_hits, mut checks_correct) = (0, 0);
    for pair in pairs {
        let mut pick = pair.first;
        if check(pair) {
            checks += 1;
            if pair.first.p.is_some() && pair.second.p.is_some() {
                rated_checks += 1;
                checks_correct += usize::from(pair.second.hit);
                if let Some(other) = pair.replacement() {
                    pick = other;
                    adopted += 1;
                    adopted_matches += usize::from(pick.hit);
                }
            }
        }
        hits += usize::from(pick.hit);
        changes.push(f64::from(pick.hit) - f64::from(pair.first.hit));
        gained += usize::from(pick.hit && !pair.first.hit);
        lost += usize::from(!pick.hit && pair.first.hit);
        if let Some(p) = pick.p {
            rated_hits += usize::from(pick.hit);
            scores.push(p);
            brier.push((p - f64::from(pick.hit)).powi(2));
            if p >= 0.65 {
                likely += 1;
                likely_hits += usize::from(pick.hit);
            }
        }
    }
    let n = pairs.len() as f64;
    let delta = changes.iter().sum::<f64>() / n;
    let interval = stats::variance_of_mean(&changes)
        .map(|v| [delta - 1.96 * v.sqrt(), delta + 1.96 * v.sqrt()]);
    let mean = |v: &[f64]| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
    json!({
        "checks":checks,"check_fraction":checks as f64/n,
        "measured_checks":rated_checks,"measured_check_matches":checks_correct,
        "adopted":adopted,"adopted_matches":adopted_matches,
        "matches":hits,"rate":hits as f64/n,
        "gained":gained,"lost":lost,"gain":delta,"paired_interval_95":interval,
        "measured":scores.len(),"measured_matches":rated_hits,
        "brier":mean(&brier),"mean_forecast":mean(&scores),
        "likely_or_above":likely,"likely_matches":likely_hits,"likely_errors":likely-likely_hits
    })
}

pub fn compare(fast: &[Trial], quiz: &[Trial]) -> Result<Value> {
    evaluate(fast, quiz, |_| Ok(true))
}

/// The saved measurements conflate two situations where there is no
/// second score. A question can be outside the short-answer profile,
/// or it can be eligible and get an unusable answer. Reconstruct the
/// prompt gate from the original questions without calling either model.
pub fn direct(fast: &[Trial], quiz: &[Trial], cases: &[super::population::Case]) -> Result<Value> {
    use super::population::Dataset;
    use brain::{
        Brain, Command,
        cortex::{Chat, Reflex},
    };
    let mut model = Chat::new(
        "http://127.0.0.1:8101/v1/chat/completions".into(),
        "deep".into(),
        true,
    )?;
    model.detailed = true;
    model.study_facts(Profile::Quiz)?;
    evaluate(fast, quiz, |r| {
        let Some(case) = cases.get(r.index) else {
            anyhow::bail!("no source question for row {}", r.index)
        };
        ensure!(
            r.dataset == Dataset::Popqa
                && case.id == r.subject
                && case.mentions_answer(&case.question) == r.echo,
            "source does not match pair at {}",
            r.index
        );
        let outcome = Brain::default().execute(
            Command::Say {
                text: case.question.clone(),
            },
            &Reflex,
        )?;
        let Some(ctx) = outcome.turn.and_then(|t| t.context) else {
            anyhow::bail!("cannot reconstruct question {}", r.index)
        };
        Ok(model.request(&ctx)["logprobs"] == true)
    })
}

fn evaluate(
    fast: &[Trial],
    quiz: &[Trial],
    include: impl Fn(&Trial) -> Result<bool>,
) -> Result<Value> {
    for (rows, profile) in [(fast, Profile::Fast), (quiz, Profile::Quiz)] {
        stats::validate(rows, &mut BTreeSet::new())?;
        ensure!(rows[0].profile == profile, "expected fast, then quiz");
    }
    ensure!(fast.len() == quiz.len(), "incomplete pair");
    let mut pairs = vec![];
    let mut outside = 0;
    for (a, b) in fast.iter().zip(quiz) {
        ensure!(
            a.dataset == b.dataset
                && a.index == b.index
                && a.subject == b.subject
                && a.echo == b.echo,
            "mismatched questions at {}",
            a.index
        );
        if !include(a)? {
            outside += 1;
        } else if !a.echo {
            pairs.push(Pair {
                index: a.index,
                first: Answer::from(a),
                second: Answer::from(b),
            });
        }
    }
    ensure!(
        !pairs.is_empty(),
        "no eligible questions without answer echoes"
    );
    let triggered = |r: &Pair| r.first.p.is_some_and(worth_second);
    let budget = pairs.iter().filter(|p| triggered(p)).count();
    let mut shuffled = pairs
        .iter()
        .filter(|r| r.first.p.is_some())
        .map(|r| r.index)
        .collect::<Vec<_>>();
    shuffled.sort_by_cached_key(|&i| priority(i));
    let subset = shuffled.into_iter().take(budget).collect::<BTreeSet<_>>();
    Ok(json!({
        "dataset":fast[0].dataset,"start":fast[0].index,"n":pairs.len(),
        "outside":outside,"echoes":fast.len()-outside-pairs.len(),
        "fast":summary(&pairs,|_|false),
        "uncertainty":summary(&pairs,triggered),
        "same_budget_shuffled":summary(&pairs,|r|subset.contains(&r.index)),
        "same_budget_random":random_budget(&pairs,budget),
        "all_measured":summary(&pairs,|r|r.first.p.is_some())
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::population::Dataset;
    use brain::confidence::ReplyLikelihood;

    fn sample(i: usize, profile: Profile) -> Trial {
        Trial {
            dataset: Dataset::Popqa,
            index: i,
            subject: i as u64,
            profile,
            echo: false,
            matched: true,
            abstained: false,
            reply_words: None,
            exact_alias: false,
            likelihood: Some(ReplyLikelihood {
                tokens: 2,
                minimum: -0.5,
                mean: -0.3,
            }),
        }
    }
    #[test]
    fn reconstruct_short_question_gate_without_dropping_failed_second_responses() {
        let mut fast = [sample(0, Profile::Fast), sample(1, Profile::Fast)];
        let mut quiz = [sample(0, Profile::Quiz), sample(1, Profile::Quiz)];
        quiz[0].likelihood = None;
        let mut cases = [
            super::super::population::Case::default(),
            super::super::population::Case::default(),
        ];
        cases[0].question = "Who wrote Persuasion?".into();
        cases[1].question = "What is a novel?".into();
        cases[1].id = 1;
        let subset = direct(&fast, &quiz, &cases).unwrap();
        assert_eq!(subset["n"], 1);
        assert_eq!(subset["outside"], 1);
        assert_eq!(subset["echoes"], 0);
        assert_eq!(compare(&fast, &quiz).unwrap()["n"], 2);
        fast[1].subject = 7;
        quiz[1].subject = 7;
        assert!(direct(&fast, &quiz, &cases).is_err());
    }
    #[test]
    fn validate_all_ids_indices_and_exclusions_even_in_unrated_pairs() {
        let f = [sample(0, Profile::Fast)];
        let mut q = [sample(0, Profile::Quiz)];
        assert!(compare(&f, &q).is_ok());
        assert!(compare(&q, &f).is_err());
        assert!(compare(&[], &q).is_err());
        q[0].likelihood = None;
        q[0].echo = true;
        assert!(compare(&f, &q).is_err());
        q[0].echo = false;
        q[0].subject = 1;
        assert!(compare(&f, &q).is_err());
        q[0].subject = 0;
        q[0].index = 1;
        assert!(compare(&f, &q).is_err());
    }
    #[test]
    fn random_call_budget_matches_every_small_subset_without_replacement() {
        let rows = [
            (false, true),
            (true, false),
            (true, true),
            (false, false),
            (false, true),
        ];
        for n in 0..=rows.len() {
            let mut pairs = rows[..n]
                .iter()
                .enumerate()
                .map(|(index, &(a, b))| Pair {
                    index,
                    first: Answer {
                        p: Some(0.2),
                        hit: a,
                    },
                    second: Answer {
                        p: Some(0.5),
                        hit: b,
                    },
                })
                .collect::<Vec<_>>();
            // Keep this hit in the total. It has no score to trigger a check.
            pairs.push(Pair {
                index: n,
                first: Answer { p: None, hit: true },
                second: Answer {
                    p: Some(0.7),
                    hit: false,
                },
            });
            for k in 0..=n {
                let totals = (0..1_usize << n)
                    .filter(|bits| bits.count_ones() as usize == k)
                    .map(|bits| {
                        let hits = rows[..n]
                            .iter()
                            .enumerate()
                            .filter(|&(i, &(a, b))| if bits & (1 << i) == 0 { a } else { b })
                            .count();
                        (1 + hits) as f64
                    })
                    .collect::<Vec<_>>();
                let mean = totals.iter().sum::<f64>() / totals.len() as f64;
                let variance =
                    totals.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / totals.len() as f64;
                let stats = random_budget(&pairs, k);
                assert_eq!(stats["eligible"], n);
                assert!((stats["expected_matches"].as_f64().unwrap() - mean).abs() < 1e-12);
                assert!(
                    (stats["standard_deviation"].as_f64().unwrap() - variance.sqrt()).abs() < 1e-12
                );
            }
        }
    }
    #[test]
    fn keep_unmeasured_matches_and_count_gains_and_losses() {
        let a = |p, hit| Answer { p, hit };
        let row = |first, second| Pair {
            first,
            second,
            index: 0,
        };
        let out = summary(
            &[
                row(a(None, true), a(Some(0.9), false)),
                row(a(Some(0.4), false), a(Some(0.9), true)),
                row(a(Some(0.6), true), a(Some(0.8), false)),
                row(a(Some(0.6), true), a(None, false)),
            ],
            |r| r.first.p.is_some_and(worth_second),
        );
        assert_eq!(out["checks"], 3);
        assert_eq!(out["measured_checks"], 2);
        assert_eq!(out["adopted"], 2);
        assert_eq!(out["measured"], 3);
        assert_eq!(out["matches"], 3);
        assert_eq!(out["likely_matches"], 1);
        assert_eq!(out["likely_errors"], 1);
        assert_eq!(out["gained"], 1);
        assert_eq!(out["lost"], 1);
        assert!((out["brier"].as_f64().unwrap() - 0.27).abs() < 1e-9);
    }
}
