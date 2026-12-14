//! Short, explicit, single-choice questions. Cyclic relabeling lets each answer
//! occupy each position once. The model's preference can change with position.
use crate::{
    Action, Answer, Audit, Evidence,
    cortex::{Chat, Context, Proposal},
};
use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub(crate) mod screen;
pub use screen::{Resolution, Screen};

const MAX: usize = 6;
const STOP_GAP: f64 = 2.;
const SUFFIX: &str = "Reply with only the correct option label.";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Selection {
    /// Labels in the user's original order, even for permuted presentations.
    pub votes: Vec<char>,
    /// Natural-log score difference on the first pass, not calibrated accuracy.
    pub first_gap: Option<f64>,
    pub pooled_scores: bool,
    #[serde(default)]
    pub interrupted: bool,
    pub selected: char,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen: Option<Screen>,
}

impl Selection {
    pub(crate) fn valid(&self) -> bool {
        (1..=MAX).contains(&self.votes.len())
            && self
                .votes
                .iter()
                .chain(std::iter::once(&self.selected))
                .all(|v| matches!(v,'A'..='F'|'1'..='6'))
            && self.screen.is_none_or(|v| v.valid(self))
            && self.first_gap.is_none_or(|g| (0.0..=1000.0).contains(&g))
    }
    pub(crate) fn describe(&self) -> String {
        if let Some(s) = self.screen {
            let mut text = s.describe(self.selected);
            if !s.used_fast() {
                text.push(' ');
                text.push_str(&self.orders());
            }
            text
        } else {
            self.orders()
        }
    }
    fn orders(&self) -> String {
        let n = self.votes.len();
        if self.interrupted {
            return format!(
                "I selected {}. My check was interrupted, so I kept the result from the original order.",
                self.selected
            );
        }
        if n == 1 {
            return format!(
                "I picked {} on one presentation. I did not test for order effects.",
                self.selected
            );
        }
        let hits = self.votes.iter().filter(|v| **v == self.selected).count();
        let sensitivity = if hits == n {
            "My choice stayed the same."
        } else {
            "Changing the order affected my choice."
        };
        format!(
            "I selected {}. It was the top choice in {hits} of {n} orders. {sensitivity} The same model judged every order.",
            self.selected
        )
    }
}

fn letter(i: usize) -> char {
    (b'A' + i as u8) as char
}

/// Format a standalone question for chat or the lab, with one choice per line.
pub fn question(stem: &str, options: &[&str]) -> Result<String> {
    ensure!(
        (2..=MAX).contains(&options.len())
            && !stem.trim().is_empty()
            && !stem.contains(['\r', '\n']),
        "supply a question and 2–6 options"
    );
    let mut text = stem.trim().to_owned();
    for (i, option) in options.iter().enumerate() {
        ensure!(
            !option.trim().is_empty() && !option.contains(['\r', '\n']),
            "each option needs one line"
        );
        text.push_str(&format!("\n{}. {}", letter(i), option.trim()));
    }
    text.push('\n');
    text.push_str(SUFFIX);
    ensure!(
        text.chars().count() <= 1200,
        "question with options exceeds 1,200 characters"
    );
    Ok(text)
}
struct Options<'a> {
    stem: &'a str,
    labels: Vec<char>,
    answers: Vec<&'a str>,
}

impl<'a> Options<'a> {
    fn parse(s: &'a str) -> Option<Self> {
        let (body, format) = s.trim().rsplit_once('\n')?;
        if !matches!(
            format
                .trim()
                .trim_end_matches('.')
                .to_ascii_lowercase()
                .as_str(),
            "reply with only the correct option label"
                | "reply with only the letter"
                | "answer with only the letter"
                | "answer with the letter only"
                | "reply with only the label"
                | "answer with just the letter"
        ) {
            return None;
        }
        let (stem, choices) = body.split_once('\n')?;
        if stem.trim().is_empty() {
            return None;
        }
        let mut q = Self {
            stem: stem.trim(),
            labels: vec![],
            answers: vec![],
        };
        for raw in choices.lines() {
            let mut chars = raw.trim().chars();
            let id = chars.next()?;
            let i = q.labels.len();
            if i == MAX || !matches!(chars.next()?, '.' | ')') || !chars.next()?.is_whitespace() {
                return None;
            }
            let value = chars.as_str().trim();
            let first = q.labels.first().copied().unwrap_or(id);
            if !matches!(first, 'A' | '1')
                || (id as usize) != first as usize + i
                || value.is_empty()
                || q.answers.iter().any(|v| v.eq_ignore_ascii_case(value))
            {
                return None;
            }
            q.labels.push(id);
            q.answers.push(value);
        }
        if q.labels.len() < 2 {
            return None;
        }
        // Reordering is meaningful only when each choice stands on its own.
        for line in std::iter::once(q.stem).chain(q.answers.iter().copied()) {
            let lower = line.to_ascii_lowercase();
            if [
                "all of the above",
                "all the above",
                "none of the above",
                "none of these",
                "both of the above",
                "above choices",
                "previous answer",
                "choose two",
                "select two",
                "select all",
                "previous message",
                "earlier in",
                "i told you",
                "option a",
                "choice a",
                "option 1",
                "choice 1",
            ]
            .iter()
            .any(|p| lower.contains(p))
                || references_labels(line, &q.labels)
            {
                return None;
            }
        }
        Some(q)
    }
    fn present(&self, offset: usize) -> Result<String> {
        let mut choices = self.answers.clone();
        choices.rotate_left(offset);
        question(self.stem, &choices)
    }
}
fn references_labels(line: &str, labels: &[char]) -> bool {
    let mut words = line
        .split(|c: char| !c.is_alphanumeric())
        .filter(|v| !v.is_empty())
        .peekable();
    let is_label = |s: &str| s.len() == 1 && s.starts_with(labels);
    while let Some(word) = words.next() {
        if (word.eq_ignore_ascii_case("option") || word.eq_ignore_ascii_case("choice"))
            && words.peek().is_some_and(|s| is_label(s))
        {
            return true;
        }
        if is_label(word)
            && words
                .peek()
                .is_some_and(|s| matches!(*s, "and" | "or" | "only"))
        {
            return true;
        }
    }
    false
}
pub(crate) fn recognized(s: &str) -> bool {
    Options::parse(s).is_some()
}

#[derive(Debug)]
struct Round {
    chosen: usize,
    scores: Option<Vec<f64>>,
}
impl Round {
    fn parse(reply: &Value, n: usize, offset: usize) -> Result<Self> {
        let first = &reply["choices"][0];
        let token = first["message"]["content"]
            .as_str()
            .context("missing option")?
            .trim();
        let chosen = (0..n)
            .find(|i| token.len() == 1 && token.starts_with(letter(*i)))
            .context("unrecognized option label")?;
        let top = first["logprobs"]["content"][0]["top_logprobs"].as_array();
        let scores = top.and_then(|list| {
            let mut v = vec![None; n];
            for item in list {
                let t = item["token"].as_str()?;
                if let Some(pos) = (0..n).find(|i| t.len() == 1 && t.starts_with(letter(*i))) {
                    let score = item["logprob"].as_f64()?;
                    if !(-1000.0..=0.0).contains(&score)
                        || v[(pos + offset) % n].replace(score).is_some()
                    {
                        return None;
                    }
                }
            }
            v.into_iter().collect::<Option<Vec<_>>>()
        });
        Ok(Self {
            chosen: (chosen + offset) % n,
            scores,
        })
    }
    fn gap(&self) -> Option<f64> {
        let scores = self.scores.as_ref()?;
        let runner = scores
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != self.chosen)
            .map(|(_, s)| *s)
            .max_by(f64::total_cmp)?;
        Some((scores[self.chosen] - runner).max(0.))
    }
}

fn careful(c: &Context, q: &Options<'_>) -> bool {
    let stem = q.stem.to_ascii_lowercase();
    c.reconsidering()
        || c.signals["prior_skill"]["needs_check"] == true
        || ["think harder", "think carefully", "double check", "verify"]
            .iter()
            .any(|p| stem.contains(p))
}

fn choose(
    q: &Options<'_>,
    c: &Context,
    mut ask: impl FnMut(usize) -> Result<Round>,
) -> Result<Answer> {
    let n = q.labels.len();
    let mut rounds = vec![ask(0)?];
    let gap = rounds[0].gap();
    let careful = careful(c, q);
    let repeat = c.effort.tokens > 80
        && c.effort.resources >= 0.48
        && (careful || gap.is_none_or(|g| g < STOP_GAP));
    let mut failure = false;
    if repeat {
        for offset in 1..n {
            match ask(offset) {
                Ok(r) => rounds.push(r),
                Err(_) => {
                    failure = true;
                    break;
                }
            }
        }
    }
    // An incomplete cycle cannot cancel position effects. Preserve the original
    // prediction if one of the extra model calls failed.
    let pool = repeat && !failure && rounds.iter().all(|r| r.scores.is_some());
    let mut selected = rounds[0].chosen;
    if repeat && !failure {
        let mut scores = vec![0.; n];
        for round in &rounds {
            if pool {
                for (score, inc) in scores.iter_mut().zip(round.scores.as_ref().unwrap()) {
                    *score += inc;
                }
            } else {
                scores[round.chosen] += 1.;
            }
        }
        for i in 0..n {
            if scores[i] > scores[selected] {
                selected = i;
            }
        }
    }
    let votes = rounds
        .iter()
        .map(|r| q.labels[r.chosen])
        .collect::<Vec<_>>();
    let outcome = q.labels[selected];
    let evidence = if rounds.len() == 1 || failure {
        Evidence::Unchecked
    } else if votes.iter().all(|v| *v == outcome) {
        Evidence::Agreement
    } else {
        Evidence::Disagreement
    };
    let route = if repeat { "choice_review" } else { "choice" };
    let detail = if failure {
        "Reordering failed. Kept the original selection."
    } else if pool {
        "Combined log probabilities after reversing each change of labels."
    } else if repeat {
        "Used vote counts because some token scores were missing."
    } else {
        "One presentation."
    };
    let mut audit =
        Audit::new(route, evidence, rounds.len() as u8 + u8::from(failure)).checked(format!(
            "Selections in original labels: {}. {detail}",
            votes
                .iter()
                .map(char::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ));
    audit.selection = Some(Selection {
        votes,
        first_gap: gap,
        pooled_scores: pool,
        interrupted: failure,
        selected: outcome,
        screen: None,
    });
    Ok(Answer {
        proposal: Proposal {
            action: c.preferred,
            reply: outcome.to_string(),
        },
        audit,
    })
}

pub(crate) fn infer(chat: &Chat, c: &Context) -> Option<Result<Answer>> {
    if !chat.strict
        || !chat.loopback()
        || (chat.detailed && chat.model != "deep")
        || (c.autonomous && !c.reconsidering())
        || c.preferred == Action::Orient
    {
        return None;
    }
    let q = Options::parse(&c.input)?;
    let n = q.labels.len();
    let grammar = format!(
        "root ::= {}",
        (0..n)
            .map(|i| format!("\"{}\"", letter(i)))
            .collect::<Vec<_>>()
            .join(" | ")
    );
    Some(choose(&q, c, |offset| {
        let mut req = json!({
            "model":chat.model,"temperature":0.0,"max_tokens":1,"logprobs":true,"top_logprobs":20,
            "grammar":grammar,
            "messages":[
                {"role":"system","content":"Choose the single best answer. Respond only with the option label."},
                {"role":"user","content":q.present(offset)?}
            ]
        });
        Chat::apply_adapter(c, &mut req);
        Round::parse(&chat.response(req)?, n, offset)
    }))
}

#[cfg(test)]
mod tests;
