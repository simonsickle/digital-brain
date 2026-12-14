//! A conversational rule problem has an isolated, user-supplied premise
//! set. The model can propose what to check, never assert a missing fact.
use crate::{
    Action, Answer, Audit, Brain, Evidence, clip,
    cortex::{Context, Proposal},
    proof::{Justification, Literal, Report, Theory, Verdict, parse_claim},
};
use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Investigation {
    pub minute: u64,
    pub theory: Theory,
    pub query: Literal,
    pub verdict: Verdict,
}
fn capitalized(s: &str) -> String {
    let mut out = s.to_owned();
    if let Some(c) = out.get_mut(..1) {
        c.make_ascii_uppercase()
    }
    out
}
fn response(theory: &Theory, report: &Report, action: Action, review: bool) -> Result<Answer> {
    let q = capitalized(&report.query.to_string());
    let mut text = match report.verdict {
        Verdict::Supported => format!("Yes. The premises establish “{q}”."),
        Verdict::Refuted => format!(
            "No. The premises establish “{}”.",
            capitalized(&report.query.opposite().to_string())
        ),
        Verdict::Both => format!(
            "The premises conflict. I can derive both “{}” and its opposite.",
            report.query
        ),
        Verdict::Unknown => format!(
            "Unknown. Neither “{}” nor its opposite follows from the premises.",
            report.query
        ),
    };
    let evidence = match report.verdict {
        Verdict::Both | Verdict::Unknown => Evidence::Insufficient,
        _ => Evidence::Exact,
    };
    let mut audit = Audit::new("rules", evidence, 0).checked(format!(
        "Checked {} grounded rules. Reached {} statements. {} contradictory pairs.",
        report.grounded_rules, report.known, report.conflicts
    ));
    for proof in [&report.supporting, &report.opposing].into_iter().flatten() {
        audit.checks.push(format!(
            "Checked proof of “{}” at depth {}.",
            proof.steps.last().unwrap().claim,
            proof.depth
        ));
        for (i, step) in proof.steps.iter().take(16).enumerate() {
            let reference = match &step.reason {
                Justification::Given { fact } => format!("premise {}", fact + 1),
                Justification::Apply { rule, premises } => format!(
                    "rule {} on steps {}",
                    rule + 1,
                    premises
                        .iter()
                        .map(|j| (j + 1).to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                Justification::Hypothesis => "assumption".to_owned(),
            };
            audit.checks.push(format!(
                "{}. {} ({reference})",
                i + 1,
                capitalized(&step.claim.to_string())
            ));
        }
        if proof.steps.len() > 16 {
            audit.checks.push(format!(
                "{} more steps in the full certificate.",
                proof.steps.len() - 16
            ));
        }
        if let Some(step) = proof.steps.last()
            && let Justification::Apply { premises, .. } = &step.reason
            && report.verdict != Verdict::Both
        {
            let from = premises
                .iter()
                .map(|i| format!("“{}”", proof.steps[*i].claim))
                .collect::<Vec<_>>()
                .join(" and ");
            if from.chars().count() < 300 {
                text.push_str(&format!(" The final rule uses {from}."));
            }
        }
    }
    if let Some(ideas) = &report.alternatives
        && report.verdict == Verdict::Unknown
    {
        let negative = theory.solve(&report.query.opposite(), true)?;
        let against = negative.alternatives.as_deref().unwrap_or(&[]);
        audit.checks.push(format!(
            "Tested {} separate hypotheses for both outcomes. {} could support the claim, {} could refute it. No premises were added.",
            report.trials+negative.trials,ideas.len(),against.len()));
        // Prefer a fact whose observation can resolve either outcome, then
        // a basic premise over a conclusion derivable from another rule.
        let candidates = ideas
            .iter()
            .map(|a| (a, true))
            .chain(against.iter().map(|a| (a, false)));
        let best = candidates.clone().min_by_key(|(idea, supports)| {
            let f = &idea.added;
            let dual = if *supports { against } else { ideas };
            let both = dual.iter().any(|a| a.added == f.opposite());
            let derived = theory.rules.iter().any(|r| {
                let h = &r.concludes;
                h.negative == f.negative
                    && h.predicate == f.predicate
                    && (h.subject.starts_with('?') || h.subject == f.subject)
                    && (h.object == f.object
                        || (f.object.is_some()
                            && h.object.as_ref().is_some_and(|o| o.starts_with('?'))))
            });
            (!both, derived, idea.proof.steps.len())
        });
        if let Some((idea, supports)) = best {
            let effect = if supports { "support" } else { "refute" };
            text.push_str(&format!(
                " I could {effect} the claim if “{}” were true. Can you confirm or rule that out?",
                idea.added
            ));
            for (idea, positive) in candidates.take(8) {
                let outcome = if positive { "support" } else { "refute" };
                audit.checks.push(format!(
                    "Assuming “{}” would {outcome} the claim at depth {}.",
                    idea.added, idea.proof.depth
                ));
            }
        } else {
            text.push_str(
                " I found no consistent single premise that could settle the question indirectly.",
            );
        }
    } else if review && report.verdict == Verdict::Both {
        text.push_str(" Which premises should I revise?");
    }
    Ok(Answer {
        proposal: Proposal {
            action,
            reply: clip(&text, 800),
        },
        audit,
    })
}
fn parse_problem(s: &str) -> Result<(Theory, Literal)> {
    let (statements, ask) = s
        .rsplit_once("query:")
        .or_else(|| s.rsplit_once("claim:"))
        .or_else(|| s.trim_end_matches('.').rsplit_once('.'))
        .context("end the rules with a claim or a question")?;
    Ok((Theory::parse(statements)?, parse_claim(ask)?))
}
impl Brain {
    pub(crate) fn investigate(&mut self, context: &Context) -> Option<Answer> {
        if context.preferred == Action::Orient {
            return None;
        }
        let text = context.input.trim().to_ascii_lowercase();
        let revisit = context.reconsidering();
        let explicit = text.starts_with("rules:")
            || text.starts_with("add premise:")
            || text.starts_with("check claim:");
        if revisit {
            if !self
                .investigation
                .as_ref()
                .is_some_and(|i| Some(i.minute) == self.monitor.answered_at)
            {
                return None;
            }
        } else if context.autonomous
            || !(explicit
                || (text.contains("if ")
                    && text.contains(" then ")
                    && (text.contains(". is ") || text.contains(". does "))
                    && text.ends_with('?')))
        {
            return None;
        }
        let attempt = (|| -> Result<Answer> {
            let (theory, query) = if revisit {
                let i = self.investigation.as_ref().context("no active problem")?;
                (i.theory.clone(), i.query.clone())
            } else if let Some(rest) = text.strip_prefix("add premise:") {
                let i = self
                    .investigation
                    .as_ref()
                    .context("start with Rules before adding a premise")?;
                let mut t = i.theory.clone();
                let more = Theory::parse(rest)?;
                ensure!(
                    more.rules.len() + more.facts.len() == 1,
                    "add one statement at a time"
                );
                t.facts.extend(more.facts);
                t.rules.extend(more.rules);
                (t, i.query.clone())
            } else if let Some(rest) = text.strip_prefix("check claim:") {
                let i = self
                    .investigation
                    .as_ref()
                    .context("start with Rules before checking a claim")?;
                (i.theory.clone(), parse_claim(rest)?)
            } else {
                parse_problem(text.strip_prefix("rules:").unwrap_or(&text))?
            };
            let report = theory.solve(&query, revisit)?;
            let answer = response(&theory, &report, context.preferred, revisit)?;
            if !revisit {
                self.investigation = Some(Investigation {
                    theory,
                    query,
                    verdict: report.verdict,
                    minute: self.body.minute,
                });
            }
            Ok(answer)
        })();
        match attempt {
            Ok(a) => Some(a),
            Err(e) if explicit || revisit => Some(Answer {
                proposal: Proposal {
                    action: context.preferred,
                    reply: clip(
                        &format!(
                            "I could not complete this proof ({e:#}). The previous premises are unchanged."
                        ),
                        800,
                    ),
                },
                audit: Audit::new("rule_input", Evidence::Insufficient, 0)
                    .checked("Incomplete interpretation or search. No inference was drawn."),
            }),
            Err(_) => None,
        }
    }
}
