//! Two blind proposals with different representations. Agreement is evidence, not proof.
//! Model text is treated as data. Only the closed arithmetic language can execute.
use crate::{
    Answer, Audit, Evidence,
    cortex::{Chat, Context, Proposal},
    exact::{self, Calculation},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(crate) fn quantitative(c: &Context) -> bool {
    let s = c.input.to_lowercase();
    let many = s
        .split_whitespace()
        .filter(|w| w.contains(|x: char| x.is_ascii_digit()))
        .count()
        >= 2;
    (!c.autonomous || c.reconsidering())
        && c.effort.tokens > 80
        && (many || s.contains("number") || s.contains("percent"))
        && [
            "how many",
            "how much",
            "how far",
            "how old",
            "how long",
            "what percent",
            "what is the total",
            "what is the cost",
            "what is the difference",
            "what is the average",
            "what fraction",
            "what number",
            "what is the price",
            "what is the probability",
            "final number",
            "what is the sum",
        ]
        .iter()
        .any(|x| s.contains(x))
        && ![
            "write a",
            "code",
            "poem",
            "story about",
            "what time",
            "how long ago",
            "how many ways to say",
            "how many words",
            "how many characters",
        ]
        .iter()
        .any(|x| s.contains(x))
}
fn number_only(question: &str) -> bool {
    let s = question.to_ascii_lowercase();
    [
        "only the",
        "only a",
        "just the",
        "just a number",
        "number only",
        "one number",
        "answer only",
        "one word",
    ]
    .iter()
    .any(|x| s.contains(x))
}
fn canonical(s: &str) -> Option<String> {
    let s = s.trim().trim_start_matches('$').trim_end_matches('.');
    if s.len() > 96
        || !s.contains(|c: char| c.is_ascii_digit())
        || s.bytes()
            .any(|b| !b.is_ascii_digit() && !b"-,./".contains(&b))
    {
        return None;
    }
    if s.contains(',') {
        if s.contains('/')
            || s.split_once('.')
                .is_some_and(|(_, tail)| tail.contains(','))
        {
            return None;
        }
        let mut groups = s.split('.').next()?.trim_start_matches('-').split(',');
        if !(1..=3).contains(&groups.next()?.len()) || groups.any(|v| v.len() != 3) {
            return None;
        }
    }
    let clean = s.replace(',', "");
    if clean.matches('-').count() > usize::from(clean.starts_with('-'))
        || clean.matches('/').count() > 1
    {
        return None;
    }
    Some(exact::evaluate(&clean).ok()?.result)
}

const PROGRAM: &str = "Translate a quantitative question into a small arithmetic program. Return JSON with one string named program. Use decimal numbers, + - * / ^ and parentheses. Use named variables for intermediate quantities, each assigned only once. Separate statements with semicolons. End with the expression for the requested quantity, with no label, no equals sign and no computed answer. Preserve units and account for implied quantities. Example: 7 bags of 6 apples, one third eaten, how many left? Output {\"program\":\"apples=7*6;apples*(1-1/3)\"}. You may use ceil(), floor(), min(), max(). No other functions or code.";
const FORMULA: &str = "Write a single calculator expression for the final answer. Use parentheses, +, -, *, /, decimals and the numbers in the problem. Keep operations symbolic. Check the exact units and which quantity is asked for. No text, variables or equals signs. Return one JSON string field formula. If the facts are insufficient return an empty formula. Example: Three crates with 11 bottles in each, two bottles broken, half the rest sold. How many remain? {\"formula\":\"(3*11-2)/2\"}";
fn question(
    model: &Chat,
    system: &str,
    input: &str,
    fields: Value,
    limit: u32,
) -> Result<Option<Value>> {
    let keys = fields.as_object().unwrap().keys().collect::<Vec<_>>();
    let schema =
        json!({"type":"object","properties":fields,"additionalProperties":false,"required":keys});
    let req = json!({"model":model.model,"temperature":0.0,"max_tokens":limit,
        "messages":[{"role":"system","content":system},{"role":"user","content":input}],
        "response_format":{"type":"json_schema","json_schema":{"name":"calculation","strict":true,"schema":schema}}});
    let text = model.complete(req)?;
    Ok(serde_json::from_str(&text).ok())
}
fn candidate(v: &Value) -> Option<(String, Calculation)> {
    let source = v["program"].as_str()?.trim().trim_end_matches(';');
    let direct = exact::evaluate(source);
    // Some translations end in an explicit assignment. Normalize that form
    // by returning the assigned name, without accepting any extra language.
    let calc = direct
        .or_else(|e| {
            let Some((name, _)) = source
                .rsplit([';', '\n'])
                .next()
                .and_then(|s| s.split_once('='))
            else {
                return Err(e);
            };
            exact::evaluate(&format!("{source};{}", name.trim()))
        })
        .ok()?;
    if calc.operations == 0 {
        return None;
    }
    Some((source.to_owned(), calc))
}

fn formula(v: &Value) -> Option<(String, Calculation)> {
    let source = v["formula"].as_str()?.trim();
    if source.contains(['=', ';', '\n']) {
        return None;
    }
    let calc = exact::evaluate(source).ok()?;
    if calc.operations == 0 {
        return None;
    }
    Some((source.to_owned(), calc))
}

type Candidate = (String, Calculation);

fn value(c: Option<&Candidate>) -> Option<&str> {
    c.map(|(_, v)| v.result.as_str())
}

fn independent_number(s: &str) -> Option<String> {
    let s = s
        .trim()
        .trim_matches(['*', '`'])
        .trim()
        .to_ascii_lowercase();
    let s = [
        "the answer is ",
        "answer: ",
        "final answer: ",
        "the final answer is ",
    ]
    .iter()
    .find_map(|a| s.strip_prefix(a))
    .unwrap_or(&s);
    canonical(s.trim().trim_matches(['*', '`']))
}

fn insufficient(s: &str) -> bool {
    let s = s.to_ascii_lowercase();
    [
        "insufficient",
        "not enough information",
        "underdetermined",
        "cannot be determined",
        "can't determine",
        "cannot determine",
        "more information",
        "not specified",
        "missing information",
        "not provided",
    ]
    .iter()
    .any(|x| s.contains(x))
}

/// Agreement can still involve skipping a change of state. Detect a very
/// simple expression for a multi-stage narrative as a reason to recheck.
/// Do not force every literal to be used: some numbers are distractors.
fn needs_review(input: &str, a: &Calculation, b: &Calculation) -> bool {
    let s = input.to_ascii_lowercase();
    let transitions = [
        "halfway",
        "returned",
        "went back",
        "walked back",
        "turns back",
        "came back",
        "round trip",
        "remaining",
        "left over",
        "then ",
        "after ",
        "next ",
    ];
    let stages = transitions.iter().filter(|key| s.contains(**key)).count();
    let operations = a.operations.max(b.operations);
    operations == 1 && stages > 0 && s.split_whitespace().count() >= 32
}

/// Independently adjudicate only where needed. No proposed expression or
/// result is supplied to the language model's draft or final check.
fn decide(
    a: Option<&Candidate>,
    b: Option<&Candidate>,
    c: &Context,
    audit: &mut Audit,
    available: bool,
    review: impl FnOnce(&mut u8) -> Result<String>,
) -> Option<String> {
    let (x, y) = (value(a), value(b));
    let initial = x.or(y).map(str::to_owned);
    let agreement = x.is_some() && x == y;
    let mut note = |s: &str| audit.checks.push(s.into());
    if let (Some((_, a)), Some((_, b))) = (a, b)
        && agreement
    {
        note("Two blind translations agree. Their interpretation remains unverified.");
        audit.evidence = Evidence::Agreement;
        if !needs_review(&c.input, a, b) || c.effort.passes == 1 {
            return initial;
        }
        note("A one-step expression may omit a change of state.");
    } else if c.effort.passes == 1 {
        if initial.is_none() {
            audit.evidence = Evidence::Insufficient;
        }
        return initial;
    }
    let disputed = x.is_some() && y.is_some() && x != y;
    if disputed {
        note("Program and formula conflict.");
    }
    audit.evidence = if disputed {
        Evidence::Disagreement
    } else {
        Evidence::Insufficient
    };
    if !available {
        note("Model unavailable. Skipped further calls.");
        return initial;
    }
    let response = match review(&mut audit.calls) {
        Ok(reply) => reply,
        Err(_) => {
            note("Independent check failed. No confirmation.");
            return initial;
        }
    };
    if let Some(result) = independent_number(&response) {
        if Some(result.as_str()) == x || Some(result.as_str()) == y {
            note("Blind language check supports a calculated answer.");
            audit.evidence = if disputed {
                Evidence::Disagreement
            } else {
                Evidence::Reviewed
            };
        } else if agreement {
            // Both translations collapsed a multi-stage narrative to one
            // operation. Do not double-count this correlated evidence.
            note(
                "Both one-step calculations conflict with the independent estimate. The provisional answer uses the latter.",
            );
            audit.evidence = Evidence::Disagreement;
        } else {
            note("Only the independent language path supports this estimate.");
            if initial.is_some() {
                audit.evidence = Evidence::Disagreement;
            }
        }
        return Some(result);
    }
    if insufficient(&response) {
        note("Independent check reported insufficient information.");
        return None;
    }
    note("Independent check returned no single number. No confirmation.");
    initial
}

pub(crate) fn solve(model: &Chat, c: &Context) -> Result<Answer> {
    let program = if c.reconsidering() {
        format!(
            "Start by checking units and implicit quantities. Reconstruct each relationship from the givens. {PROGRAM}"
        )
    } else {
        PROGRAM.to_string()
    };
    let expression = if c.reconsidering() {
        format!("Work back from the unknown and use a fresh formulation. {FORMULA}")
    } else {
        FORMULA.to_string()
    };
    let mut audit = Audit::new("quantitative", Evidence::Unchecked, 0);
    let mut available = true;
    let mut translate =
        |name: &str, system: &str, limit: u32, parse: fn(&Value) -> Option<Candidate>| {
            if !available {
                return None;
            }
            audit.calls += 1;
            let response = question(
                model,
                system,
                &c.input,
                json!({(name):{"type":"string"}}),
                limit,
            );
            let result = match response {
                Err(_) => {
                    available = false;
                    audit.checks.push(format!("No model response for {name}."));
                    return None;
                }
                Ok(None) => {
                    audit
                        .checks
                        .push(format!("Invalid or truncated {name} JSON."));
                    return None;
                }
                Ok(Some(v)) => parse(&v),
            };
            audit.checks.push(if let Some((_, v)) = &result {
                format!(
                    "Exact {name} evaluation ({} operations, {} references).",
                    v.operations, v.substitutions
                )
            } else {
                format!("No executable {name}.")
            });
            result
        };
    let a = translate("program", &program, 196, candidate);
    let b = if c.effort.passes > 1 || a.is_none() {
        translate("formula", &expression, 132, formula)
    } else {
        None
    };
    let result = decide(a.as_ref(), b.as_ref(), c, &mut audit, available, |calls| {
        let mut clean = c.clone();
        if !number_only(&clean.input) {
            clean
                .input
                .push_str("\nReply with only the final number, or say insufficient information.");
        }
        let proposal = model.propose_counted(&clean, calls)?.checked(&clean)?;
        Ok(proposal.reply)
    });
    let Some(result) = result else {
        audit.evidence = Evidence::Insufficient;
        return Ok(Answer{proposal:Proposal{action:c.preferred,reply:"I could not establish a number from the given information. Please clarify the quantities and their relationships.".into()},audit});
    };
    ensure!(result.len() < 340, "result too large");
    let mut reply = result.clone();
    if !number_only(&c.input) {
        if let Some((p, _)) = [a.as_ref(), b.as_ref()]
            .into_iter()
            .flatten()
            .find(|(p, v)| v.result == result && p.len() <= 300 && !p.chars().any(char::is_control))
        {
            reply = format!("{result}\nCalculation: {p}");
        }
        if audit.conflict() {
            reply.push_str(
                "\nThe checks did not establish agreement. Treat this answer as provisional.",
            );
        }
    }
    Ok(Answer {
        proposal: Proposal {
            action: c.preferred,
            reply,
        },
        audit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normalization() {
        for (s, n) in [("1,500.0", "1500"), ("-1/2", "-0.5"), ("2.50", "2.5")] {
            assert_eq!(canonical(s).unwrap(), n);
        }
        for s in [
            "about 3", "3-2", "5;6", "name=7", "4,5", "1.00,1", "1/0", "",
        ] {
            assert!(canonical(s).is_none());
        }
        assert!(candidate(&json!({"program":"3"})).is_none());
        assert!(formula(&json!({"formula":"x=30; x+4"})).is_none());
        assert_eq!(
            formula(&json!({"formula":"(3*11-2)/2"})).unwrap().1.result,
            "15.5"
        );
        assert_eq!(
            independent_number("The answer is -2.5").as_deref(),
            Some("-2.5")
        );
        assert!(independent_number("The answer is 10 or 20").is_none());
        assert_eq!(
            candidate(&json!({"program":"apples=12;answer=apples*5"}))
                .unwrap()
                .1
                .result,
            "60"
        );
        assert!(candidate(&json!({"program":"apples=12;apples*5"})).is_some());
    }

    fn context() -> Context {
        let mut c = crate::Brain::default()
            .perceive(
                crate::Stimulus::parse("How many days are in 3 weeks?"),
                &crate::cortex::Reflex,
            )
            .unwrap()
            .context
            .unwrap();
        c.effort.passes = 2;
        c
    }
    fn audit() -> Audit {
        Audit::new("quantitative", Evidence::Unchecked, 2)
    }
    #[test]
    fn blind_check_is_selective_and_disagreements_remain_visible() {
        let p = candidate(&json!({"program":"n=3;n*7"})).unwrap();
        let q = formula(&json!({"formula":"7*3"})).unwrap();
        let r = formula(&json!({"formula":"7+3"})).unwrap();
        let mut a = audit();
        assert_eq!(
            decide(Some(&p), Some(&q), &context(), &mut a, true, |_| panic!(
                "unnecessary call"
            ))
            .as_deref(),
            Some("21")
        );
        assert_eq!(a.evidence, Evidence::Agreement);
        let mut a = audit();
        let reply = decide(Some(&r), Some(&p), &context(), &mut a, true, |calls| {
            *calls += 2;
            Ok("21".into())
        });
        assert_eq!(reply.as_deref(), Some("21"));
        assert_eq!(a.evidence, Evidence::Disagreement);
        assert_eq!(a.calls, 4);
        let mut a = audit();
        assert_eq!(
            decide(None, Some(&q), &context(), &mut a, true, |_| Ok(
                "The answer is 21.".into()
            ))
            .as_deref(),
            Some("21")
        );
        assert_eq!(a.evidence, Evidence::Reviewed);
        let mut a = audit();
        let answer = decide(Some(&r), None, &context(), &mut a, true, |_| {
            Ok("Insufficient information".into())
        });
        assert!(answer.is_none());
    }
    #[test]
    fn review_failure_preserves_viable_estimate_and_counts_attempts() {
        let p = candidate(&json!({"program":"n=3;n*7"})).unwrap();
        let mut a = audit();
        let reply = decide(Some(&p), None, &context(), &mut a, true, |calls| {
            *calls += 1;
            anyhow::bail!("no service")
        });
        assert_eq!(reply.as_deref(), Some("21"));
        assert_eq!(a.calls, 3);
        assert_eq!(a.evidence, Evidence::Insufficient);
        assert!(a.checks.last().unwrap().contains("failed"));
        let mut a = audit();
        assert!(
            decide(None, None, &context(), &mut a, false, |_| panic!(
                "do not retry unavailable endpoint"
            ))
            .is_none()
        );
        assert_eq!(a.evidence, Evidence::Insufficient);
    }
    #[test]
    fn simple_consensus_on_multistage_story_remains_challengeable() {
        let p = candidate(&json!({"program":"3*7"})).unwrap();
        let mut c = context();
        c.input="A visitor stays in a town for 3 weeks, then visits another town for another week. Counting all days from the start of the trip until the day before they go home, how many days is the trip?".into();
        let mut a = audit();
        let result = decide(Some(&p), Some(&p), &c, &mut a, true, |_| Ok("28".into()));
        assert_eq!(a.evidence, Evidence::Disagreement);
        assert_eq!(result.as_deref(), Some("28"));
    }
}
