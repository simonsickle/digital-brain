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
    !c.autonomous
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
const REVIEW: &str = "Check two possibly incorrect interpretations of a quantitative problem. The arithmetic is machine-checked. Verify the givens, units, and quantity asked for. Correct the answer if needed. Return JSON with check (a short mathematical check) and value (the final number as a JSON number, or null if insufficient information).";

fn question(model: &Chat, system: &str, input: &str, fields: Value, limit: u32) -> Result<Value> {
    let keys = fields.as_object().unwrap().keys().collect::<Vec<_>>();
    let schema =
        json!({"type":"object","properties":fields,"additionalProperties":false,"required":keys});
    let req = json!({"model":model.model,"temperature":0.0,"max_tokens":limit,
        "messages":[{"role":"system","content":system},{"role":"user","content":input}],
        "response_format":{"type":"json_schema","json_schema":{"name":"calculation","strict":true,"schema":schema}}});
    Ok(serde_json::from_str(&model.complete(req)?)?)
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

fn numeric(v: &Value) -> Option<String> {
    let value = &v["value"];
    match value {
        Value::Number(n) => canonical(&n.to_string()),
        Value::String(s) => canonical(s),
        _ => None,
    }
}
type Candidate = (String, Calculation);
fn describe(c: Option<&Candidate>) -> String {
    c.map(|(p, v)| format!("{p} gives {}", v.result))
        .unwrap_or_else(|| "unavailable".into())
}
fn value(c: Option<&Candidate>) -> Option<&str> {
    c.map(|(_, v)| v.result.as_str())
}

pub(crate) fn solve(model: &Chat, c: &Context) -> Result<Answer> {
    let a = question(
        model,
        PROGRAM,
        &c.input,
        json!({"program":{"type":"string"}}),
        196,
    )
    .ok()
    .as_ref()
    .and_then(candidate);
    let mut calls = 1;
    // The blind translation never receives the program, its value, or the review.
    let b = if c.effort.passes > 1 || a.is_none() {
        calls += 1;
        question(
            model,
            FORMULA,
            &c.input,
            json!({"formula":{"type":"string"}}),
            132,
        )
        .ok()
        .as_ref()
        .and_then(formula)
    } else {
        None
    };
    let left = value(a.as_ref());
    let right = value(b.as_ref());
    let mut checks = vec![];
    for (label, translation) in [("Program", a.as_ref()), ("Formula", b.as_ref())]
        .into_iter()
        .take(calls as usize)
    {
        checks.push(if let Some((_, v)) = translation {
            format!(
                "{label} evaluated with exact arithmetic ({} operations, {} references).",
                v.operations, v.substitutions
            )
        } else {
            format!("No usable {label} translation.").to_lowercase()
        });
    }
    let mut result = left.or(right).map(str::to_owned);
    let mut evidence = Evidence::Unchecked;
    if left.is_some() && left == right {
        checks.push(
            "Two blind translations agree. Their interpretation remains unverified.".to_owned(),
        );
        evidence = Evidence::Agreement;
    } else if c.effort.passes > 1 {
        let disputed = left.is_some() && right.is_some();
        evidence = if disputed {
            Evidence::Disagreement
        } else {
            Evidence::Insufficient
        };
        let prompt = format!(
            "Problem: {}\nA: {}\nB: {}",
            c.input,
            describe(a.as_ref()),
            describe(b.as_ref())
        );
        calls += 1;
        let review = question(
            model,
            REVIEW,
            &prompt,
            json!({"check":{"type":"string"},"value":{"type":["number","null"]}}),
            196,
        );
        let review = review.as_ref().ok();
        if let Some(n) = review.and_then(numeric) {
            if !disputed && result.as_ref() == Some(&n) {
                evidence = Evidence::Reviewed;
            }
            checks.push(
                match (disputed, result.is_some()) {
                    (true, _) => {
                        "The translations disagree. The review selected a provisional answer."
                    }
                    (false, true) => "Only one translation succeeded. The model reviewed it.",
                    (false, false) => {
                        "Only a model estimate was available. No arithmetic verified."
                    }
                }
                .into(),
            );
            result = Some(n);
        } else if review.is_some_and(|r| r.get("value").is_some_and(Value::is_null)) {
            result = None;
            checks.push("Review found insufficient information.".into());
        } else {
            checks.push("No usable review. The answer remains uncertain.".into());
        }
    }
    let mut audit = Audit::new("quantitative", evidence, calls);
    audit.checks = checks;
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
        assert_eq!(numeric(&json!({"value":-2.5})).as_deref(), Some("-2.5"));
        assert!(numeric(&json!({"value":null})).is_none());
        assert_eq!(
            candidate(&json!({"program":"apples=12;answer=apples*5"}))
                .unwrap()
                .1
                .result,
            "60"
        );
        assert!(candidate(&json!({"program":"apples=12;apples*5"})).is_some());
    }
}
