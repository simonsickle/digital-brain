use super::{Circuit, MAX_LINKS, Signal};
use crate::{Brain, Decision, Outcome};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fmt::Write};

pub(super) fn status(brain: &Brain) -> String {
    let t = brain.body.minute;
    format!(
        "D{} {:02}:{:02} {:?} · {} · energy {:.2} · {} links · learning {} · {} updates",
        1 + t / 1440,
        t % 1440 / 60,
        t % 60,
        brain.body.stage,
        brain.affect.dominant(),
        brain.body.energy,
        brain.circuit.links().len() + brain.circuit.grown().concat().len(),
        if brain.circuit.learning() {
            "on"
        } else {
            "off"
        },
        brain.circuit.updates()
    )
}

pub(super) fn outcome(
    text: &mut String,
    brain: &Brain,
    minute: u64,
    out: &Outcome,
    thinking: bool,
) -> Result<()> {
    if let Some(labels) = &out.visual_memory {
        writeln!(text, "Visual memory · {}", serde_json::to_string(labels)?)?;
    }
    if let Some(t) = &out.turn {
        writeln!(
            text,
            "{minute} · {:?} · {:?} · {:?}",
            t.action, t.source, t.reply
        )?;
        if thinking {
            let a = &brain.agency;
            writeln!(
                text,
                "  {:?} · reward {:+.3} · pulse {:+.3}",
                a.last_outcome, a.reward.total, a.reward.dopamine_pulse
            )?;
        }
        if let Some(w) = &t.warning {
            writeln!(text, "  Warning · {w:?}")?;
        }
        if !thinking
            && brain.wiring.access.report
            && brain.body.stage == crate::Stage::Awake
            && let Some(j) = brain.assessment()
        {
            writeln!(text, "  {}", j.describe())?;
            if let Some(level) = brain.clarification_interest() {
                writeln!(
                    text,
                    "  Interest in clarifying the question · {:.0}%",
                    level * 100.
                )?;
            }
            if let Some(f) = brain.familiarity() {
                writeln!(text, "  {}", f.describe())?;
            }
        }
        if let Some(audit) = &t.audit {
            if let Some(f) = &audit.finding {
                if let Some(chain) = &f.chain {
                    writeln!(text, "  First · {:?}", chain.first_question)?;
                    if let Some(q) = &chain.follow_up {
                        writeln!(text, "  Follow-up · {q:?}")?;
                    }
                }
                for (i, c) in f.citations.iter().enumerate() {
                    let tag = if c.indirect { " (linked)" } else { "" };
                    writeln!(text, "  [{}] {}{} · {:?}", i + 1, c.title, tag, c.quote)?;
                    if let Some(recheck) = &c.recheck {
                        writeln!(
                            text,
                            "  First estimate {:.0}%. Same span on {:?}",
                            100. * recheck.initial_estimate,
                            recheck.question
                        )?;
                    }
                }
                for link in &f.connections {
                    writeln!(
                        text,
                        "  [{}] mentions [{}] in {:?}",
                        link.from + 1,
                        link.to + 1,
                        link.quote
                    )?;
                }
            }
            for check in &audit.checks {
                writeln!(text, "  {check:?}")?;
            }
        }
        for transition in &out.transitions {
            writeln!(text, "  {} → {:?}", transition.minute, transition.stage)?;
        }
    } else {
        if thinking {
            writeln!(text, "{minute} · asleep")?;
        }
        let mut value = serde_json::to_value(out)?;
        if let Some(fields) = value.as_object_mut() {
            fields.retain(|_, v| !v.is_null() && !v.as_array().is_some_and(Vec::is_empty));
            if !fields.is_empty() {
                writeln!(text, "{}", serde_json::to_string_pretty(&fields)?)?;
            }
        }
    }
    Ok(())
}

pub(super) fn update(text: &mut String, circuit: &Circuit) -> Result<()> {
    let u = circuit.last_update().context("no learning update yet")?;
    writeln!(
        text,
        "  Update {} · {:?} · pulse {:+.3}",
        circuit.updates(),
        u.action,
        u.pulse
    )?;
    if let Some([before, after]) = u.payoff {
        writeln!(text, "    usual payoff · {before:+.5} → {after:+.5}")?;
    }
    for change in &u.changes {
        writeln!(
            text,
            "    {} {:.3} · {} → {:+.5}",
            name(change.from),
            change.activation,
            change.before.map_or("new".into(), |v| format!("{v:+.5}")),
            change.after
        )?;
    }
    Ok(())
}

pub(super) fn links(circuit: &Circuit) -> Result<String> {
    let mut text = format!(
        "{}/{MAX_LINKS} links · learning {}",
        circuit.links().len(),
        if circuit.learning() { "on" } else { "off" }
    );
    for l in circuit.links() {
        write!(
            text,
            "\n  {} → {}  {:+.5}  {}",
            name(l.from),
            name(l.to),
            l.weight,
            if l.plastic { "plastic" } else { "fixed" }
        )?;
    }
    for (links, place) in circuit.grown().into_iter().zip(["conversation", "thought"]) {
        if !links.is_empty() {
            write!(text, "\nGrown in {place}")?;
        }
        for l in links {
            write!(
                text,
                "\n  {} → {}  {:+.5}",
                name(l.from),
                name(l.to),
                l.weight
            )?;
        }
    }
    Ok(text)
}

fn name(v: impl serde::Serialize) -> String {
    json!(v).as_str().unwrap_or_default().to_owned()
}

pub(super) fn signals(brain: &Brain) -> Result<String> {
    let mut text = String::from("Signals now · internal = 1 for thought, external = 1 for input");
    for (s, x) in Signal::read(brain, true) {
        if !matches!(s, Signal::Internal | Signal::External) {
            write!(text, "\n  {:<14} {x:.4}", name(s))?;
        }
    }
    text.push_str("\nTargets");
    for a in crate::PLASTIC_ACTIONS {
        if a != crate::Action::Orient {
            write!(text, " {}", name(a))?;
        }
    }
    Ok(text)
}

pub(super) fn why(d: &Decision) -> Result<String> {
    let mut text = format!(
        "Gate {} · preferred {:?} · allowed {:?}",
        d.gate, d.preferred, d.allowed
    );
    if !d.scores.is_empty() {
        text.push_str("\n  action         base    links    total");
    }
    for (action, score) in &d.scores {
        let offset = d.links.as_ref().map_or(0., |trace| trace.bias(*action));
        write!(
            text,
            "\n  {:<12} {:+.4}  {offset:+.4}  {score:+.4}",
            name(*action),
            score - offset
        )?;
        if let Some(trace) = &d.links {
            if let Some(grown) = &trace.grown {
                for link in grown.links.iter().filter(|l| l.to == *action) {
                    write!(
                        text,
                        "\n    {} {:+.4} × {:+.4} = {:+.4}  grown, relative to usual",
                        name(link.from),
                        grown.drive.get(&link.from).copied().unwrap_or_default(),
                        link.weight,
                        grown.contribution(link)
                    )?;
                }
                for (label, part) in [("usual payoff", &grown.resting), ("untried", &grown.wonder)]
                {
                    if let Some(x) = part.get(action) {
                        write!(text, "\n    {label} {x:+.4}")?;
                    }
                }
            }
            for link in trace.links.iter().filter(|l| l.to == *action) {
                write!(
                    text,
                    "\n    {} {:.4} × {:+.4} = {:+.4}",
                    name(link.from),
                    trace.signals.get(&link.from).copied().unwrap_or_default(),
                    link.weight,
                    trace.contribution(link)
                )?;
            }
        }
    }
    Ok(text)
}

pub(super) fn inspect(b: &Brain, path: &str) -> Result<String> {
    let state = serde_json::to_value(b)?;
    let target = if path.is_empty() {
        &state
    } else {
        let pointer = if path.starts_with('/') {
            path.to_owned()
        } else {
            format!("/{}", path.replace('.', "/"))
        };
        state.pointer(&pointer).context("unknown brain field")?
    };
    Ok(serde_json::to_string_pretty(target)?)
}

// Leaf-level comparison keeps one weight edit visible even in a large array.
pub(super) fn diff(before: &Brain, after: &Brain) -> Result<String> {
    const LIMIT: usize = 40;
    fn summary(v: Option<&Value>) -> String {
        match v {
            None => "∅".into(),
            Some(v) => {
                let s = v.to_string();
                if s.len() > 100 {
                    format!("{}…", crate::clip(&s, 96))
                } else {
                    s
                }
            }
        }
    }
    fn walk(lines: &mut Vec<String>, path: &str, a: Option<&Value>, b: Option<&Value>) {
        if lines.len() > LIMIT || a == b {
            return;
        }
        match (a, b) {
            (Some(Value::Object(x)), Some(Value::Object(y))) => {
                for key in x.keys().chain(y.keys()).collect::<BTreeSet<_>>() {
                    let label = serde_json::to_string(key).expect("string");
                    let key_text = label.trim_matches('"');
                    let next = if path.is_empty() {
                        key_text.to_owned()
                    } else {
                        format!("{path}.{key_text}")
                    };
                    walk(lines, &next, x.get(key), y.get(key));
                }
            }
            (Some(Value::Array(x)), Some(Value::Array(y))) => {
                for i in 0..x.len().max(y.len()) {
                    walk(lines, &format!("{path}.{i}"), x.get(i), y.get(i));
                }
            }
            _ => lines.push(format!("{path}  {} → {}", summary(a), summary(b))),
        }
    }
    let mut lines = Vec::new();
    walk(
        &mut lines,
        "",
        Some(&serde_json::to_value(before)?),
        Some(&serde_json::to_value(after)?),
    );
    if lines.is_empty() {
        lines.push("No changes".into());
    } else if lines.len() > LIMIT {
        lines[LIMIT] = "… more fields changed".into();
    }
    Ok(lines.join("\n"))
}
