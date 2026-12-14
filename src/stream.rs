//! Fast input lane. No model or disk waits on the reflex/limbic path.
use super::{Session, save};
use anyhow::{Result, ensure};
use brain::{
    Audit, Command, Evidence, Monitor, Stimulus,
    cortex::{Context, Reflex},
    reason::Router,
};
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, Write},
    sync::mpsc,
    thread,
    time::Instant,
};

fn emit(value: Value) -> Result<()> {
    let line = serde_json::to_string(&value)?;
    let mut out = io::stdout().lock();
    writeln!(out, "{line}")?;
    out.flush()?;
    Ok(())
}
fn parse(line: &str) -> Result<Command> {
    ensure!(line.len() <= 16384, "line too long");
    let cmd: Command = serde_json::from_str(line)?;
    Ok(match cmd {
        Command::Say { text } if Command::asks_for_report(&text) => Command::Report,
        Command::Say { text } => match Command::source_question(&text) {
            Some(query) => Command::Source { text: query.into() },
            None => Command::Sense {
                stimulus: Stimulus::parse(&text),
            },
        },
        Command::Advance { minutes } if minutes > 1440 => {
            anyhow::bail!("stream advances at most one day per command")
        }
        other => other,
    })
}
fn events(idle_ms: Option<u64>) -> Box<dyn Iterator<Item = io::Result<String>>> {
    let Some(ms) = idle_ms else {
        return Box::new(io::stdin().lock().lines());
    };
    let (tx, rx) = mpsc::sync_channel(32);
    thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    Box::new(std::iter::from_fn(move || {
        match rx.recv_timeout(std::time::Duration::from_millis(ms)) {
            Ok(line) => Some(line),
            Err(mpsc::RecvTimeoutError::Timeout) => Some(Ok(r#"{"op":"think"}"#.into())),
            Err(mpsc::RecvTimeoutError::Disconnected) => None,
        }
    }))
}
pub fn run(session: Session, llm: bool, idle_ms: Option<u64>) -> Result<()> {
    ensure!(
        idle_ms.is_none_or(|ms| ms >= 50),
        "idle interval must be at least 50ms"
    );
    let Session {
        mut brain,
        cortex,
        path,
    } = session;
    let (tx, rx) = mpsc::sync_channel::<(usize, Context, Monitor)>(2);
    let (results, completed) = mpsc::channel::<(usize, Audit)>();
    let mut latest = 0;
    let offline = Router {
        fast: Box::new(Reflex),
        deep: None,
    };
    // Only the most recent synchronous request remains eligible for a grade.
    let merge = |latest: usize, monitor: &mut Monitor| {
        for (id, audit) in completed.try_iter() {
            if id == latest {
                monitor.record(audit);
            }
        }
    };
    let worker = thread::spawn(move || -> Result<()> {
        for (id, ctx, mut monitor) in rx {
            let speech = match cortex
                .infer(&ctx)
                .and_then(|a| Ok((a.proposal.checked(&ctx)?, a.audit)))
            {
                Ok((p, mut audit)) => {
                    if !ctx.autonomous {
                        audit = monitor.record(audit);
                        let _ = results.send((id, audit.clone()));
                    }
                    json!({"id":id,"phase":"speech","source":cortex.answered_by(&ctx, &audit),"reply":p.reply,"audit":audit})
                }
                Err(e) => json!({"id":id,"phase":"speech","error":format!("{e:#}")}),
            };
            emit(speech)?;
        }
        Ok(())
    });
    for (index, line) in events(idle_ms).enumerate() {
        let line = line?;
        let id = index + 1;
        let start = Instant::now();
        let command = match parse(&line) {
            Ok(cmd) => cmd,
            Err(e) => {
                emit(json!({"id":id,"error":e.to_string()}))?;
                continue;
            }
        };
        let scene = match &command {
            Command::Sense { stimulus } => Some(std::slice::from_ref(stimulus)),
            Command::Scene { items } => Some(items.as_slice()),
            _ => None,
        };
        if let Some(scene) = scene {
            let decision = match brain.wiring.reflex.scene(scene) {
                Ok(d) => d,
                Err(e) => {
                    emit(json!({"id":id,"error":e.to_string()}))?;
                    continue;
                }
            };
            let ns = start.elapsed().as_nanos() as u64;
            emit(json!({"id":id,"phase":"reflex","decision":decision,"elapsed_ns":ns}))?;
        }
        merge(latest, &mut brain.monitor);
        let unresolved = brain.monitor.unresolved;
        let out = match brain.execute(command, &offline) {
            Ok(out) => out,
            Err(e) => {
                emit(json!({"id":id,"error":e.to_string()}))?;
                continue;
            }
        };
        if let Some(turn) = out.turn {
            let ns = start.elapsed().as_nanos() as u64;
            let deferred = llm
                && turn.context.is_some()
                && !turn.audit.as_ref().is_some_and(|a| {
                    a.evidence == Evidence::Exact
                        || matches!(
                            a.route.as_str(),
                            "inquiry" | "recheck" | "story" | "perspective"
                        )
                });
            if turn.context.as_ref().is_some_and(|c| !c.autonomous) {
                latest = id;
                if deferred {
                    brain.monitor.pending = None;
                    brain.monitor.unresolved = unresolved;
                }
            }
            let reply = if deferred { "" } else { &turn.reply };
            let audit = if deferred { None } else { turn.audit };
            emit(
                json!({"id":id,"phase":"limbic","elapsed_ns":ns,"action":turn.action,"policy":turn.decision,"feeling":brain.affect.dominant(),"perspective":brain.experience.tone(),"autonomous":turn.context.as_ref().is_some_and(|c|c.autonomous),"stage":brain.body.stage,"reply":reply,"audit":audit}),
            )?;
            if deferred && let Some(mut ctx) = turn.context {
                // No invented conversation history. Speech is an asynchronous readout only.
                if !ctx.autonomous
                    && let Some(last) = brain.memory.working.last_mut()
                {
                    last.reply.clear();
                }
                ctx.allowed = vec![turn.action];
                if tx.try_send((id, ctx, brain.monitor.clone())).is_err() {
                    emit(json!({"id":id,"phase":"speech","skipped":"model backlog"}))?;
                }
            }
        } else {
            emit(
                json!({"id":id,"phase":"state","minute":brain.body.minute,"stage":brain.body.stage,"transitions":out.transitions,"report":out.report,"plan":out.plan,"probe":out.probe,"attribution":out.attribution,"reach":out.reach,"movement":out.movement}),
            )?;
        }
    }
    drop(tx);
    let finished = worker
        .join()
        .map_err(|_| anyhow::anyhow!("speech worker stopped"))?;
    merge(latest, &mut brain.monitor);
    if let Some(path) = path {
        save(&brain, &path)?;
    }
    finished
}
