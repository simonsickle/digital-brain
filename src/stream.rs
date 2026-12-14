//! Fast input lane. No model or disk waits on the reflex/limbic path.
use super::{Session, save};
use anyhow::{Result, ensure};
use brain::{
    Command, Stimulus,
    live::{Live, Request, Speech},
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
        Command::Say { text } if brain::Aspect::detect(&text).is_some() => Command::SelfReport {
            aspect: brain::Aspect::detect(&text).unwrap(),
        },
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
    let (tx, rx) = mpsc::sync_channel::<(usize, Request)>(2);
    let (lookups, search) = mpsc::sync_channel::<(usize, Request)>(2);
    let (results, completed) = mpsc::channel::<Result<Speech, Option<u64>>>();
    let mut live = Live::default();
    let workers = [rx, search].map(|rx| {
        let results = results.clone();
        let cortex = cortex.clone();
        thread::spawn(move || -> Result<()> {
            for (id, request) in rx {
                let project = request.project();
                let event = match request.speak(&*cortex) {
                    Ok(speech) => {
                        let mut event = serde_json::to_value(&speech)?;
                        event["id"] = json!(id);
                        event["phase"] = json!("speech");
                        if let Some(j) = speech.assessment() {
                            event["assessment"] = json!(j);
                        }
                        // Enqueue before publishing, so a grade sent immediately
                        // on receipt of the line sees the completed answer.
                        let _ = results.send(Ok(speech));
                        event
                    }
                    Err(e) => {
                        let _ = results.send(Err(project));
                        json!({"id":id,"phase":"speech","error":format!("{e:#}")})
                    }
                };
                emit(event)?;
            }
            Ok(())
        })
    });
    let drain = |live: &mut Live, brain: &mut brain::Brain| {
        for msg in completed.try_iter() {
            match msg {
                Ok(speech) => {
                    live.receive(brain, speech);
                }
                Err(project) => brain.notebook.cancel(project),
            }
        }
    };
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
        drain(&mut live, &mut brain);
        let (out, request) = match live.step(&mut brain, command, llm) {
            Ok(step) => step,
            Err(e) => {
                emit(json!({"id":id,"error":e.to_string()}))?;
                continue;
            }
        };
        if let Some(turn) = out.turn {
            let ns = start.elapsed().as_nanos() as u64;
            let mut event = json!({"id":id,"phase":"limbic","elapsed_ns":ns,"action":turn.action,"policy":turn.decision,"feeling":brain.affect.dominant(),"perspective":brain.experience.tone(),"autonomous":turn.context.as_ref().is_some_and(|c|c.autonomous),"stage":brain.body.stage,"reply":turn.reply,"audit":turn.audit});
            if request.is_none()
                && turn
                    .context
                    .as_ref()
                    .is_some_and(|c| !c.autonomous || c.reconsidering())
                && brain.wiring.access.report
                && brain.body.stage == brain::Stage::Awake
                && let Some(j) = brain.self_model.latest.as_ref().and_then(|a| a.assessment)
            {
                event["assessment"] = json!(j);
            }
            emit(event)?;
            if let Some(request) = request {
                let (sender, reason) = if request.research() {
                    (&lookups, "research backlog")
                } else {
                    (&tx, "model backlog")
                };
                let project = request.project();
                if sender.try_send((id, request)).is_err() {
                    brain.notebook.cancel(project);
                    emit(json!({"id":id,"phase":"speech","skipped":reason}))?;
                }
            }
        } else {
            emit(
                json!({"id":id,"phase":"state","minute":brain.body.minute,"stage":brain.body.stage,"transitions":out.transitions,"report":out.report,"self_report":out.self_report,"tone_report":out.tone_report,"plan":out.plan,"proof":out.proof,"probe":out.probe,"attribution":out.attribution,"reach":out.reach,"movement":out.movement,"causal":out.causal,"reading":out.reading,"study":brain.science.learner()}),
            )?;
        }
    }
    drop(tx);
    drop(lookups);
    let mut finished = Ok(());
    for worker in workers {
        let outcome = worker
            .join()
            .map_err(|_| anyhow::anyhow!("worker stopped"))
            .and_then(|v| v);
        finished = finished.and(outcome);
    }
    drain(&mut live, &mut brain);
    if let Some(path) = path {
        save(&brain, &path)?;
    }
    finished
}
