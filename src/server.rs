//! Single-writer local console. Only the speech worker can wait for a model
//! in live mode. It never owns the current brain or the checkpoint.
use crate::Session;
use anyhow::{Result, ensure};
use brain::{
    Command, Outcome,
    live::{Live, Request as Utterance, Speech},
};
use serde_json::{Value, json};
use std::{collections::VecDeque, io::Read, sync::mpsc, thread, time::Duration};
use tiny_http::{Header, Method, Request, Response, Server};

struct Lab {
    session: Session,
    enabled: bool,
    live: Live,
    jobs: mpsc::SyncSender<Utterance>,
    lookups: mpsc::SyncSender<Utterance>,
    done: mpsc::Receiver<(u64, Option<u64>, Result<Speech>)>,
    waiting: usize,
    updates: VecDeque<Value>,
}
impl Lab {
    fn new(session: Session, enabled: bool) -> Self {
        let (jobs, queue) = mpsc::sync_channel::<Utterance>(2);
        let (output, done) = mpsc::channel();
        let (lookups, research) = mpsc::sync_channel::<Utterance>(2);
        for queue in [queue, research] {
            let output = output.clone();
            let model = session.cortex.clone();
            thread::spawn(move || {
                for req in queue {
                    let id = req.id();
                    if output
                        .send((id, req.project(), req.speak(&*model)))
                        .is_err()
                    {
                        break;
                    }
                }
            });
        }
        Self {
            lookups,
            session,
            enabled,
            live: Live::default(),
            jobs,
            done,
            waiting: 0,
            updates: VecDeque::new(),
        }
    }
    /// Merge on the main thread. A disconnected tab cannot stop an accepted
    /// answer from being checkpointed. A failed save does not change memory.
    fn harvest(&mut self) {
        while let Ok((id, project, result)) = self.done.try_recv() {
            self.waiting -= 1;
            let update = result
                .and_then(|speech| {
                    let mut event = serde_json::to_value(&speech)?;
                    let mut next = self.session.brain.clone();
                    let mut live = self.live.clone();
                    let accepted = live.receive(&mut next, speech);
                    event["gradable"] = json!(accepted);
                    // A poll may drain several completions together. Attach
                    // the initial judgment while this turn owns the grade.
                    if accepted
                        && next.body.stage == brain::Stage::Awake
                        && next.wiring.access.report
                        && let Some(j) = next.self_model.latest.as_ref().and_then(|a| a.assessment)
                    {
                        event["assessment"] = json!(j);
                    }
                    self.session.commit(next)?;
                    self.live = live;
                    Ok(event)
                })
                .unwrap_or_else(|e| {
                    self.session.brain.notebook.cancel(project);
                    json!({"id":id,"error":format!("{e:#}")})
                });
            if self.updates.len() >= 16 {
                self.updates.pop_front();
            }
            self.updates.push_back(update);
        }
    }
    fn step(&mut self, cmd: Command, live_mode: bool) -> Result<Value> {
        let mut ticket = None;
        let mut skipped = false;
        let out = if !live_mode || !self.enabled {
            ensure!(
                self.waiting == 0 || cmd.read_only(),
                "finish the live speech requests before switching modes"
            );
            self.session.step(cmd)?
        } else {
            let read_only = cmd.read_only();
            let mut next = self.session.brain.clone();
            let mut live = self.live.clone();
            let (out, request) = live.step(&mut next, cmd, true)?;
            if !read_only {
                self.session.commit(next)?;
            }
            self.live = live;
            if let Some(r) = request {
                let id = r.id();
                let sender = if r.research() {
                    &self.lookups
                } else {
                    &self.jobs
                };
                let project = r.project();
                if sender.try_send(r).is_ok() {
                    ticket = Some(id);
                    self.waiting += 1;
                } else {
                    self.session.brain.notebook.cancel(project);
                    skipped = true;
                }
            }
            out
        };
        let mut result = self.view(out);
        result["ticket"] = json!(ticket);
        result["skipped"] = json!(skipped);
        Ok(result)
    }
    fn view(&mut self, out: Outcome) -> Value {
        let mut result = self.session.snapshot(out);
        result["speech"] = json!({"enabled":self.enabled,"waiting":self.waiting,"completed":self.updates.drain(..).collect::<Vec<_>>()});
        result
    }
}
fn run(req: &mut Request, lab: &mut Lab) -> Result<String> {
    let media = matches!(req.url(), "/observe" | "/live/observe");
    let mime = if media {
        "application/octet-stream"
    } else {
        "application/json"
    };
    ensure!(
        req.headers()
            .iter()
            .any(|h| h.field.equiv("Content-Type") && h.value.as_str() == mime),
        "unexpected content type"
    );
    let max = if media { 16 * 1024 * 1024 } else { 16384 };
    let mut data = Vec::new();
    req.as_reader().take(max + 1).read_to_end(&mut data)?;
    ensure!(data.len() <= max as usize, "request too large");
    let mut result = if req.url() == "/updates" {
        if lab.updates.is_empty() {
            return Ok(json!({"waiting":lab.waiting}).to_string());
        }
        lab.view(Outcome::default())
    } else {
        let cmd: Command = if media {
            Command::Sense {
                stimulus: brain::sensors::decode_media(
                    &data,
                    lab.session.brain.sight.encoder.is_some(),
                )?,
            }
        } else {
            serde_json::from_slice(&data)?
        };
        ensure!(
            !matches!(cmd, Command::LabelImage { view: None, .. }),
            "supply the view id with a visual label"
        );
        lab.step(cmd, req.url().starts_with("/live"))?
    };
    let session = &lab.session;
    // Counterfactual forecast, isolated from the live state.
    let mut copy = session.brain.clone();
    let mut series = Vec::<Value>::new();
    for _ in 0..=96 {
        let b = &copy.body;
        series.push(json!([
            b.minute,
            b.adenosine,
            copy.chemistry.melatonin,
            b.sleep_drive,
            b.stage
        ]));
        copy.advance(15);
    }
    result["forecast"] = series.into();
    result["access_report"] = json!(session.brain.introspect());
    Ok(result.to_string())
}
pub fn serve(session: Session, port: u16, enabled: bool) -> Result<()> {
    let server = Server::http(("127.0.0.1", port)).map_err(|e| anyhow::anyhow!("{e}"))?;
    let address = server.server_addr().to_string();
    let localhost = address.replace("127.0.0.1", "localhost");
    println!("Brain lab on http://{address}");
    let mut lab = Lab::new(session, enabled);
    loop {
        let mut req = if lab.waiting == 0 {
            server.recv()?
        } else {
            let request = server.recv_timeout(Duration::from_millis(16))?;
            lab.harvest();
            let Some(req) = request else { continue };
            req
        };
        let valid = req.headers().iter().any(|h| {
            h.field.equiv("Host")
                && [address.as_str(), localhost.as_str()].contains(&h.value.as_str())
        });
        let (status, mime, body) = if !valid {
            (403, "text/plain", "local access only".to_owned())
        } else if req.method() == &Method::Get && req.url() == "/" {
            (
                200,
                "text/html; charset=utf-8",
                include_str!("lab.html").to_owned(),
            )
        } else if req.method() == &Method::Post
            && matches!(
                req.url(),
                "/step" | "/observe" | "/live" | "/live/observe" | "/updates"
            )
        {
            match run(&mut req, &mut lab) {
                Ok(out) => (200, "application/json", out),
                Err(e) => (
                    400,
                    "application/json",
                    json!({"error":format!("{e:#}")}).to_string(),
                ),
            }
        } else {
            (404, "text/plain", "unknown route".to_owned())
        };
        let mut response = Response::from_string(body).with_status_code(status);
        for (key, value) in [
            ("Content-Type", mime),
            ("Cache-Control", "no-store"),
            ("X-Frame-Options", "DENY"),
            (
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            ),
        ] {
            response.add_header(Header::from_bytes(key, value).unwrap());
        }
        if let Err(e) = req.respond(response) {
            eprintln!("client disconnected: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain::{
        Brain, Stimulus,
        cortex::{Context, Cortex, Proposal},
    };
    use std::sync::{Arc, Mutex};
    struct Gated {
        started: mpsc::Sender<()>,
        release: Mutex<mpsc::Receiver<()>>,
    }
    impl Cortex for Gated {
        fn name(&self) -> &str {
            "gated"
        }
        fn propose(&self, ctx: &Context) -> Result<Proposal> {
            self.started.send(())?;
            self.release
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(3))?;
            Ok(Proposal {
                action: ctx.preferred,
                reply: "A delayed reply.".to_owned(),
            })
        }
    }
    fn test_lab() -> (Lab, mpsc::Receiver<()>, mpsc::Sender<()>) {
        let (started, all) = mpsc::channel();
        let (release, held) = mpsc::channel();
        let session = Session {
            brain: Brain::default(),
            path: None,
            cortex: Arc::new(Gated {
                started,
                release: Mutex::new(held),
            }),
        };
        (Lab::new(session, true), all, release)
    }
    fn drain(lab: &mut Lab) {
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while lab.waiting > 0 {
            assert!(std::time::Instant::now() < deadline);
            lab.harvest();
            thread::yield_now();
        }
    }
    fn say() -> Command {
        Command::Say {
            text: "Share a thought about winter.".into(),
        }
    }
    #[test]
    fn only_the_matching_delivered_answer_gets_its_own_confidence_label() {
        for visible in [true, false] {
            let (mut lab, started, release) = test_lab();
            lab.session.brain.wiring.access.report = visible;
            let ask = |s: &str| Command::Say { text: s.into() };
            lab.step(ask("Who wrote Persuasion?"), true).unwrap();
            started.recv_timeout(Duration::from_secs(3)).unwrap();
            lab.step(ask("Who wrote Emma?"), true).unwrap();
            for _ in 0..2 {
                release.send(()).unwrap();
            }
            drain(&mut lab);
            assert_eq!(lab.updates.len(), 2);
            assert_eq!(lab.updates[0]["gradable"], false);
            assert!(lab.updates[0].get("assessment").is_none());
            assert_eq!(lab.updates[1]["gradable"], true);
            // The grade and the completed predictions can arrive in a
            // single response. The grade cannot replace a prediction.
            let v = lab.step(Command::Grade { correct: false }, true).unwrap();
            let done = &v["speech"]["completed"][1];
            if visible {
                assert_eq!(done["assessment"]["level"], "tentative");
                assert_eq!(done["assessment"]["score"], 0.5);
                assert_eq!(v["assessment"]["level"], "rejected");
            } else {
                assert!(done.get("assessment").is_none());
                assert!(v["assessment"].is_null());
            }
        }
    }
    #[test]
    fn lab_executes_alarm_with_a_full_speech_queue() {
        let (mut lab, started, release) = test_lab();
        let first = lab.step(say(), true).unwrap();
        assert_eq!(first["speech"]["waiting"], 1);
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        for _ in 0..2 {
            lab.step(say(), true).unwrap();
        }
        assert_eq!(lab.waiting, 3);
        let alarm = lab
            .step(
                Command::Sense {
                    stimulus: Stimulus {
                        text: "A sudden pain".into(),
                        pain: 0.93,
                        ..Default::default()
                    },
                },
                true,
            )
            .unwrap();
        assert_eq!(alarm["outcome"]["turn"]["reflex"]["kind"], "withdraw");
        assert_eq!(alarm["outcome"]["turn"]["action"], "orient");
        assert_eq!(alarm["skipped"], true);
        assert!(lab.step(say(), false).is_err());
        for _ in 0..3 {
            release.send(()).unwrap();
        }
        drain(&mut lab);
        assert_eq!(lab.updates.len(), 3);
        assert!(lab.updates.iter().all(|x| x["gradable"] == false));
        assert!(lab.session.brain.monitor.pending.is_none());
        assert!(
            lab.session
                .brain
                .memory
                .working
                .iter()
                .all(|e| e.reply.is_empty())
        );
    }
    #[test]
    fn research_does_not_wait_for_a_blocked_language_worker() {
        let (mut lab, started, release) = test_lab();
        lab.step(
            Command::Read {
                title: "Almanac".into(),
                text: "The river freezes each January.".into(),
            },
            true,
        )
        .unwrap();
        lab.step(say(), true).unwrap();
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        let r = lab
            .step(
                Command::Research {
                    question: "When does the river freeze?".into(),
                    public_topic: None,
                    provider: Default::default(),
                },
                true,
            )
            .unwrap();
        assert_eq!(r["speech"]["waiting"], 2);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while lab.waiting == 2 {
            assert!(std::time::Instant::now() < deadline);
            lab.harvest();
            thread::yield_now();
        }
        assert_eq!(lab.waiting, 1);
        assert_eq!(
            lab.updates[0]["audit"]["finding"]["citations"][0]["title"],
            "Almanac"
        );
        assert_eq!(lab.updates[0]["gradable"], true);
        release.send(()).unwrap();
        drain(&mut lab);
        assert_eq!(lab.updates[1]["gradable"], false);
        assert_eq!(lab.session.brain.monitor.pending.unwrap().route, "research");
    }
    #[test]
    fn delayed_reply_is_checkpointed_before_the_next_request() {
        let (mut lab, started, release) = test_lab();
        let path =
            std::env::temp_dir().join(format!("brain-dialogue-{}.brain", std::process::id()));
        lab.session.path = Some(path.clone());
        lab.step(say(), true).unwrap();
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        let initial = crate::load(&path).unwrap();
        assert!(initial.monitor.pending.is_none());
        assert!(initial.memory.working[0].reply.is_empty());
        release.send(()).unwrap();
        drain(&mut lab);
        let complete = crate::load(&path).unwrap();
        assert!(complete.monitor.pending.is_some());
        assert_eq!(complete.memory.working[0].reply, "A delayed reply.");
        assert!(lab.step(Command::Grade { correct: true }, true).is_ok());
        assert!(lab.step(Command::Grade { correct: false }, true).is_err());
        std::fs::remove_file(path).unwrap();
    }
}
