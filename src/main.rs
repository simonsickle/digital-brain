use anyhow::{Context, Result, bail, ensure};
use brain::{
    Brain, Command, Outcome,
    cortex::{Chat, Cortex, Reflex},
    research::library::{Library, Source},
};
use clap::{Parser, Subcommand};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    sync::Arc,
};
mod adapter;
mod bench;
mod server;
mod stream;

#[derive(Parser)]
#[command(
    version,
    about = "Run a simulated brain with an optional language cortex"
)]
struct Options {
    /// Directory prepared by scripts/reader.sh for local extractive QA
    #[arg(long, global = true)]
    reader: Option<PathBuf>,
    /// Read a local reference index when researching an unresolved question
    #[arg(long, global = true)]
    library: Option<PathBuf>,
    /// Directory prepared by scripts/vision.sh for learning visual categories
    #[arg(long, global = true)]
    vision: Option<PathBuf>,
    /// Permit fixed search providers for explicitly supplied public topics
    #[arg(long, global = true)]
    web: bool,
    /// One-use Wikipedia topic for matching questions, up to eight
    #[arg(long, global = true, requires = "web")]
    topic: Vec<String>,
    /// Enable bounded updates of the local Qwen adapter
    #[arg(long, global = true)]
    plastic: bool,
    /// Grow neural pathways from outcomes. A new brain starts with this on in
    /// chat, live, stream and serve. A saved brain keeps its own setting.
    #[arg(long, global = true, value_name = "on|off")]
    learn: Option<Switch>,
    /// Optional local expression observer fitted by scripts/tone.sh
    #[arg(long, global = true)]
    tone_model: Option<PathBuf>,
    /// Override reflex and limbic parameters with a JSON file
    #[arg(long, global = true)]
    wiring: Option<PathBuf>,
    /// Persist local memories after each command (plaintext JSON)
    #[arg(long, global = true)]
    state: Option<PathBuf>,
    /// Route questions and complex tasks to a second, larger local model
    #[arg(long, global = true)]
    deep: bool,
    /// Ask the bundled 4B model for concise factual answers with confidence. Enables --deep.
    #[arg(long, global = true)]
    brief_facts: bool,
    /// Ask for a brief second opinion on uncertain fast fact answers. Enables both servers.
    #[arg(long,global=true,conflicts_with_all=["brief_facts","full_context","plain"])]
    review_facts: bool,
    /// Screen explicit choices locally before calling the larger model. Enables both servers.
    #[arg(long,global=true,conflicts_with_all=["full_context","plain"])]
    cascade: bool,
    /// Include all signals in fast model requests
    #[arg(long, global = true)]
    full_context: bool,
    /// Enable the chat completions backend instead of deterministic reflexes
    #[arg(long, global = true)]
    llm: bool,
    #[arg(
        long,
        global = true,
        env = "BRAIN_ENDPOINT",
        default_value = "http://127.0.0.1:8099/v1/chat/completions"
    )]
    endpoint: String,
    #[arg(long, global = true, env = "BRAIN_MODEL", default_value = "qwen")]
    model: String,
    /// Omit response_format for servers without schema support
    #[arg(long, global = true)]
    plain: bool,
    #[command(subcommand)]
    mode: Option<Mode>,
}
#[derive(Clone, Copy, PartialEq, clap::ValueEnum)]
enum Switch {
    On,
    Off,
}
#[derive(Subcommand)]
enum Mode {
    /// Interactive experiments and bounded neural edits
    Repl(brain::repl::Options),
    /// Line-oriented conversation
    Chat,
    /// Fit three-way expressed tone on local GoEmotions-format examples
    TrainTone {
        train: PathBuf,
        development: PathBuf,
        output: PathBuf,
    },
    /// Evaluate a loaded tone model on a separate TSV split
    ScoreTone { data: PathBuf },
    /// Generate Qwen adapter bases in this directory
    Adapters { directory: PathBuf },
    /// Build a new read-only reference index from articles on standard input
    Index {
        output: PathBuf,
        /// Import BEIR DBpedia passages. For your own articles, omit this.
        #[arg(long)]
        dbpedia: bool,
    },
    /// Search a reference index locally and show the highest ranked articles
    Find {
        index: PathBuf,
        query: String,
        #[arg(long, default_value_t = 5)]
        limit: usize,
        /// Look up a name instead of ranking passages by word relevance
        #[arg(long)]
        title: bool,
        /// Combine title and word search for a natural language question
        #[arg(long, conflicts_with = "title")]
        question: bool,
        /// Look for an explicit opening definition and include its exact wording
        #[arg(long,conflicts_with_all=["title","question","limit"])]
        definition: bool,
    },
    /// Autonomous cycles without user messages
    Live {
        #[arg(long, default_value_t = 12)]
        steps: u32,
        #[arg(long, default_value_t = 15)]
        minutes: u32,
        #[arg(long, default_value_t = 0)]
        interval_ms: u64,
    },
    /// Process a local PNG, JPEG, PNM or WAV file
    Observe {
        file: PathBuf,
        /// Teach this view after recording the initial prediction
        #[arg(long)]
        label: Option<String>,
    },
    /// Print effective decision parameters as JSON
    Wiring,
    /// Emit reflex and limbic events immediately. Speech runs on a separate worker.
    Stream {
        /// Think after this many quiet milliseconds (minimum 50, default off)
        #[arg(long)]
        idle_ms: Option<u64>,
    },
    /// Benchmark local decision time in nanoseconds
    Bench {
        #[arg(long, default_value_t = 50000)]
        samples: usize,
    },
    /// One command per line, one JSON result per line
    Run,
    /// Demonstrate emotional conditioning, sleep and recall
    Demo,
    /// Open the interactive lab on loopback
    Serve {
        #[arg(long, default_value_t = 3030)]
        port: u16,
    },
}
struct Session {
    brain: Brain,
    cortex: Arc<dyn Cortex + Sync>,
    path: Option<PathBuf>,
}
fn load(path: &Path) -> Result<Brain> {
    let file = fs::File::open(path)?;
    ensure!(file.metadata()?.len() < 8 * 1024 * 1024, "state too large");
    let b: Brain = serde_json::from_reader(io::BufReader::new(file))?;
    ensure!(b.version == 1, "unsupported state version");
    b.reader.validate()?;
    b.circuit.validate()?;
    b.self_model.validate()?;
    if let Some(trace) = &b.appraisal {
        trace.validate(b.body.minute)?;
    }
    b.notebook.validate()?;
    ensure!(
        b.monitor
            .pending
            .as_ref()
            .and_then(|a| a.likelihood)
            .is_none_or(brain::confidence::ReplyLikelihood::valid),
        "invalid reply likelihood"
    );
    ensure!(
        b.monitor
            .pending
            .as_ref()
            .and_then(|a| a.ambiguity)
            .is_none_or(|v| (0.0..=1.0).contains(&v.probability)),
        "invalid question ambiguity"
    );
    if let Some(a) = &b.monitor.pending
        && let Some(review) = a.fact_review
    {
        ensure!(review.valid(a), "invalid fact comparison");
    }
    if let Some(f) = b.monitor.pending.as_ref().and_then(|v| v.finding.as_ref()) {
        f.validate()?;
    }
    b.science.validate()?;
    ensure!(
        b.body.minute < u64::MAX / 2
            && b.body.phase_minutes <= b.body.minute
            && b.body.sleep_minutes <= b.body.minute,
        "invalid clock"
    );
    ensure!(
        b.memory.working.len() <= 7
            && b.memory.episodic.len() < 64
            && b.memory.long_term.len() <= 128,
        "invalid memory size"
    );
    b.memory.validate(b.body.minute)?;
    b.learning.validate(b.body.minute)?;
    Ok(b)
}
fn save(b: &Brain, path: &Path) -> Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}.tmp", std::process::id()));
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(&tmp)?;
    let result = (|| -> Result<()> {
        {
            let mut writer = io::BufWriter::new(&mut f);
            serde_json::to_writer(&mut writer, b)?;
            writer.flush()?;
        }
        ensure!(
            f.metadata()?.len() < 8 * 1024 * 1024,
            "state too large to reload"
        );
        f.sync_all()?;
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}
impl Session {
    fn commit(&mut self, next: Brain) -> Result<()> {
        if let Some(path) = &self.path {
            save(&next, path).context("saving state")?;
        }
        self.brain = next;
        Ok(())
    }
    fn step(&mut self, cmd: Command) -> Result<Outcome> {
        let read_only = cmd.read_only();
        let mut next = self.brain.clone();
        let out = next.execute(cmd, &*self.cortex)?;
        if !read_only {
            self.commit(next)?;
        }
        Ok(out)
    }
    fn snapshot(&self, out: Outcome) -> Value {
        let (reader, web) = self.cortex.resources();
        let visible =
            self.brain.body.stage == brain::Stage::Awake && self.brain.wiring.access.report;
        // The lab gets labels, counts and the current comparison. Prototypes
        // and crop fingerprints belong to the local checkpoint only.
        let public;
        let brain = if self.brain.sight.is_empty() {
            &self.brain
        } else {
            public = Brain {
                sight: Default::default(),
                ..self.brain.clone()
            };
            &public
        };
        json!({
            "brain":brain, "outcome":out,
            "visual_memory":self.brain.sight.concepts.inventory(),
            "view":visible.then(||self.brain.sight.current()).flatten(),
            "assessment":visible.then(|| self.brain.assessment()).flatten(),
            "clarification_titles":self.brain.clarification_titles(),
            "focus_question":visible.then(|| self.brain.notebook.focus().map(|g| &g.question)).flatten(),
            "focus_interest":visible.then(||self.brain.notebook.focus().map(|g|g.interest())).flatten(),
            "clarification_interest":visible.then(||self.brain.clarification_interest()).flatten(),
            "familiarity":visible.then(||self.brain.familiarity()).flatten(),
            "search_history":visible.then(||self.brain.notebook.next_history()).flatten(),
            "discovery":visible.then(||self.brain.notebook.discovery().map(|d|json!({
                "minute":d.minute,"kind":d.kind,"expected_support":d.expected(),"found":d.found,
                "interest":d.interest,"prediction_error":d.prediction_error(),"dopamine_pulse":d.dopamine_pulse()
            }))).flatten(),
            "resources":{"listener":self.brain.listener.is_some(),"reader":reader,"vision":self.brain.sight.encoder.is_some(),"web":web,"investigating":self.brain.notebook.pending(),"library":self.brain.notebook.library().map(|lib|lib.stats().entries)},
            "backend":self.cortex.name(),"plastic":self.brain.agency.plastic,
            "tone":self.brain.experience.tone(),"blend":self.brain.experience.blend(),"adapter_actions":brain::PLASTIC_ACTIONS
        })
    }
    fn json(&mut self, cmd: Command) -> Result<Value> {
        let out = self.step(cmd)?;
        Ok(self.snapshot(out))
    }
    fn show(&mut self, cmd: Command) -> Result<()> {
        let autonomous = matches!(cmd, Command::Think);
        let teaching = matches!(cmd, Command::TeachRule { .. } | Command::Vocabulary { .. });
        let out = self.step(cmd)?;
        if let Some(labels) = &out.visual_memory {
            println!("  Visual memory · {}", serde_json::to_string(labels)?);
        }
        if teaching {
            let r = &self.brain.reader;
            println!(
                "  Rule reader · {} saved names · {} saved properties · {} lessons. Submit the notes again to use this reading.",
                r.vocabulary.names.len(),
                r.vocabulary.properties.len(),
                r.corrections
            );
        }
        for t in out.transitions {
            println!("  {}  → {:?}", clock(t.minute), t.stage);
        }
        if let Some(arms) = out.probe {
            for arm in arms {
                println!(
                    "  {} · {} / {} selections · {} reports · mean boost {:.1}%",
                    arm.name,
                    arm.hits,
                    arm.trials.len(),
                    arm.reports,
                    100. * arm.mean_gain
                );
            }
        }
        if let Some(r) = out.tone_report {
            println!("  {}", serde_json::to_string_pretty(&r)?);
        }
        if let Some(r) = out.reach {
            println!(
                "  Reach {} · target {:+.2} · command {:+.2} · prediction {:+.2}",
                r.id, r.target, r.command, r.prediction
            );
        }
        if let Some(m) = out.movement {
            println!(
                "  {}\n  Position {:+.2} · common cause {:.0}% · control {:.0}% · goal match {:.0}%",
                m.description(),
                m.estimate,
                100. * m.common_cause,
                100. * m.control,
                100. * m.goal_match
            );
        }
        if let Some(result) = out.causal {
            println!("  {}", serde_json::to_string_pretty(&result)?);
        }
        if let Some(result) = out.causal_text {
            println!("  {}", result.response());
        }
        if let Some(result) = out.reading {
            println!("  {}", serde_json::to_string_pretty(&result)?);
        }
        if let Some(study) = self.brain.science.learner() {
            if study.contradicted() {
                println!("  The observation conflicted with all candidate models.");
            } else {
                println!(
                    "  Study · {} completed · {:?}",
                    study.completed(),
                    study.beliefs().collect::<Vec<_>>()
                );
            }
        }
        if let Some(proof) = out.proof {
            println!("  {}", serde_json::to_string_pretty(&proof)?);
        }
        if let Some(plan) = out.plan {
            println!("  {}", plan.summary());
        }
        if let Some(r) = out.attribution {
            println!(
                "  [estimated source · {} matches] {}",
                r.matches, r.description
            );
        }
        if let Some(r) = out.self_report {
            println!("  {}", r.description);
        }
        if let Some(r) = out.report {
            println!("  [simulated report] {}", r.description);
            for note in r.uncertainty {
                println!("  {note}");
            }
        }
        if let Some(t) = out.turn {
            if let Some(a) = &t.audit {
                println!("  {} · {:?} · {} model calls", a.route, a.evidence, a.calls);
                if let Some(translation) = &a.translation {
                    println!("  {}", serde_json::to_string(translation)?);
                }
                if let Some(f) = &a.finding {
                    if let Some(chain) = &f.chain {
                        println!("  First · {}", chain.first_question);
                        if let Some(q) = &chain.follow_up {
                            println!("  Follow-up · {q}");
                        }
                    }
                    for (i, s) in f.citations.iter().enumerate() {
                        println!(
                            "  [{}] {:?} · {} · {}",
                            i + 1,
                            s.origin,
                            s.title,
                            s.url.as_deref().unwrap_or("local")
                        );
                        println!("      “{}”", s.quote);
                        if let Some(recheck) = &s.recheck {
                            println!(
                                "      First estimate {:.0}%. Same span on “{}”",
                                100. * recheck.initial_estimate,
                                recheck.question
                            );
                        }
                        if s.indirect {
                            println!("      Linked source. Follow-up needed.");
                        }
                    }
                    for link in &f.connections {
                        println!(
                            "  [{}] mentions [{}] in “{}”",
                            link.from + 1,
                            link.to + 1,
                            link.quote
                        );
                    }
                }
                for check in &a.checks {
                    println!("  {check}");
                }
            }
            if let Some(w) = t.warning {
                eprintln!("Model fallback: {w}");
            }
            println!("  [{} · {:?}] {}", t.source, t.action, t.reply);
            if !autonomous
                && self.brain.wiring.access.report
                && self.brain.body.stage == brain::Stage::Awake
                && let Some(j) = self.brain.assessment()
            {
                println!("  {}", j.describe());
                if let Some(f) = self.brain.familiarity() {
                    println!("  {}", f.describe());
                }
                if let Some(risk) = self
                    .brain
                    .self_model
                    .latest
                    .as_ref()
                    .and_then(|a| a.ambiguity)
                    .filter(|r| r.flagged())
                {
                    println!("  {}", risk.describe());
                    if let Some(level) = self.brain.clarification_interest() {
                        println!(
                            "  Interest in clarifying the question · {:.0}%",
                            100. * level
                        );
                    }
                }
            }
            if autonomous {
                let a = &self.brain.agency;
                println!(
                    "  {} · reward {:+.3} · dopamine pulse {:+.3} · updates {}",
                    a.last_outcome, a.reward.total, a.reward.dopamine_pulse, a.adapter.updates
                );
            }
            if let Some(c) = t.context
                && !c.recalled.is_empty()
            {
                println!("  recalled {:?}", c.recalled);
            }
        }
        let b = &self.brain;
        let d = &b.body;
        println!(
            "{} {:?} · {} · drive {:.2} · melatonin {:.2} · pulse {:.0} · control {:.2} · memories {}/{}/{}",
            clock(d.minute),
            d.stage,
            b.affect.dominant(),
            d.sleep_drive,
            b.chemistry.melatonin,
            d.heart_bpm,
            b.control,
            b.memory.working.len(),
            b.memory.episodic.len(),
            b.memory.long_term.len()
        );
        Ok(())
    }
}
fn clock(t: u64) -> String {
    format!("D{} {:02}:{:02}", 1 + t / 1440, t % 1440 / 60, t % 60)
}
fn parse_with_vision(line: &str) -> Result<Command> {
    if let Some(path) = line.strip_prefix("/observe ") {
        return Ok(Command::Sense {
            stimulus: brain::sensors::capture(Path::new(path))?,
        });
    }
    parse(line)
}
fn parse(line: &str) -> Result<Command> {
    let (verb, arg) = line.split_once(' ').unwrap_or((line, ""));
    Ok(match verb {
        "/time" => Command::Advance {
            minutes: arg.parse()?,
        },
        "/pick" => {
            let mut parts = arg.split('|').map(str::trim);
            let stem = parts.next().unwrap_or_default();
            Command::Say {
                text: brain::choice::question(stem, &parts.collect::<Vec<_>>())?,
            }
        }
        "/goal" => Command::Goal { text: arg.into() },
        "/grade" => Command::Grade {
            correct: match arg {
                "correct" => true,
                "wrong" => false,
                _ => bail!("expected correct or wrong"),
            },
        },
        "/reward" => Command::Feedback {
            reward: arg.parse()?,
        },
        "/light" => Command::Light {
            level: if arg == "auto" {
                None
            } else {
                Some(arg.parse()?)
            },
        },
        "/care" => Command::Care {
            action: serde_json::from_value(json!(arg))?,
        },
        "/sense" => Command::Sense {
            stimulus: serde_json::from_str(arg)?,
        },
        "/report" => Command::Report,
        "/read" => {
            let (title, text) = arg.split_once('|').context("/read TITLE | TEXT")?;
            Command::Read {
                title: title.trim().into(),
                text: text.trim().into(),
            }
        }
        "/forget" => Command::ForgetReference { title: arg.into() },
        "/clear-research" => Command::ClearResearch,
        "/dismiss" => Command::Dismiss {
            question: arg.into(),
        },
        "/research" | "/pursue" | "/wiki" | "/papers" => {
            let (public_topic, question) = if matches!(verb, "/wiki" | "/papers") {
                let (topic, q) = arg
                    .split_once('|')
                    .context("use a public topic, | and the private question")?;
                (Some(topic.trim().to_owned()), q.trim())
            } else {
                (None, arg.trim())
            };
            let provider = if verb == "/papers" {
                brain::research::Provider::EuropePmc
            } else {
                brain::research::Provider::Wikipedia
            };
            if verb == "/pursue" {
                Command::Pursue {
                    question: question.into(),
                    public_topic,
                    provider,
                }
            } else {
                Command::Research {
                    question: question.into(),
                    public_topic,
                    provider,
                }
            }
        }
        "/self" => Command::SelfReport {
            aspect: if arg.is_empty() {
                brain::Aspect::Overview
            } else {
                serde_json::from_value(json!(arg))?
            },
        },
        "/know" => Command::Know {
            question: arg.into(),
        },
        "/tone" => Command::Tone { text: arg.into() },
        "/source" => Command::Source { text: arg.into() },
        "/reach" => {
            let (target, rig) = match arg.split_once(' ') {
                Some((t, settings)) => (t, serde_json::from_str(settings)?),
                None => (arg, Default::default()),
            };
            Command::Reach {
                target: target.parse()?,
                rig: Some(rig),
            }
        }
        "/contact" => Command::Contact {
            observation: serde_json::from_str(arg)?,
        },
        "/predict" => Command::Reach {
            target: arg.parse()?,
            rig: None,
        },
        "/probe" => Command::Probe {
            mask: if arg.is_empty() { 0.20 } else { arg.parse()? },
            seed: 0,
        },
        "/why-cause" => Command::CausalText {
            story: Box::new(brain::causal::reading::Narrative::from_text(arg)?),
            model: None,
        },
        "/causal" => Command::Causal {
            case: serde_json::from_str(arg)?,
        },
        "/end-study" => Command::EndStudy,
        "/prove" | "/vocab" | "/teach" | "/study" | "/result" => {
            let op = match verb {
                "/vocab" => "vocabulary",
                "/teach" => "teach_rule",
                "/study" => "study",
                "/result" => "trial_result",
                _ => "prove",
            };
            let mut p: Value = serde_json::from_str(arg)?;
            p.as_object_mut()
                .context("expected a JSON object")?
                .insert("op".into(), json!(op));
            serde_json::from_value(p)?
        }
        "/plan" => Command::Plan {
            problem: serde_json::from_str(arg)?,
        },
        "/attend" => Command::Attend {
            channel: if arg == "auto" {
                None
            } else {
                Some(serde_json::from_value(json!(arg))?)
            },
        },
        "/imagine" => Command::Imagine {
            text: arg.into(),
            vividness: 1.,
        },
        "/scene" => Command::Scene {
            items: serde_json::from_str(arg)?,
        },
        "/think" => Command::Think,
        "/rollback" => Command::Rollback,
        "/observe" => Command::Sense {
            stimulus: brain::sensors::read(Path::new(arg))?,
        },
        "/label" => Command::LabelImage {
            label: arg.to_owned(),
            view: None,
        },
        "/visual-memory" => Command::VisualMemory,
        "/forget-label" => Command::ForgetImage {
            label: arg.to_owned(),
        },
        "/status" => Command::Status,
        _ if verb.starts_with('/') => bail!("unknown command"),
        _ => Command::Say { text: line.into() },
    })
}
fn main() -> Result<()> {
    let opts = Options::parse();
    let mut brain = match &opts.state {
        Some(p) if p.try_exists()? => load(p).context("loading state")?,
        _ => {
            let mut brain = Brain::default();
            // Experiments through run, repl and bench start from fixed wiring.
            brain.circuit.set_learning(matches!(
                opts.mode,
                None | Some(
                    Mode::Chat | Mode::Live { .. } | Mode::Stream { .. } | Mode::Serve { .. }
                )
            ));
            brain
        }
    };
    if let Some(learn) = opts.learn {
        brain.circuit.set_learning(learn == Switch::On);
    }
    if let Some(path) = opts.wiring {
        brain.wiring = serde_json::from_reader(fs::File::open(path)?)?;
    }
    brain.wiring.validate()?;
    if let Some(path) = opts.library {
        brain.notebook.attach_library(Some(Arc::new(
            Library::open(&path).context("opening --library index")?,
        )));
    }
    let parse: fn(&str) -> Result<Command> = if let Some(path) = opts.vision {
        brain.sight.encoder = Some(Arc::new(
            brain::vision::Encoder::load(&path)
                .context("preparing vision, run scripts/vision.sh first")?,
        ));
        parse_with_vision
    } else {
        parse
    };
    if let Some(path) = opts.tone_model {
        brain.listener = Some(Arc::new(
            brain::social::Listener::load(&path).context("loading local tone weights")?,
        ));
    }
    brain.agency.plastic = opts.plastic;
    ensure!(
        brain
            .agency
            .adapter
            .coefficients
            .iter()
            .all(|v| (-3.0..=3.0).contains(v)),
        "invalid adapter"
    );
    let use_deep = opts.deep || opts.cascade || opts.brief_facts || opts.review_facts;
    let enabled = opts.llm || use_deep;
    if opts.plastic && enabled {
        ensure!(
            opts.model == "qwen",
            "plastic mode requires the pinned Qwen server"
        );
        Chat::check_adapters(&opts.endpoint)?;
    }
    let fast: Box<dyn Cortex + Sync> = if enabled {
        let mut model = Chat::new(opts.endpoint, opts.model, !opts.plain)?;
        model.detailed = opts.full_context;
        if opts.cascade {
            model.enable_choice_screen()?;
        }
        if opts.review_facts {
            model.enable_fact_screen()?;
        }
        Box::new(model)
    } else {
        Box::new(Reflex)
    };
    let deep = if use_deep {
        let mut model = Chat::new(
            "http://127.0.0.1:8101/v1/chat/completions".into(),
            "deep".into(),
            true,
        )?;
        model.detailed = true;
        if opts.brief_facts || opts.review_facts {
            model.study_facts(brain::cortex::FactProfile::Quiz)?;
        }
        Some(model)
    } else {
        None
    };
    let reader = opts
        .reader
        .as_deref()
        .map(brain::research::reader::Extractor::load)
        .transpose()
        .context("preparing local reader, run scripts/reader.sh first")?;
    for t in &opts.topic {
        brain.notebook.allow_once(brain::research::Permission::new(
            t,
            brain::research::Provider::Wikipedia,
        )?)?;
    }
    let enabled = enabled || opts.web || reader.is_some();
    let cortex = Arc::new(brain::research::Equipped {
        inner: Box::new(brain::reason::Router { fast, deep }),
        reader,
        web: opts.web.then(brain::research::Web::default),
    });
    let mut session = Session {
        brain,
        cortex,
        path: opts.state,
    };
    match opts.mode.unwrap_or(Mode::Chat) {
        Mode::Repl(options) => {
            brain::repl::run(options, session.brain, &*session.cortex, parse, load, |b| {
                if let Some(path) = &session.path {
                    save(b, path)?;
                }
                Ok(())
            })?
        }
        Mode::TrainTone {
            train,
            development,
            output,
        } => {
            use brain::social::{
                Listener,
                train::{evaluate, load_tsv},
            };
            let train = load_tsv(&train)?;
            let development = load_tsv(&development)?;
            let model = Listener::fit(&train, &development)?;
            model.save_new(&output)?;
            println!(
                "{}",
                json!({"trained":train.len(),"development":evaluate(&model,&development)})
            );
        }
        Mode::ScoreTone { data } => {
            use brain::social::train::{evaluate, load_tsv};
            let listener = session
                .brain
                .listener
                .as_ref()
                .context("use --tone-model FILE to load a listener")?;
            println!("{}", evaluate(listener, &load_tsv(&data)?));
        }
        Mode::Adapters { directory } => adapter::write(&directory)?,
        Mode::Index { output, dbpedia } => {
            let source = if dbpedia {
                Source::Dbpedia
            } else {
                Source::Local
            };
            let stats = Library::build(io::stdin().lock(), &output, source)?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }
        Mode::Find {
            index,
            query,
            limit,
            title,
            question,
            definition,
        } => {
            let library = Library::open(&index)?;
            let response = if definition {
                let found = library.definitions(&query)?.map(|s| {
                    json!({
                        "examined":s.examined,
                        "capital":s.capital,
                        "definitions":s.definitions.iter().map(|d|json!({
                            "id":d.article().id,"title":d.article().title,
                            "answer":d.answer(),"statement":d.statement()
                        })).collect::<Vec<_>>()
                    })
                });
                serde_json::to_string_pretty(&found)?
            } else if question {
                serde_json::to_string_pretty(&library.passages(&query, limit)?)?
            } else if title {
                serde_json::to_string_pretty(&library.titles(&query, limit)?)?
            } else {
                serde_json::to_string_pretty(&library.search(&query, limit)?)?
            };
            if let Err(e) = writeln!(io::stdout().lock(), "{response}")
                && e.kind() != io::ErrorKind::BrokenPipe
            {
                return Err(e.into());
            }
        }
        Mode::Observe { file, label } => {
            ensure!(
                label.is_none() || session.brain.sight.encoder.is_some(),
                "use --vision DIRECTORY to teach a label"
            );
            let stimulus = if session.brain.sight.encoder.is_some() {
                brain::sensors::capture(&file)?
            } else {
                brain::sensors::read(&file)?
            };
            ensure!(
                label.is_none() || stimulus.frame.is_some(),
                "a label requires an image"
            );
            session.show(Command::Sense { stimulus })?;
            if let Some(label) = label {
                session.show(Command::LabelImage { label, view: None })?;
            }
        }
        Mode::Wiring => println!("{}", serde_json::to_string_pretty(&session.brain.wiring)?),
        Mode::Live {
            steps,
            minutes,
            interval_ms,
        } => {
            ensure!(
                steps > 0 && (1..=1440).contains(&minutes),
                "expected nonzero steps and 1–1440 minutes"
            );
            for i in 0..steps {
                if i > 0 && interval_ms > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(interval_ms));
                }
                session.show(Command::Think)?;
                if minutes > 1 {
                    session.step(Command::Advance {
                        minutes: minutes - 1,
                    })?;
                }
            }
        }
        Mode::Stream { idle_ms } => stream::run(session, enabled, idle_ms)?,
        Mode::Bench { samples } => bench::run(session.brain, samples)?,
        Mode::Run => {
            let mut output = io::stdout().lock();
            for line in io::stdin().lock().lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let result = serde_json::from_str(&line)
                    .map_err(anyhow::Error::from)
                    .and_then(|c| session.json(c))
                    .unwrap_or_else(|e| json!({"error":format!("{e:#}")}));
                // Formatting straight into the line buffer costs a system
                // call for every kilobyte of the state.
                let result = format!("{result}\n");
                if let Err(error) = output.write_all(result.as_bytes()) {
                    if error.kind() == io::ErrorKind::BrokenPipe {
                        break;
                    }
                    return Err(error.into());
                }
            }
        }
        Mode::Serve { port } => server::serve(session, port, enabled)?,
        Mode::Demo => {
            for line in include_str!("../scripts/demo.jsonl").lines() {
                println!("\n{line}");
                session.show(serde_json::from_str(line)?)?;
            }
        }
        Mode::Chat => {
            println!(
                "Cortex: {} · /time MIN · /light 0..1|auto · /goal TEXT · /grade correct|wrong · /reward -1..1 · /care eat|drink|soothe|rest · /sense JSON · /scene JSON · /attend CHANNEL|auto · /imagine TEXT · /plan JSON · /prove JSON · /vocab JSON · /teach JSON · /causal JSON · /why-cause GRAPH | RATES | QUESTION · /study JSON · /result JSON · /end-study · /probe MASK · /source TEXT · /reach TARGET [JSON] · /predict TARGET · /contact JSON · /report · /self [choice|learning|confidence|calibration|gaps|intent|curiosity|feelings] · /know QUESTION · /tone TEXT · /pick QUESTION | OPTION | OPTION · /read TITLE | TEXT · /research QUESTION · /pursue QUESTION · /dismiss QUESTION · /wiki TOPIC | QUESTION · /papers TOPIC | QUESTION · /think · /rollback · /status · /inspect · /quit",
                session.cortex.name()
            );
            session.show(Command::Status)?;
            loop {
                print!("> ");
                io::stdout().flush()?;
                let mut line = String::new();
                if io::stdin().read_line(&mut line)? == 0 {
                    break;
                }
                match line.trim() {
                    "" => continue,
                    "/quit" => break,
                    "/inspect" => println!("{}", serde_json::to_string_pretty(&session.brain)?),
                    text => {
                        if let Err(e) = parse(text).and_then(|c| session.show(c)) {
                            eprintln!("{e:#}");
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
