use brain::{
    Aspect, Brain, Command, ConfidenceLevel, Stage,
    cortex::{Context, Cortex, Proposal, Reflex},
    live::Live,
    research::{
        Equipped, Origin, Permission, Provider, Verdict,
        library::{Library, Source},
        reader::Extractor,
    },
};
use std::{fs, path::Path, sync::Arc};
const Q: &str = "Where was the telescope built?";
const GUESS: &str = "I think it was London.";
const DATA: &str = r#"{"title":"Archive","text":"The telescope was built in Marseille in 1924.","url":"https://invalid.example/"}"#;
const EMPTY: &str = r#"{"title":"Orchard","text":"Apples grow on trees."}"#;
struct Guess;
impl Cortex for Guess {
    fn name(&self) -> &str {
        "guess"
    }
    fn propose(&self, c: &Context) -> anyhow::Result<Proposal> {
        Ok(Proposal {
            action: c.preferred,
            reply: GUESS.into(),
        })
    }
}
fn lib(data: &str, source: Source) -> Arc<Library> {
    let thread = std::thread::current();
    let file = std::env::temp_dir().join(format!(
        "private-{}-{}.idx",
        std::process::id(),
        thread.name().unwrap()
    ));
    Library::build(data.as_bytes(), &file, source).unwrap();
    let l = Library::open(&file).unwrap();
    fs::remove_file(&file).unwrap();
    Arc::new(l)
}
fn mounted(data: &str) -> Brain {
    let mut brain = Brain::default();
    brain
        .notebook
        .attach_library(Some(lib(data, Source::Local)));
    brain
}
fn say(q: &str) -> Command {
    Command::Say { text: q.into() }
}
fn query(q: &str) -> Command {
    Command::Research {
        question: q.into(),
        public_topic: None,
        provider: Provider::Wikipedia,
    }
}

#[test]
fn the_answer_article_can_settle_a_capital_question_without_a_reader() {
    use brain::confidence::Basis;
    const Q: &str = "What is the capital of Ória?";
    let data = r#"{"title":"Capital of Ória","text":"Read about the capital of Ória here."}
{"title":"Oria City","text":"Oria City is the capital of Ória County."}
{"title":"Éva","text":"Éva (formerly Eve) is the capital and largest city of Ória. The river runs north."}
{"title":"The valley","text":"The valley is the former capital of Ória."}"#;
    let mut brain = mounted(data);
    let result = brain.execute(query(Q), &Reflex).unwrap().turn.unwrap();
    assert_eq!(result.audit.unwrap().calls, 0);
    let f = brain.notebook.latest().unwrap();
    assert_eq!(f.verdict, Verdict::Supported);
    assert_eq!(f.citations.len(), 1);
    let c = &f.citations[0];
    assert_eq!(c.title, "Éva");
    assert_eq!(c.answer.as_deref(), Some("Éva"));
    assert!(c.quote.contains("the capital and largest city of Ória."));
    assert!(c.exact.is_none() && c.margin.is_none() && c.url.is_none());
    assert!(!f.notes.iter().any(|s| s.contains("quotations only")));
    assert_eq!(brain.assessment().unwrap().basis, Basis::Statement);
    assert_eq!(brain.assessment().unwrap().score, Some(0.84));
    brain.notebook.validate().unwrap();
    let alt = r#"{"title":"Rila","text":"Rila is the capital city of Ória."}"#;
    let mut conflict = mounted(&format!("{data}\n{alt}"));
    conflict.execute(query(Q), &Reflex).unwrap();
    let f = conflict.notebook.latest().unwrap();
    assert_eq!(f.citations.len(), 2);
    assert_eq!(f.verdict, Verdict::Conflict);
    assert_eq!(conflict.assessment().unwrap().score, None);
    conflict.notebook.validate().unwrap();
}

#[test]
fn other_roles_can_suggest_a_source_but_do_not_inherit_capital_confidence() {
    let mut brain = mounted(r#"{"title":"Rae","text":"Rae is the director of The Mission."}"#);
    brain
        .execute(query("Who is the director of The Mission?"), &Reflex)
        .unwrap();
    let f = brain.notebook.latest().unwrap();
    assert_eq!(f.verdict, Verdict::Related);
    assert!(f.citations[0].answer.is_none());
    assert!(f.notes.iter().any(|s| s.contains("possible definition")));
    assert!(brain.assessment().unwrap().score.is_none());
    brain.notebook.validate().unwrap();
}
fn look(b: &mut Brain, cortex: &dyn Cortex) {
    let before = b.notebook.findings().len();
    for _ in 0..8 {
        b.think(cortex).unwrap();
        if b.notebook.findings().len() > before {
            return;
        }
    }
    panic!("question was never examined");
}

#[test]
fn one_independent_check_survives_sleep_and_does_not_borrow_a_public_topic() {
    let mut brain = mounted(DATA);
    let guess = brain.execute(say(Q), &Guess).unwrap().turn.unwrap();
    assert_eq!(guess.reply, GUESS);
    assert_eq!(
        brain.assessment().unwrap().level,
        ConfidenceLevel::Tentative
    );
    assert_eq!(brain.notebook.ready(), 1);
    assert!(
        brain
            .self_report(Aspect::Curiosity, None)
            .description
            .contains("local reference")
    );
    brain.advance(1500);
    assert_eq!(brain.body.stage, Stage::Awake);
    brain
        .notebook
        .allow_once(Permission::new("telescope", Provider::Wikipedia).unwrap())
        .unwrap();
    look(&mut brain, &Reflex);
    let f = brain.notebook.latest().unwrap();
    assert_eq!(f.public_topic, None);
    assert_eq!(f.question, Q);
    assert_eq!(f.citations[0].origin, Origin::Library);
    assert_eq!(f.citations[0].url, None);
    assert_eq!(f.verdict, Verdict::Related);
    assert_eq!(f.citations[0].answer, None);
    assert!(f.citations[0].quote.contains("Marseille"));
    assert!(!f.citations[0].quote.contains("London"));
    assert_eq!(brain.notebook.ready(), 0);
    assert!(f.collection.is_some());
    assert_eq!(brain.notebook.gaps()[0].checked_library, f.collection);
    for _ in 0..6 {
        brain.think(&Reflex).unwrap();
    }
    assert_eq!(brain.notebook.findings().len(), 1);
    brain.execute(query(Q), &Reflex).unwrap();
    assert_eq!(
        brain.notebook.latest().unwrap().public_topic.as_deref(),
        Some("telescope")
    );
    brain.notebook.validate().unwrap();
}

#[test]
fn a_miss_waits_for_a_different_collection_and_does_not_load_paths_from_state() {
    let mut b = mounted(EMPTY);
    b.execute(say(Q), &Guess).unwrap();
    let previous = b.assessment();
    look(&mut b, &Reflex);
    assert_eq!(b.notebook.latest().unwrap().verdict, Verdict::Missing);
    assert_eq!(b.notebook.gaps()[0].assessment, previous);
    let saved = serde_json::to_string(&b).unwrap();
    assert!(!saved.contains("private-") && !saved.contains("Apples grow"));
    let mut restored: Brain = serde_json::from_str(&saved).unwrap();
    assert!(restored.notebook.library().is_none());
    restored
        .notebook
        .attach_library(Some(lib(EMPTY, Source::Local)));
    assert_eq!(restored.notebook.ready(), 0);
    restored
        .notebook
        .attach_library(Some(lib(DATA, Source::Local)));
    assert_eq!(restored.notebook.ready(), 1);
    look(&mut restored, &Reflex);
    assert_eq!(
        restored.notebook.latest().unwrap().citations[0].title,
        "Archive"
    );
    restored.notebook.validate().unwrap();
}

#[test]
fn mounting_an_index_does_not_override_grades_personal_recall_or_disabled_curiosity() {
    let mut b = mounted(DATA);
    b.execute(say(Q), &Guess).unwrap();
    b.wiring.limbic.curiosity_gain = 0.;
    for _ in 0..6 {
        b.think(&Reflex).unwrap();
    }
    assert!(b.notebook.findings().is_empty());
    let mut b = mounted(DATA);
    b.execute(say(Q), &Guess).unwrap();
    b.execute(Command::Grade { correct: true }, &Reflex)
        .unwrap();
    assert_eq!(b.notebook.ready(), 0);
    b.execute(say("What is my name?"), &Guess).unwrap();
    assert_eq!(b.notebook.ready(), 0);
}

#[test]
fn a_stale_worker_cannot_publish_evidence_from_a_detached_library() {
    let mut b = mounted(DATA);
    let mut live = Live::default();
    b.execute(say(Q), &Guess).unwrap();
    let (_, job) = live.step(&mut b, Command::Think, true).unwrap();
    let worker = job.unwrap();
    assert!(worker.research());
    assert!(b.notebook.findings().is_empty());
    b.notebook.attach_library(None);
    assert!(!live.receive(&mut b, worker.speak(&Reflex).unwrap()));
    assert!(b.notebook.findings().is_empty());
    assert_eq!(b.notebook.gaps()[0].checked_library, None);
}

#[test]
fn external_links_can_only_come_from_the_dbpedia_resource_id() {
    let mut b = Brain::default();
    b.notebook.attach_library(Some(lib(r#"{"_id":"<dbpedia:Río/Mar>","title":"Harbor","text":"A harbor on the coast.","url":"https://invalid.example/"}"#,Source::Dbpedia)));
    b.execute(query("Where is the harbor?"), &Reflex).unwrap();
    let mut f = b.notebook.latest().unwrap().clone();
    assert_eq!(
        f.citations[0].url.as_deref(),
        Some("https://dbpedia.org/resource/R%C3%ADo%2FMar")
    );
    assert_eq!(f.citations[0].origin, Origin::Dbpedia);
    f.validate().unwrap();
    f.citations[0].url = Some("https://dbpedia.org.bad.invalid/resource/Harbor".into());
    assert!(f.validate().is_err());
    b.notebook.attach_library(None);
    b.execute(query("Where is the harbor?"), &Reflex).unwrap();
    assert!(b.notebook.latest().unwrap().citations.is_empty());
}

#[test]
#[ignore = "requires scripts/reader.sh"]
fn the_brain_checks_the_answer_preserves_its_original_grade_and_rereads_the_evidence() {
    let cortex = Equipped {
        inner: Box::new(Reflex),
        reader: Some(Extractor::load(Path::new(".local/reader")).unwrap()),
        web: None,
    };
    let mut b = mounted(DATA);
    b.execute(say(Q), &Guess).unwrap();
    look(&mut b, &cortex);
    let f = b.notebook.latest().unwrap();
    assert_eq!(f.verdict, Verdict::Supported);
    assert_eq!(f.citations[0].answer.as_deref(), Some("Marseille"));
    assert_eq!(f.citations[0].origin, Origin::Library);
    assert!(b.notebook.gaps().is_empty());
    b.execute(Command::Grade { correct: false }, &Reflex)
        .unwrap();
    assert_eq!(b.self_model.recent[0].question, Q);
    assert!(b.notebook.gaps().is_empty());
    let t = b.execute(say(Q), &cortex).unwrap().turn.unwrap();
    assert_eq!(t.source, "research");
    assert!(t.reply.contains("Marseille"));
    b.notebook.attach_library(None);
    let t = b.execute(say(Q), &Guess).unwrap().turn.unwrap();
    assert_eq!(t.reply, GUESS);
}
