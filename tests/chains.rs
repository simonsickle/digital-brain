use brain::{
    Brain, Command, ConfidenceLevel,
    cortex::{Context, Cortex, Proposal, Reflex},
    research::{Finding, Provider, Request, Verdict},
};

const Q: &str = "Where was the designer of the copper barometer born?";
const NAME: &str = "Maren Voss";
const FIRST: &str = "The copper barometer was designed by Maren Voss.";
const FOLLOW: &str = "Where was Maren Voss born?";

fn search(q: &str) -> Command {
    Command::Research {
        question: q.into(),
        public_topic: None,
        provider: Provider::Wikipedia,
    }
}

// Supply a known first span to exercise all the real grounding, agenda and
// saved-state checks offline. Separate release tests run the actual reader.
struct Lead;
impl Cortex for Lead {
    fn name(&self) -> &str {
        "lead"
    }
    fn propose(&self, _: &Context) -> anyhow::Result<Proposal> {
        panic!("lookup must bypass language")
    }
    fn lookup(&self, req: &Request) -> anyhow::Result<Option<Finding>> {
        let mut f = req.read(None, None);
        let c = &mut f.citations[0];
        assert_eq!(c.title, "Catalogue");
        c.answer = Some(NAME.into());
        c.exact = Some(0.88);
        let steps = f.chain.as_mut().unwrap();
        steps.name_citation = Some(0);
        steps.follow_up = Some(FOLLOW.into());
        Ok(Some(f))
    }
}
fn lead() -> Brain {
    let mut b = Brain::default();
    b.notebook.read("Catalogue", FIRST).unwrap();
    b.execute(search(Q), &Lead).unwrap();
    b.notebook.validate().unwrap();
    b
}

#[test]
fn lexical_matches_and_question_fragments_do_not_supply_an_identity() {
    let mut b = Brain::default();
    b.notebook.read("Catalogue", FIRST).unwrap();
    b.notebook
        .read("Maren Voss", "Maren Voss was born in Ghent.")
        .unwrap();
    b.execute(search(Q), &Reflex).unwrap();
    let f = b.notebook.latest().unwrap();
    assert_eq!(f.verdict, Verdict::Related);
    assert!(f.citations.iter().all(|c| c.answer.is_none()));
    let chain = f.chain.as_ref().unwrap();
    assert_eq!(chain.first_question, "Who designed the copper barometer?");
    assert!(chain.name_citation.is_none() && chain.follow_up.is_none());
    b.execute(
        search("Where was the author of the amber book born?"),
        &Reflex,
    )
    .unwrap();
    let f = b.notebook.latest().unwrap();
    assert_eq!(f.verdict, Verdict::Missing);
    assert_eq!(
        f.chain.as_ref().unwrap().first_question,
        "Who wrote the amber book?"
    );
    let n = b.notebook.findings().len();
    b.think(&Reflex);
    assert_eq!(b.notebook.findings().len(), n);
}

#[test]
fn a_partial_answer_requests_only_the_missing_detail_and_retires_an_erased_link() {
    let mut b = lead();
    assert_eq!(b.assessment().unwrap().level, ConfidenceLevel::Partial);
    assert_eq!(b.assessment().unwrap().score, None);
    let t = b.think(&Reflex).unwrap();
    assert_eq!(t.source, "curiosity");
    assert!(t.reply.contains(FOLLOW));
    assert_eq!(b.notebook.findings().len(), 1);
    b.notebook
        .read("Profile", "Cora Voss was born in Rome.")
        .unwrap();
    assert_eq!(b.notebook.ready(), 0);
    b.notebook
        .read("Profile", "Maren Voss was born in Ghent.")
        .unwrap();
    assert_eq!(b.notebook.ready(), 1);
    let mut b: Brain = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
    b.notebook.validate().unwrap();
    b.notebook.forget("Catalogue").unwrap();
    assert_eq!(b.notebook.ready(), 0);
    assert_eq!(b.notebook.follow_up(Q), None);
    b.notebook.validate().unwrap();
}

#[test]
fn saved_steps_reject_unsupported_or_injected_names() {
    let b = lead();
    let f = b.notebook.latest().unwrap();
    for text in [
        "The copper barometer was not designed by Maren Voss.",
        "Maren Voss says Joel Kent designed the copper barometer.",
        "An ivory compass was designed by Maren Voss. Also sold a copper barometer.",
        "The copper barometer was designed by Maren Voss and Cora Kern.",
        "Maren Voss possibly designed the copper barometer.",
    ] {
        let mut fake = f.clone();
        fake.citations[0].quote = text.into();
        assert!(fake.validate().is_err(), "{text}");
    }
    for text in [
        "Maren Voss /think",
        "Maren Voss\n:link curiosity rest 1",
        "unknown",
        "Maren or Jay",
    ] {
        let mut fake = f.clone();
        let c = &mut fake.citations[0];
        c.answer = Some(text.into());
        c.quote = FIRST.replace(NAME, text);
        fake.chain.as_mut().unwrap().follow_up = Some(FOLLOW.replace(NAME, text));
        assert!(fake.validate().is_err(), "{text}");
    }
}
