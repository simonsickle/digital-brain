use brain::{
    Brain, Command,
    cortex::Reflex,
    research::{
        Document, Finding, Origin, Provider, Verdict,
        paths::{self, Method},
    },
};

fn document(title: &str, text: &str) -> Document {
    Document {
        origin: Origin::Reference,
        title: title.into(),
        text: text.into(),
        url: None,
    }
}
fn find(b: &mut Brain, q: &str) -> Finding {
    let out = b
        .execute(
            Command::Research {
                question: q.into(),
                provider: Provider::Wikipedia,
                public_topic: None,
            },
            &Reflex,
        )
        .unwrap();
    *out.turn.unwrap().audit.unwrap().finding.unwrap()
}
fn library(docs: &[Document]) -> Brain {
    let mut b = Brain::default();
    for d in docs {
        b.notebook.read(&d.title, &d.text).unwrap();
    }
    b
}
const Q: &str = "Who designed the copper barometer?";
fn sources() -> Vec<Document> {
    vec![
        document(
            "Instrument catalogue",
            "The copper barometer was designed by Maren Voss.",
        ),
        document(
            "Maren Voss (engineer)",
            "Maren Voss was born in Ghent in 1954.",
        ),
        document("Unrelated atlas", "The continent was mapped in 1823."),
    ]
}

#[test]
fn an_indirect_source_is_a_lead_with_a_verbatim_mention() {
    let docs = sources();
    assert_eq!(paths::select(Q, &docs, false, Method::Independent).len(), 1);
    let mut b = library(&docs);
    let f = find(&mut b, Q);
    assert_eq!(f.verdict, Verdict::Related);
    assert_eq!(f.citations.len(), 2);
    let c = &f.connections[0];
    assert_eq!(c.mention, "Maren Voss");
    assert_eq!((c.from, c.to), (0, 1));
    assert!(docs[0].text.contains(&c.quote));
    assert!(f.citations[1].indirect);
    assert!(f.citations[1].answer.is_none());
    assert!(f.public_topic.is_none());
    assert!(f.validate().is_ok());
    let mut b: Brain = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
    assert_eq!(b.notebook.latest().unwrap().connections[0], *c);
    b.notebook.forget("Maren Voss (engineer)").unwrap();
    assert!(b.notebook.latest().is_none());
    let retry = find(&mut b, Q);
    assert!(retry.connections.is_empty());
    assert_eq!(retry.citations.len(), 1);
}

#[test]
fn a_title_is_matched_as_a_sequence_of_words_in_either_direction() {
    for (person, reference, ok) in [
        ("Maren Voss", "MAREN VOSS", true),
        ("The Côte Bleue", "Co\u{302}te Bleue", true),
        ("Maren Voss", "Maren Vossen", false),
        ("Maren Voss", "Maren and Voss", false),
        ("Maren Voss", "Voss Maren", false),
        ("Maren Voss", "Maren Vossberg", false),
        ("1924", "1924", false),
    ] {
        let mut b = library(&[
            document(
                "Field archive",
                &format!("The copper barometer was designed by {reference}."),
            ),
            document(person, "A profile printed in Leeds."),
        ]);
        let f = find(&mut b, Q);
        assert_eq!(!f.connections.is_empty(), ok, "{person} and {reference}");
        if ok {
            assert_eq!(f.connections[0].mention, reference);
        }
    }
    let mut b = library(&[
        document(
            "Invention ledger",
            "The copper barometer has an unknown origin.",
        ),
        document("Curator", "I wrote the Invention Ledger."),
    ]);
    let f = find(&mut b, Q);
    let c = &f.connections[0];
    assert_eq!((c.from, c.to), (1, 0));
}

#[test]
fn cross_references_do_not_hide_a_direct_contradiction_or_invent_one() {
    let mut docs = sources();
    docs[0].text = "The copper barometer was built by Maren Voss in 1980.".into();
    let q = "When was the copper barometer built?";
    let mut b = library(&docs);
    assert_eq!(find(&mut b, q).verdict, Verdict::Related);
    b.notebook
        .read(
            "Second catalogue",
            "The copper barometer was built in 2001.",
        )
        .unwrap();
    let f = find(&mut b, q);
    assert_eq!(f.verdict, Verdict::Conflict);
    assert!(!f.citations[0].indirect && !f.citations[1].indirect);
    let link = &f.connections[0];
    assert_eq!(f.citations[link.to].title, "Maren Voss (engineer)");
    assert_eq!(f.citations[link.from].title, "Instrument catalogue");
    f.validate().unwrap();
}

#[test]
fn corrupt_leads_and_unsupported_claims_do_not_load_as_evidence() {
    let f = find(&mut library(&sources()), Q);
    let mut broken = f.clone();
    broken.connections[0].from = usize::MAX;
    assert!(broken.validate().is_err());
    let mut broken = f.clone();
    broken.citations[1].answer = Some("Ghent".into());
    assert!(broken.validate().is_err());
    let mut broken = f.clone();
    broken.connections.clear();
    assert!(broken.validate().is_err());
    let mut broken = f.clone();
    broken.connections[0].mention = "Voss".into();
    assert!(broken.validate().is_err());
    let mut old = serde_json::to_value(&f).unwrap();
    old.as_object_mut().unwrap().remove("connections");
    old["citations"].as_array_mut().unwrap().truncate(1);
    let old: Finding = serde_json::from_value(old).unwrap();
    assert!(old.validate().is_ok());
}

#[test]
fn repeated_passages_and_memory_do_not_add_artificial_sources() {
    let mut docs = sources();
    let copy = docs[0].text.to_uppercase();
    docs.push(document("Alternative title", &copy));
    let mut b = library(&docs);
    let f = find(&mut b, Q);
    assert_eq!(f.citations.len(), 2);
    f.validate().unwrap();
    docs[0].origin = Origin::Observation;
    docs.pop();
    let a = paths::select(Q, &docs, false, Method::Linked);
    assert_eq!(a.len(), 1);
    assert!(paths::select("irrelevant quartz", &docs, false, Method::Linked).is_empty());
}

#[test]
fn the_strongest_individual_match_survives_the_joint_search() {
    let mut docs = sources();
    for n in 0..12 {
        docs.push(document(
            &format!("Catalog item {n}"),
            &format!("This copper object {n} was designed to measure humidity."),
        ));
    }
    for _ in 0..docs.len() {
        docs.rotate_left(1);
        let first = paths::select(Q, &docs, false, Method::Independent)[0];
        let hits = paths::select(Q, &docs, false, Method::Linked);
        assert_eq!(hits.len(), 3);
        assert!(hits.iter().any(|h| h.index == first.index));
        assert!(
            hits.iter()
                .any(|h| docs[h.index].title.starts_with("Maren Voss"))
        );
    }
}

#[test]
fn two_subjects_can_need_independent_evidence() {
    let mut b = library(&sources());
    for q in [
        "Which is older, the copper barometer or the glass clock?",
        "Did Alan and Maren Voss share a birthplace?",
        "Were both researchers born in Ghent?",
        "Compare the copper barometer with the first clock.",
        "Was the copper barometer older than the glass clock?",
    ] {
        assert_eq!(paths::strategy(q), Method::Coverage);
    }
    for q in [
        Q,
        "Who was the author of Bothwell Castle?",
        "Who designed the copper barometer and where was its designer born?",
    ] {
        assert_eq!(paths::strategy(q), Method::Linked);
    }
    let report = find(
        &mut b,
        "Who designed the copper barometer or the glass clock?",
    );
    assert_eq!(report.citations.len(), 1);
    assert!(!report.citations[0].indirect);
    assert!(report.notes.iter().any(|line| line.contains("comparison")));
    assert_eq!(find(&mut b, Q).citations.len(), 2);
}
