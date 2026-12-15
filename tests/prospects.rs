use brain::research::library::{
    Library,
    answers::{LEAD, THRESHOLD, estimates},
};
use brain::research::reader::Extractor;
use brain::{
    Brain, Command,
    confidence::Basis,
    cortex::Reflex,
    research::{Equipped, Provider, Verdict},
};
use std::{path::Path, sync::Arc};

#[test]
#[ignore = "requires scripts/library.sh and scripts/reader.sh"]
fn optional_reading_preserves_the_initial_passages_and_can_find_a_missing_lead() {
    let library = Arc::new(Library::open(Path::new(".local/references/dbpedia.idx")).unwrap());
    let model = Equipped {
        inner: Box::new(Reflex),
        reader: Some(Extractor::load(Path::new(".local/reader")).unwrap()),
        web: None,
    };
    let reader = model.reader.as_ref().unwrap();
    // Training examples illustrate the possible budgets. Evaluation uses
    // all disjoint questions with the same initial candidates.
    for (q, extra, expected) in [
        (
            "Who won the title of miss world 2000?",
            1,
            "Priyanka Chopra",
        ),
        ("What year did apollo 11 land on the moon?", 2, "1969"),
    ] {
        let before = library.readings(q, reader).unwrap();
        let all = library.check_readings(q, reader).unwrap();
        assert_eq!(before.len(), 3);
        assert_eq!(all.len(), 3 + extra, "{q}");
        for (old, new) in before.iter().zip(&all) {
            assert_eq!(old.passage.article.id, new.passage.article.id);
            assert_eq!(old.candidate(), new.candidate());
        }
        assert!(estimates(q, &before)[0].score < LEAD);
        let ranked = estimates(q, &all);
        let best = &ranked[0];
        assert!(best.index >= 3);
        assert!((LEAD..THRESHOLD).contains(&best.score));
        assert_eq!(all[best.index].candidate(), Some(expected));

        let mut agent = Brain::default();
        agent.notebook.attach_library(Some(library.clone()));
        let query = Command::Research {
            question: q.into(),
            public_topic: None,
            provider: Provider::Wikipedia,
        };
        let turn = agent.execute(query, &model).unwrap().turn.unwrap();
        assert_eq!(turn.source, "research");
        let finding = agent.notebook.latest().unwrap();
        assert_eq!(finding.verdict, Verdict::Tentative);
        assert_eq!(finding.citations[0].answer.as_deref(), Some(expected));
        assert!(finding.citations[0].quote.contains(expected));
        let budget = format!("{} historical abstracts", all.len());
        assert!(finding.notes.iter().any(|v| v.contains(&budget)));
        let assessment = agent.assessment().unwrap();
        assert_eq!(assessment.basis, Basis::Archive);
        assert_eq!(assessment.score, finding.citations[0].exact);
        assert!((assessment.score.unwrap() - best.score).abs() < 1e-6);
        agent.notebook.validate().unwrap();
    }
    for q in [
        "In what city was Matt Hamilton born?",
        "Who wrote the pathbreaking book on pollution titled silent spring?",
    ] {
        let selected = library.check_readings(q, reader).unwrap();
        assert_eq!(selected.len(), 3);
    }
}
