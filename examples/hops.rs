//! Measure evidence selection on the HotpotQA distractor set. The three
//! rankers see only the question and the same titles and passage texts.
use anyhow::{Result, ensure};
use brain::research::{
    Document, Origin,
    paths::{self, Method},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
};

#[derive(Deserialize)]
struct File {
    rows: Vec<Row>,
}
#[derive(Deserialize)]
struct Row {
    row: Task,
    #[serde(default)]
    truncated_cells: Vec<String>,
}
#[derive(Deserialize)]
struct Task {
    id: String,
    question: String,
    #[serde(rename = "type")]
    kind: String,
    context: Passages,
    supporting_facts: Support,
}
#[derive(Deserialize)]
struct Passages {
    title: Vec<String>,
    sentences: Vec<Vec<String>>,
}
#[derive(Deserialize)]
struct Support {
    title: Vec<String>,
}

type Titles = BTreeSet<String>;
struct Selection {
    two: Titles,
    three: Titles,
    indirect: Titles,
}
fn rank(q: &str, docs: &[Document], method: Method) -> Selection {
    let hits = paths::select(q, docs, false, method);
    let title = |h: &paths::Candidate| docs[h.index].title.clone();
    Selection {
        two: hits.iter().take(2).map(title).collect(),
        three: hits.iter().map(title).collect(),
        indirect: hits.iter().filter(|h| !h.direct).map(title).collect(),
    }
}
#[derive(Default, Serialize)]
struct Arm {
    all_at_two: usize,
    all_at_three: usize,
    found_at_two: usize,
    found_at_three: usize,
    total_selected: usize,
    indirect: usize,
    indirect_correct: usize,
}
impl Arm {
    fn record(&mut self, s: &Selection, gold: &Titles) {
        self.all_at_two += usize::from(gold.is_subset(&s.two));
        self.all_at_three += usize::from(gold.is_subset(&s.three));
        self.found_at_two += s.two.intersection(gold).count();
        self.found_at_three += s.three.intersection(gold).count();
        self.total_selected += s.three.len();
        self.indirect += s.indirect.len();
        self.indirect_correct += s.indirect.intersection(gold).count();
    }
}
#[derive(Default, Serialize)]
struct Pair {
    gains: usize,
    losses: usize,
}
impl Pair {
    fn record(&mut self, a: &Titles, b: &Titles, gold: &Titles) {
        self.gains += usize::from(!gold.is_subset(a) && gold.is_subset(b));
        self.losses += usize::from(gold.is_subset(a) && !gold.is_subset(b));
    }
}
struct Trial {
    independent: Selection,
    coverage: Selection,
    linked: Selection,
    reversed: Selection,
    routed: Selection,
    reversed_routed: Selection,
    comparison: bool,
}
#[derive(Default, Serialize)]
struct Results {
    questions: usize,
    supporting_titles: usize,
    unavailable_titles: usize,
    independent: Arm,
    coverage: Arm,
    linked: Arm,
    routed: Arm,
    chose_coverage: usize,
    routed_vs_linked_at_two: Pair,
    routed_vs_linked_at_three: Pair,
    routed_changed_three_on_reversal: usize,
    pair_vs_independent_at_two: Pair,
    pair_vs_independent_at_three: Pair,
    pair_vs_coverage_at_three: Pair,
    changed_three_on_reversal: usize,
}
impl Results {
    fn record(&mut self, t: &Trial, gold: &Titles, missing: usize) {
        self.questions += 1;
        self.supporting_titles += gold.len();
        self.unavailable_titles += missing;
        self.independent.record(&t.independent, gold);
        self.coverage.record(&t.coverage, gold);
        self.linked.record(&t.linked, gold);
        self.chose_coverage += usize::from(t.comparison);
        self.routed.record(&t.routed, gold);
        self.routed_vs_linked_at_two
            .record(&t.linked.two, &t.routed.two, gold);
        self.routed_vs_linked_at_three
            .record(&t.linked.three, &t.routed.three, gold);
        self.routed_changed_three_on_reversal +=
            usize::from(t.routed.three != t.reversed_routed.three);
        self.pair_vs_independent_at_two
            .record(&t.independent.two, &t.linked.two, gold);
        self.pair_vs_independent_at_three
            .record(&t.independent.three, &t.linked.three, gold);
        self.pair_vs_coverage_at_three
            .record(&t.coverage.three, &t.linked.three, gold);
        self.changed_three_on_reversal += usize::from(t.linked.three != t.reversed.three);
    }
}
fn main() -> Result<()> {
    let mut stats = BTreeMap::<String, Results>::new();
    let mut ids = Titles::new();
    for file in env::args_os().skip(1) {
        let data: File = serde_json::from_slice(&fs::read(file)?)?;
        ensure!(!data.rows.is_empty(), "empty input file");
        for row in data.rows {
            ensure!(row.truncated_cells.is_empty(), "truncated source row");
            let task = row.row;
            ensure!(ids.insert(task.id), "duplicate question");
            let pages = task.context;
            ensure!(
                pages.title.len() == pages.sentences.len(),
                "unmatched titles and paragraphs"
            );
            let mut docs: Vec<_> = pages
                .title
                .into_iter()
                .zip(pages.sentences)
                .map(|(title, ss)| Document {
                    origin: Origin::Reference,
                    title,
                    text: ss.concat(),
                    url: None,
                })
                .collect();
            let q = &task.question;
            let independent = rank(q, &docs, Method::Independent);
            let coverage = rank(q, &docs, Method::Coverage);
            let linked = rank(q, &docs, Method::Linked);
            let strategy = paths::strategy(q);
            let routed = rank(q, &docs, strategy);
            docs.reverse();
            let reversed_routed = rank(q, &docs, strategy);
            let reversed = rank(q, &docs, Method::Linked);
            let trial = Trial {
                independent,
                coverage,
                linked,
                reversed,
                routed,
                reversed_routed,
                comparison: strategy == Method::Coverage,
            };
            let gold: Titles = task.supporting_facts.title.into_iter().collect();
            ensure!(!gold.is_empty(), "missing support labels");
            let missing = gold
                .iter()
                .filter(|title| !docs.iter().any(|d| &d.title == *title))
                .count();
            for part in ["all", &task.kind] {
                stats
                    .entry(part.into())
                    .or_default()
                    .record(&trial, &gold, missing);
            }
        }
    }
    ensure!(
        !stats.is_empty(),
        "pass one or more HotpotQA datasets-server rows files"
    );
    println!("{}", serde_json::to_string_pretty(&stats)?);
    Ok(())
}

#[test]
fn exact_title_sets_differ_from_partial_recall() {
    let gold = Titles::from(["A".into(), "B".into()]);
    let mut arm = Arm::default();
    let mut pairs = Pair::default();
    let two = Titles::from(["A".into(), "C".into()]);
    let three = Titles::from(["A".into(), "B".into(), "C".into()]);
    pairs.record(&two, &three, &gold);
    arm.record(
        &Selection {
            two,
            three,
            indirect: Titles::from(["B".into()]),
        },
        &gold,
    );
    assert_eq!(
        (
            arm.all_at_two,
            arm.all_at_three,
            arm.found_at_two,
            arm.found_at_three
        ),
        (0, 1, 1, 2)
    );
    assert_eq!((arm.indirect, arm.indirect_correct), (1, 1));
    assert_eq!((pairs.gains, pairs.losses), (1, 0));
}
