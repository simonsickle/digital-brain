//! Evaluate the literal relation lookup separately from the neural reader.
//! Score the whole answer. Missing statements and budget limits count as
//! abstentions even when an article contains a correct answer somewhere.
use super::population::Case;
use anyhow::{Result, ensure};
use brain::research::{index::words, library::Library};
use serde::Serialize;
use std::collections::BTreeSet;

#[derive(Default, Serialize)]
pub(super) struct Group {
    questions: usize,
    echo: usize,
    eligible: usize,
    searches: usize,
    conflicts: usize,
    answered: usize,
    exact: usize,
}

impl Group {
    fn record(&mut self, library: &Library, c: &Case) -> Result<()> {
        self.questions += 1;
        if c.mentions_answer(&c.question) {
            self.echo += 1;
            return Ok(());
        }
        self.eligible += 1;
        if let Some(found) = library.definitions(&c.question)? {
            ensure!(found.capital, "unexpected relation");
            self.searches += 1;
            match found.definitions.as_slice() {
                [] => (),
                [single] => {
                    self.answered += 1;
                    self.exact += usize::from(c.exact_alias(single.answer()));
                }
                _ => self.conflicts += 1,
            }
        }
        Ok(())
    }
}

#[derive(Default, Serialize)]
pub(super) struct Report {
    popqa_development: Group,
    popqa_held: Group,
    countries: Group,
    countries_excluding_overlapping_questions: Group,
}

pub(super) fn evaluate(library: &Library, pop: &[Case], countries: &[Case]) -> Result<Report> {
    ensure!(
        library.calibrated_ranking(),
        "use the pinned DBpedia collection"
    );
    ensure!(
        pop.len() >= 3600 && !countries.is_empty(),
        "insufficient data"
    );
    let mut report = Report::default();
    let key = |c: &Case| words(&c.question).collect::<Vec<_>>();
    let prior: BTreeSet<_> = pop[..3600].iter().map(key).collect();
    for (i, c) in pop[..3600].iter().enumerate() {
        if c.question.starts_with("What is the capital of ") {
            let g = if i < 2400 {
                &mut report.popqa_development
            } else {
                &mut report.popqa_held
            };
            g.record(library, c)?;
        }
    }
    for c in countries {
        report.countries.record(library, c)?;
        if !prior.contains(&key(c)) {
            report
                .countries_excluding_overlapping_questions
                .record(library, c)?;
        }
    }
    Ok(report)
}
