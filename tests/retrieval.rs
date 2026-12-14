use brain::research::{
    index::{Index, Scoring},
    support::{Coefficients, N, evaluate},
};
#[test]
fn empty_and_unrelated_queries_give_no_hits() {
    let mut index = Index::default();
    index.add("Clocks", "The clock ticks every second.");
    for prompt in ["", "?!", "is", "where is the?", "Fermat geometry proof"] {
        assert!(index.search(prompt, Scoring::Bm25, 10).is_empty());
    }
}
#[test]
fn titles_and_distinctive_terms_help_but_unmatched_words_remain_visible() {
    let mut index = Index::default();
    index.add("Colonies", "Observations of penguins at the shore.");
    index.add("Adélie penguins", "Observations of birds from a boat.");
    index.add("Shore", "There was a penguin.");
    for _ in 0..2 {
        let hits = index.search("Adélie penguin numbers", Scoring::Bm25, 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].index, 1);
        assert_eq!(hits[0].matched, 2);
        assert!(hits[0].coverage > 0. && hits[0].coverage < 1.);
        assert!(hits[0].score > hits[1].score);
    }
    assert!(index.search("penguin", Scoring::Overlap, 0).is_empty());
}
#[test]
fn evidence_is_a_substring_of_the_input_and_does_not_depend_on_any_answer() {
    let body = "There was no other play. The Glass Harp premiered in Venice in 1912. Its writer then moved away.";
    let a = evaluate("When did The Glass Harp premiere?", body);
    assert!(body.contains(a.excerpt));
    assert!(a.excerpt.contains("1912"));
    for q in ["", "ああ？", "X", "2026", "Which city hosted the premiere?"] {
        let r = evaluate(q, "");
        assert_eq!(r.excerpt, "");
        assert!(r.vector.iter().all(|x| x.is_finite()));
        let model = Coefficients {
            weights: [0.; N],
            bias: 0.,
        };
        assert_eq!(model.estimate(&r.vector), 0.5);
    }
}
