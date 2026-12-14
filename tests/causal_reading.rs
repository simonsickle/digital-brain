use brain::{
    Brain, Command, Evidence, Stage,
    causal::{
        Model, Node,
        reading::{Basis, Finding, Narrative},
    },
    cortex::Reflex,
    reason::Router,
};
fn story(graph: &str, given: &str, q: &str) -> Narrative {
    Narrative {
        background: graph.into(),
        given: given.into(),
        question: q.into(),
    }
}
fn solve(graph: &str, given: &str, q: &str) -> Finding {
    story(graph, given, q).solve().unwrap()
}
fn node(s: &str, parents: &[&str], p: &[f64]) -> Node {
    Node {
        name: s.into(),
        parents: parents.iter().map(|s| s.to_string()).collect(),
        p: p.to_vec(),
    }
}
fn near(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-8, "{x} vs {y}");
}

const EFFECT: &str = "Will X increase the chance of Y?";
const TREATED: &str =
    "For those who are X, would it be less likely to see Y if the individual was not X?";
const PATH: &str = "X -> M. M -> Y.";
const DIRECT: &str = "If we disregard the mediation effect through M, would X positively affect Y?";
const INDIRECT: &str = "Does X positively affect Y through M?";

#[test]
fn distinguish_marginal_conditional_and_intervention() {
    let graph = "Z -> X and Y. X -> Y.";
    let rates = "The overall probability of X is 40%. The probability of X and Y is 30%. The probability of not X and Y is 12%.";
    let y = solve(graph, rates, "Is Y less likely than not Y overall?");
    assert_eq!(y.answer, Some(true));
    near(y.contrast.unwrap().low, -0.16);
    let association = solve(graph, rates, "Is the chance of Y larger when observing X?");
    near(association.contrast.unwrap().low, 0.55);
    assert_eq!(solve(graph, rates, EFFECT).answer, None);
    let zero = "The overall probability of X is 0%. For those who are not X, the probability of Y is 0.3. For those who are X, the probability of Y is 0.9.";
    near(
        solve(graph, zero, "Is Y less likely than not Y overall?")
            .contrast
            .unwrap()
            .low,
        -0.4,
    );
    assert_eq!(
        solve(graph, zero, "Is the chance of Y larger when observing X?").answer,
        None
    );
}
#[test]
fn treated_population_may_need_different_weights_than_the_whole_population() {
    let graph = "Z -> X and Y. X -> Y.";
    let data = "The overall probability of Z is 25%. For those who are Z and are not X, the probability of Y is 10%. For those who are Z and are X, the probability of Y is 90%. For those who are not Z and are not X, the probability of Y is 60%. For those who are not Z and are X, the probability of Y is 20%.";
    let whole = solve(graph, data, EFFECT);
    assert_eq!(whole.answer, Some(false));
    near(whole.contrast.unwrap().low, -0.10);
    let treated = solve(graph, data, TREATED);
    assert_eq!(treated.answer, None);
    assert_eq!(treated.basis, Basis::PartialIdentification);
    let interval = treated.contrast.unwrap();
    near(interval.low, -0.4);
    near(interval.high, 0.8);
    let more = format!("{data} For those who are X, the probability of Z is 80%.");
    let known = solve(graph, &more, TREATED);
    assert_eq!(known.answer, Some(true));
    near(known.contrast.unwrap().low, 0.56);
}
#[test]
fn distinguish_two_interventions_from_a_factual_observation() {
    let g = "Z -> X and Y. X -> Y.";
    let q = "Would an individual be Y if not X instead of X?";
    let rules = "Z causes X. Z or X causes Y.";
    assert_eq!(solve(g, rules, q).answer, None);
    assert_eq!(
        solve(g, &format!("{rules} Observed not Z."), q).answer,
        Some(false)
    );
    assert_eq!(
        solve(g, &format!("{rules} Observed X."), q).answer,
        Some(true)
    );
    let bad = solve(g, &format!("{rules} Observed not Z and X."), q);
    assert_eq!(bad.answer, None);
    assert!(bad.explanation.contains("No root"));
    let model = Model {
        nodes: vec![
            node("Z", &[], &[0.6]),
            node("X", &["Z"], &[0., 1.]),
            node("Y", &["Z", "X"], &[0., 1., 1., 1.]),
        ],
    };
    let factual = story(g, &format!("{rules} Observed not Z."), q);
    assert_eq!(factual.with_model(&model).unwrap().answer, Some(false));
    let mut different = model.clone();
    different.nodes[2] = node("Y", &["X"], &[0., 1.]);
    assert!(factual.with_model(&different).is_err());
}
#[test]
fn reject_contradictions_and_do_not_supply_an_unmentioned_mechanism() {
    for n in [
        story("X -> Y. Y -> X.", "", EFFECT),
        story(
            PATH,
            "The overall probability of X is 40%. The overall probability of not X is 80%.",
            EFFECT,
        ),
        story(
            PATH,
            "For those who are Z, the probability of Y is 10%.",
            EFFECT,
        ),
        story(
            PATH,
            "For those who are X, the probability of Y is 103%.",
            EFFECT,
        ),
        story(
            PATH,
            "The overall probability of not X is 80%. The probability of X and Y is 35%.",
            EFFECT,
        ),
        story(PATH, "The overall probability of X is NaN.", EFFECT),
        story(
            PATH,
            "The overall probability of X is 0.7. Assume success.",
            EFFECT,
        ),
        story(PATH, "", "Does X positively affect Y through X?"),
        story(
            PATH,
            "X causes Y.",
            "Would an individual be Y if X instead of not X?",
        ),
    ] {
        assert!(n.solve().is_err(), "{n:?}");
    }
    let incomplete = solve(
        PATH,
        "X causes M.",
        "Would an individual be Y if X instead of not X?",
    );
    assert_eq!(incomplete.answer, None);
    assert!(incomplete.explanation.contains("missing"));
}
#[test]
fn conditioning_on_a_shared_effect_and_theoretical_adjustment() {
    let g = "X -> C. Y -> C.";
    let got = solve(
        g,
        "For those who are C, the correlation between X and Y is -0.9.",
        "If we look at those who are C, does it mean that X affects Y?",
    );
    assert_eq!(got.answer, Some(false));
    assert_eq!(got.basis, Basis::Graph);
    let adj =
        "To understand how X affects Y, is it more correct to use the Method 1 than Method 2?";
    let methods = "Method 1: adjust for C. Method 2: unadjusted.";
    assert_eq!(solve(g, methods, adj).answer, Some(false));
    let actual = solve("C -> X and Y. X -> Y. C is hidden.", methods, adj);
    assert_eq!(actual.answer, Some(true));
    assert!(actual.caveats[0].contains("unobserved"));
    let redundant = solve("C -> Y. X -> Y.", methods, adj);
    assert_eq!(redundant.answer, Some(false));
    assert!(redundant.explanation.contains("Both"));
}

#[test]
fn front_door_with_hidden_confounding_and_contrast_among_treated() {
    let graph = "U -> X and Y. X -> M. M -> Y. U is hidden.";
    let data = "The probability of X is 0.25. For those who are X, the probability of M is 0.8. For those who are not X, the probability of M is 0.3. For those who are not M and are X, the probability of Y is 0.1. For those who are M and are X, the probability of Y is 0.9. For those who are not M and are not X, the probability of Y is 0.6. For those who are M and are not X, the probability of Y is 0.4.";
    for q in [EFFECT, INDIRECT] {
        let f = solve(graph, data, q);
        assert_eq!(f.answer, Some(true));
        near(f.contrast.unwrap().low, 0.025);
    }
    near(solve(graph, data, TREATED).contrast.unwrap().low, 0.4);
    near(solve(graph, data, DIRECT).contrast.unwrap().low, 0.);
}

struct Rng(u64);
impl Rng {
    fn prob(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 32) % 97 + 2) as f64 / 100.
    }
}
fn bracket(f: &Finding, actual: f64) {
    let range = f.contrast.unwrap();
    assert!(
        range.low <= actual + 1e-8 && actual <= range.high + 1e-8,
        "{actual} {f:?}"
    );
    if let Some(b) = f.answer
        && actual.abs() > 1e-8
    {
        assert_eq!(b, actual > 0.);
    }
}

#[test]
fn hidden_outcome_strata_enclose_independently_computed_natural_effects() {
    // Generate complete worlds. Hide Z in the conditional outcome table.
    // Independently enumerate root values and counterfactual mediator states.
    let graph = "X -> M and Y. Z -> M and Y. M -> Y. Z is hidden.";
    let mut rng = Rng(71);
    let mut decided = 0;
    for _ in 0..256 {
        let h = rng.prob();
        let m: [f64; 4] = std::array::from_fn(|_| rng.prob());
        let y: [f64; 8] = std::array::from_fn(|_| rng.prob());
        let alt = |t: usize, source: usize| {
            let mut p = 0.;
            for z in 0..2 {
                let pm = m[source * 2 + z];
                let py = y[t * 4 + z * 2] * (1. - pm) + y[t * 4 + z * 2 + 1] * pm;
                p += py * if z == 1 { h } else { 1. - h };
            }
            p
        };
        let mut info = format!("The probability of Z is {h}.");
        for t in 0..2 {
            let tx = if t == 0 { "not X" } else { "X" };
            for (i, neg) in ["not ", ""].iter().enumerate() {
                info += &format!(
                    " For those who are {tx} and are {neg}Z, the probability of M is {}.",
                    m[t * 2 + i]
                );
                let mut mass = 0.;
                let mut observed = 0.;
                for z in 0..2 {
                    let pm = m[t * 2 + z];
                    let w = if z == 1 { h } else { 1. - h };
                    let total = w * if i == 1 { pm } else { 1. - pm };
                    mass += total;
                    observed += total * y[t * 4 + z * 2 + i];
                }
                info += &format!(
                    " For those who are {tx} and are {neg}M, the probability of Y is {}.",
                    observed / mass
                );
            }
        }
        let model = Model {
            nodes: vec![
                node("x", &[], &[0.44]),
                node("z", &[], &[h]),
                node("m", &["x", "z"], &m),
                node("y", &["x", "z", "m"], &y),
            ],
        };
        for (q, truth) in [
            (DIRECT, alt(1, 0) - alt(0, 0)),
            (INDIRECT, alt(0, 1) - alt(0, 0)),
        ] {
            let n = story(graph, &info, q);
            let f = n.solve().unwrap();
            let oracle = n.with_model(&model).unwrap();
            near(oracle.contrast.unwrap().low, truth);
            bracket(&f, truth);
            decided += usize::from(f.answer.is_some());
        }
    }
    assert!(decided > 0 && decided < 512);
}

#[test]
fn instrument_inequalities_cover_the_true_population_contrast() {
    let graph = "U -> X and Y. Z -> X. X -> Y. U is unobserved.";
    let mut rng = Rng(991);
    for _ in 0..256 {
        let p = rng.prob();
        let x: [f64; 4] = std::array::from_fn(|_| rng.prob());
        let y: [f64; 4] = std::array::from_fn(|_| rng.prob());
        let mut info = String::new();
        for z in 0..2 {
            let mut px = 0.;
            let mut py = 0.;
            for u in 0..2 {
                let w = if u == 0 { 1. - p } else { p };
                let a = x[u + z * 2];
                px += w * a;
                py += w * (a * y[2 + u] + (1. - a) * y[u]);
            }
            let name = if z == 0 { "not Z" } else { "Z" };
            info += &format!(
                " For those who are {name}, the probability of X is {px}. For those who are {name}, the probability of Y is {py}."
            );
        }
        let true_ate = (1. - p) * (y[2] - y[0]) + p * (y[3] - y[1]);
        bracket(&solve(graph, &info, EFFECT), true_ate);
    }
    let almost = "For those who are Z, the probability of X is 99%. For those who are Z, the probability of Y is 99%. For those who are not Z, the probability of X is 1%. For those who are not Z, the probability of Y is 1%.";
    assert_eq!(solve(graph, almost, EFFECT).answer, Some(true));
}

#[test]
fn causal_turn_is_gradeable_and_read_only_query_does_not_change_state() {
    let router = Router {
        fast: Box::new(Reflex),
        deep: None,
    };
    let mut b = Brain::default();
    let mut lines = include_str!("../scripts/causal-text.jsonl").lines();
    let cmd = |s: &str| serde_json::from_str::<Command>(s).unwrap();
    let first = b
        .execute(cmd(lines.next().unwrap()), &router)
        .unwrap()
        .turn
        .unwrap();
    assert_eq!(first.source, "causal_text");
    assert!(first.reply.starts_with("Yes."));
    assert_eq!(first.audit.unwrap().evidence, Evidence::Exact);
    let before = serde_json::to_value(&b).unwrap();
    for (line, expected) in lines.zip([Some(true), Some(false), None]) {
        let op = cmd(line);
        assert!(op.read_only());
        let f = b.execute(op, &router).unwrap().causal_text.unwrap();
        assert_eq!(f.answer, expected);
    }
    assert_eq!(before, serde_json::to_value(&b).unwrap());
    b.execute(Command::Grade { correct: true }, &router)
        .unwrap();
    b.body.stage = Stage::Nrem;
    let line = include_str!("../scripts/causal-text.jsonl")
        .lines()
        .nth(1)
        .unwrap();
    assert!(b.execute(cmd(line), &router).is_err());
}
#[test]
fn adjust_two_confounders_using_joint_weights_and_bayes_rule() {
    let graph = "A -> X and Y. B -> X and Y. X -> Y.";
    let mut given = String::new();
    let mut population = 0.;
    let mut exposed = 0.;
    let mut amount = 0.;
    for (name, share, selection, diff) in [
        ("not A and not B", 0.15, 0.08, 0.13),
        ("not A and B", 0.15, 0.2, 0.32),
        ("A and not B", 0.35, 0.34, 0.28),
        ("A and B", 0.35, 0.9, -0.4),
    ] {
        given += &format!(
            " The probability of {name} is {share}. For those who are {name}, the probability of X is {selection}. For those who are {name} and X, the probability of Y is {}. For those who are {name} and not X, the probability of Y is 0.5.",
            0.5 + diff
        );
        population += share * diff;
        exposed += share * selection * diff;
        amount += share * selection;
    }
    let all = solve(graph, &given, EFFECT);
    let treated = solve(graph, &given, TREATED);
    assert_eq!(all.answer, Some(true));
    assert_eq!(treated.answer, Some(false));
    near(all.contrast.unwrap().low, population);
    near(treated.contrast.unwrap().low, exposed / amount);
}
