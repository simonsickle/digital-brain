use brain::causal::{Case, Graph, Model, Node, Query, Values};
use serde_json::json;

fn node(name: &str, parents: &[&str], p: &[f64]) -> Node {
    Node {
        name: name.into(),
        parents: parents.iter().map(|&s| s.into()).collect(),
        p: p.to_owned(),
    }
}
fn value(name: &str, v: bool) -> Values {
    [(name.to_owned(), v)].into()
}
fn near(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-10, "{x} vs {y}");
}

#[test]
fn observing_a_weather_cue_can_predict_rain_without_causing_it() {
    let example: Case = serde_json::from_value(json!({
        "model":{"nodes":[
            {"name":"rain","parents":["front"],"p":[0.1,0.9]},
            {"name":"wind","parents":["front"],"p":[0.1,0.9]},
            {"name":"front","p":[0.5]}
        ]},
        "query":{"target":"rain","observed":{"wind":true},"set":{"wind":false}},
        "contrast":"wind"
    }))
    .unwrap();
    let a = example.run().unwrap();
    near(a.estimate.prior, 0.5);
    near(a.estimate.observed.unwrap(), 0.82);
    near(a.estimate.intervened, 0.5);
    near(a.estimate.counterfactual.unwrap(), 0.82);
    let e = a.effects.unwrap();
    near(e.association.unwrap(), 0.64);
    near(e.average, 0.);
    near(e.among_treated.unwrap(), 0.);
    assert_eq!(e.adjustments, [["front"]]);
}
#[test]
fn the_same_observed_outcome_constrains_the_alternative_world() {
    let m = Model {
        nodes: vec![node("X", &[], &[0.5]), node("Y", &["X"], &[0.3, 0.9])],
    };
    let c = m.compile().unwrap();
    let mut q = Query {
        observed: [("X".into(), true), ("Y".into(), true)].into(),
        target: "Y".into(),
        set: value("X", false),
    };
    let a = c.evaluate(&q).unwrap();
    near(a.observed.unwrap(), 1.);
    near(a.intervened, 0.3);
    near(a.evidence_probability, 0.45);
    near(a.counterfactual.unwrap(), 1. / 3.);
    q.set = value("X", true);
    near(c.evaluate(&q).unwrap().counterfactual.unwrap(), 1.);
    let impossible = Model {
        nodes: vec![node("X", &[], &[0.]), node("Y", &["X"], &[0.3, 0.9])],
    };
    let a = impossible.compile().unwrap().evaluate(&q).unwrap();
    assert!(a.observed.is_none() && a.counterfactual.is_none());
    near(a.intervened, 0.9);
    assert!(
        impossible
            .compile()
            .unwrap()
            .contrast("X", "Y", &[])
            .unwrap()
            .among_treated
            .is_none()
    );
}

#[test]
fn an_adjustment_can_reverse_the_sign_of_an_association() {
    // X is far more likely under poor conditions Z. Within each condition
    // turning X on raises success by 10 percentage points.
    let m = Model {
        nodes: vec![
            node("Z", &[], &[0.5]),
            node("X", &["Z"], &[0.1, 0.9]),
            node("Y", &["X", "Z"], &[0.85, 0.05, 0.95, 0.15]),
        ],
    };
    let e = m.compile().unwrap().contrast("X", "Y", &[]).unwrap();
    near(e.association.unwrap(), -0.54);
    near(e.average, 0.1);
    near(e.among_treated.unwrap(), 0.1);
}

#[test]
fn ignore_input_order_and_match_explicit_latent_replay_across_worlds() {
    // Each uniform noise source is split into four equiprobable strata.
    // Inputs are in random topological order in the production evaluator.
    let mut seed = 78535u64;
    let mut draw = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 32) as usize
    };
    for _ in 0..96 {
        let ps: Vec<Vec<f64>> = (0..5)
            .map(|i| (0..1 << i).map(|_| (draw() % 5) as f64 / 4.).collect())
            .collect();
        let mut nodes: Vec<Node> = (0..5)
            .map(|i| Node {
                name: format!("N{i}"),
                parents: (0..i).map(|j| format!("N{j}")).collect(),
                p: ps[i].clone(),
            })
            .collect();
        for i in 1..5 {
            nodes.swap(i, draw() % (i + 1));
        }
        let m = Model { nodes };
        let c = m.compile().unwrap();
        let q = Query {
            target: "N4".into(),
            observed: value("N3", true),
            set: value("N1", false),
        };
        let r = c.evaluate(&q).unwrap();
        let e = c.contrast("N1", "N4", &["N2".into()]).unwrap();
        let mut sum = [0.; 9];
        for u in 0..1024 {
            let replay = |x: Option<bool>, m: Option<bool>| {
                let mut pos = 0;
                let mut a = [false; 5];
                for i in 0..5 {
                    let threshold = (((u >> (2 * i)) & 3) as f64 + 0.5) / 4.;
                    a[i] = match i {
                        1 => x,
                        2 => m,
                        _ => None,
                    }
                    .unwrap_or(threshold < ps[i][pos]);
                    pos = pos * 2 + usize::from(a[i]);
                }
                a
            };
            let real = replay(None, None);
            let zero = replay(Some(false), None);
            let one = replay(Some(true), None);
            let direct = replay(Some(true), Some(zero[2]));
            let indirect = replay(Some(false), Some(one[2]));
            for (v, x) in sum.iter_mut().zip([
                real[4],
                real[3],
                zero[4],
                one[4],
                real[4] && real[3],
                zero[4] && real[3],
                direct[4],
                indirect[4],
                real[1],
            ]) {
                *v += f64::from(x) / 1024.;
            }
        }
        for (x, y) in [
            (r.prior, sum[0]),
            (r.evidence_probability, sum[1]),
            (r.intervened, sum[2]),
            (e.average, sum[3] - sum[2]),
            (e.natural_direct.unwrap(), sum[6] - sum[2]),
            (e.natural_indirect.unwrap(), sum[7] - sum[2]),
        ] {
            near(x, y);
        }
        if sum[1] > 0. {
            near(r.observed.unwrap(), sum[4] / sum[1]);
            near(r.counterfactual.unwrap(), sum[5] / sum[1]);
        } else {
            assert!(r.observed.is_none());
        }
    }
}

#[test]
fn conditioning_on_a_collider_or_its_descendant_can_create_dependence() {
    let m = Model {
        nodes: vec![
            node("clouds", &[], &[0.5]),
            node("sprinklers", &[], &[0.5]),
            node("wet", &["clouds", "sprinklers"], &[0., 1., 1., 1.]),
            node("slippery", &["wet"], &[0., 0.8]),
        ],
    };
    let c = m.compile().unwrap();
    let g = c.graph();
    assert!(g.separated("clouds", "sprinklers", &[]).unwrap());
    for label in ["wet", "slippery"] {
        assert!(
            !g.separated("clouds", "sprinklers", &[label.into()])
                .unwrap()
        );
    }
    assert_eq!(
        g.adjustments("sprinklers", "clouds", &[]).unwrap(),
        vec![Vec::<String>::new()]
    );
    let g = Graph::new(&[
        ("U".into(), vec![]),
        ("X".into(), vec!["U".into()]),
        ("M".into(), vec!["X".into()]),
        ("Y".into(), vec!["M".into(), "U".into()]),
    ])
    .unwrap();
    assert!(g.adjustments("X", "Y", &["U".into()]).unwrap().is_empty());
    assert!(g.valid_frontdoor("X", "Y", "M").unwrap());
    assert!(!g.valid_frontdoor("X", "Y", "U").unwrap());
}
#[test]
fn cycles_bad_tables_and_confused_queries_are_rejected() {
    for nodes in [
        vec![],
        vec![node("X", &[], &[f64::NAN])],
        vec![node("X", &[], &[1.01])],
        vec![node("X", &[], &[0., 1.])],
        vec![node("X", &["Y"], &[1., 0.]), node("Y", &["X"], &[1., 0.])],
        vec![node("X", &[], &[0.]), node("X", &[], &[0.])],
        vec![node("X", &["Z"], &[0., 1.]), node("Y", &[], &[1.])],
        (0..11)
            .map(|i| node(&format!("X{i}"), &[], &[0.]))
            .collect(),
    ] {
        assert!(Model { nodes }.compile().is_err());
    }
    let m = Model {
        nodes: vec![
            node("a", &[], &[0.3]),
            node("b", &[], &[0.5]),
            node("c", &[], &[0.6]),
        ],
    };
    let c = m.compile().unwrap();
    assert!(c.contrast("a", "a", &[]).is_err());
    assert!(c.contrast("a", "b", &["c".into()]).is_err());
    assert!(
        c.evaluate(&Query {
            observed: Values::new(),
            target: "b".into(),
            set: value("bogus", true)
        })
        .is_err()
    );
}

use brain::causal::experiment::{Design, Hypothesis, Learner};
use brain::{Action, Brain, Command, Stage, cortex::Reflex};

fn design() -> Design {
    // The joint observed distributions agree, but X is a cause in one
    // hypothesis and an effect in the other.
    let rule = |x: &str, y: &str| Model {
        nodes: vec![node(x, &[], &[0.5]), node(y, &[x], &[0.05, 0.95])],
    };
    Design {
        hypotheses: vec![
            Hypothesis {
                label: "forward".into(),
                model: rule("X", "Y"),
                weight: 1.,
            },
            Hypothesis {
                label: "reverse".into(),
                model: rule("Y", "X"),
                weight: 1.,
            },
        ],
        tests: vec![
            Query {
                target: "Y".into(),
                observed: value("X", true),
                set: Values::new(),
            },
            Query {
                target: "Y".into(),
                observed: Values::new(),
                set: value("X", true),
            },
        ],
        budget: 12,
    }
}
fn start(brain: &mut Brain, sim: Option<usize>) {
    let d = design();
    let world = sim.map(|i| Box::new(d.hypotheses[i].model.clone()));
    brain
        .execute(
            Command::Study {
                design: Box::new(d),
                world,
                seed: 67,
            },
            &Reflex,
        )
        .unwrap();
}
#[test]
fn active_measurement_uses_disagreement_not_unpredictability() {
    let mut d = design();
    d.tests.push(Query {
        observed: Values::new(),
        set: Values::new(),
        target: "Y".into(),
    });
    let mut l = Learner::new(d).unwrap();
    near(l.choice(0).unwrap().information_bits, 0.);
    near(l.choice(2).unwrap().forecast, 0.5);
    near(l.choice(2).unwrap().information_bits, 0.);
    let c = l.suggest().unwrap();
    assert_eq!(c.test, 1);
    near(c.forecast, 0.725);
    let mut other = l.clone();
    l.request(1, c.test).unwrap();
    assert!(l.request(2, c.test).is_err());
    assert!(l.observe(2, true).is_err());
    assert!(l.suggest().is_none());
    near(l.beliefs().next().unwrap().1, 0.5);
    let positive = l.observe(1, true).unwrap();
    near(positive.probability, 0.725);
    assert!(l.observe(1, true).is_err());
    near(l.beliefs().next().unwrap().1, 0.95 / 1.45);
    other.request(1, c.test).unwrap();
    let negative = other.observe(1, false).unwrap();
    near(negative.probability, 0.275);
    near(
        positive.probability * positive.learned_bits.unwrap()
            + negative.probability * negative.learned_bits.unwrap(),
        c.information_bits,
    );
}
#[test]
fn experiments_compete_for_attention_and_accept_only_matching_results() {
    let mut b = Brain::default();
    start(&mut b, None);
    b.body.alarm = 1.;
    assert_eq!(b.think(&Reflex).unwrap().action, Action::Orient);
    assert!(b.science.learner().unwrap().pending().is_none());
    b.body.alarm = 0.;
    let t = b.think(&Reflex).unwrap();
    assert_eq!(t.source, "experiment");
    assert_eq!(t.action, Action::Explore);
    let pending = b.science.learner().unwrap().pending().unwrap().clone();
    assert_eq!(pending.choice.test, 1);
    assert_eq!(b.science.learner().unwrap().completed(), 0);
    let mut b: Brain = serde_json::from_slice(&serde_json::to_vec(&b).unwrap()).unwrap();
    b.science.validate().unwrap();
    b.body.stage = Stage::Nrem;
    assert!(b.think(&Reflex).is_none());
    let result = || Command::TrialResult {
        serial: pending.serial,
        value: false,
    };
    assert!(b.execute(result(), &Reflex).is_err());
    b.body.stage = Stage::Awake;
    assert!(
        b.execute(result(), &Reflex)
            .unwrap()
            .reading
            .unwrap()
            .learned_bits
            .unwrap()
            > 0.
    );
    let study = b.science.learner().unwrap();
    assert_eq!(study.leading().unwrap().0, "reverse");
    assert_eq!(study.completed(), 1);
    assert!(b.agency.reward.novelty > 0.);
    assert!(b.execute(result(), &Reflex).is_err());
    start(&mut b, None);
    b.think(&Reflex);
    assert_ne!(
        b.science.learner().unwrap().pending().unwrap().serial,
        pending.serial
    );
    assert!(b.execute(result(), &Reflex).is_err());
}
#[test]
fn simulated_outcomes_are_isolated_from_the_choice_and_llm_context() {
    let mut a = Brain::default();
    let mut b = Brain::default();
    start(&mut a, Some(0));
    start(&mut b, Some(1));
    let left = a.think(&Reflex).unwrap();
    let right = b.think(&Reflex).unwrap();
    assert_eq!(left.source, "experiment");
    assert_eq!(
        serde_json::to_value(&left.context).unwrap(),
        serde_json::to_value(&right.context).unwrap()
    );
    let context = serde_json::to_string(&left.context).unwrap();
    assert!(!context.contains("probabilities") && !context.contains("seed"));
    assert_eq!(
        a.science
            .learner()
            .unwrap()
            .last()
            .unwrap()
            .trial
            .choice
            .test,
        b.science
            .learner()
            .unwrap()
            .last()
            .unwrap()
            .trial
            .choice
            .test
    );
    assert_eq!(a.agency.visits, [0, 0, 0]);
    assert!(a.agency.reward.novelty > 0.);
    assert!(
        a.execute(
            Command::TrialResult {
                serial: 1,
                value: true
            },
            &Reflex
        )
        .is_err()
    );
    for _ in 0..40 {
        a.think(&Reflex);
        a.advance(1);
    }
    let study = a.science.learner().unwrap();
    assert_eq!(study.completed(), 12);
    assert!(study.suggest().is_none());
    a.execute(Command::EndStudy, &Reflex).unwrap();
    assert!(a.science.learner().is_none());
}
#[test]
fn impossible_observations_trigger_model_revision_instead_of_false_certainty() {
    let mut d = design();
    for h in &mut d.hypotheses {
        h.model.nodes = vec![node("X", &[], &[0.5]), node("Y", &[], &[0.])];
    }
    let mut l = Learner::new(d).unwrap();
    assert!(l.suggest().is_none());
    l.request(1, 0).unwrap();
    let surprise = l.observe(1, true).unwrap();
    assert_eq!(surprise.learned_bits, None);
    assert!(l.contradicted());
    assert!(l.leading().is_none());
    assert!(l.request(2, 0).is_err());
}
