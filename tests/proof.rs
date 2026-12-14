use brain::proof::{Justification, Report, Theory, Verdict, parse_claim};

fn solve(theory: &str, claim: &str) -> Report {
    Theory::parse(theory)
        .unwrap()
        .solve(&parse_claim(claim).unwrap(), true)
        .unwrap()
}

#[test]
fn a_chain_has_a_checkable_certificate_with_shared_subproofs() {
    let t=Theory::parse("Nori is ready. If someone is ready then they are alert. If someone is ready then they are calm. All calm, alert people are trusted. If someone is trusted then they visit the conservatory.").unwrap();
    let goal = parse_claim("Does Nori visit the conservatory?").unwrap();
    let result = t.solve(&goal, false).unwrap();
    assert_eq!(result.verdict, Verdict::Supported);
    let proof = result.supporting.unwrap();
    assert_eq!(proof.depth, 3);
    assert_eq!(proof.steps.len(), 5);
    proof.verify(&t, &goal, None).unwrap();
    let mut bad = proof.clone();
    bad.steps[1].claim.negative = true;
    assert!(bad.verify(&t, &goal, None).is_err());
    bad = proof.clone();
    bad.steps[1].reason = Justification::Apply {
        rule: 0,
        premises: vec![3],
    };
    assert!(bad.verify(&t, &goal, None).is_err());
    bad = proof.clone();
    bad.steps[4].claim.subject = "li".into();
    assert!(bad.verify(&t, &bad.steps[4].claim, None).is_err());
    bad = proof.clone();
    bad.steps[2].reason = Justification::Given { fact: 0 };
    assert!(bad.verify(&t, &goal, None).is_err());
    bad = proof;
    bad.depth = 1;
    assert!(bad.verify(&t, &goal, None).is_err());
}

#[test]
fn explicit_negation_is_local_and_does_not_close_the_world() {
    let t = "The red kite is light. If something is light then it is not heavy. The boat is heavy. The boat is not heavy.";
    let heavy = solve(t, "Is the red kite heavy?");
    assert_eq!(heavy.verdict, Verdict::Refuted);
    assert_eq!(heavy.conflicts, 1);
    assert!(heavy.supporting.is_none());
    assert_eq!(heavy.opposing.as_ref().unwrap().depth, 1);
    let both = solve(t, "Is the boat not heavy?");
    assert_eq!(both.verdict, Verdict::Both);
    assert!(both.supporting.is_some() && both.opposing.is_some());
    assert_eq!(solve(t, "The boat is green.").verdict, Verdict::Unknown);
    assert_eq!(
        solve(
            "If someone is calm then they are ready. Uma is not ready.",
            "Uma is not calm."
        )
        .verdict,
        Verdict::Unknown
    );
}

#[test]
fn two_and_three_variable_joins_respect_identity_and_cycles() {
    let t = "Inez advises Neel. Neel advises Pia. Pia advises Tia. Tia advises Neel. If ?x advises ?y and ?y advises ?z then ?x advises ?z. If ?x advises ?y and ?y advises ?x then ?x is connected.";
    let action = solve(t, "Does Inez advise Tia?");
    assert_eq!(action.verdict, Verdict::Supported);
    assert_eq!(action.supporting.unwrap().depth, 2);
    assert_eq!(solve(t, "Does Neel advise Inez?").verdict, Verdict::Unknown);
    assert_eq!(solve(t, "Is Neel connected?").verdict, Verdict::Supported);
    assert_eq!(solve(t, "Is Inez connected?").verdict, Verdict::Unknown);
    assert_eq!(
        solve(
            "If someone is kind then they are nice. Nice people are kind.",
            "Zeta is nice."
        )
        .verdict,
        Verdict::Unknown
    );
    assert_eq!(
        solve(
            "If someone is kind and kind then they are nice. Zeta is kind.",
            "Zeta is nice."
        )
        .verdict,
        Verdict::Supported
    );
}

#[test]
fn hypotheses_need_independent_support_do_not_modify_facts_and_avoid_conflict() {
    let t=Theory::parse("Mara is warm. Mara is not quiet. If someone is alert and warm then they are ready. If someone is curious then they are alert. If someone is quiet then they are ready. If someone is busy then they are quiet.").unwrap();
    let old = t.clone();
    let q = parse_claim("Is Mara ready?").unwrap();
    let report = t.solve(&q, true).unwrap();
    assert_eq!(report.verdict, Verdict::Unknown);
    let choices = report.alternatives.unwrap();
    let suggestions = choices
        .iter()
        .map(|a| a.added.to_string())
        .collect::<Vec<_>>();
    assert_eq!(suggestions, ["mara is alert", "mara is curious"]);
    for e in &choices {
        e.proof.verify(&t, &q, Some(&e.added)).unwrap();
        assert!(e.proof.verify(&t, &q, None).is_err());
        assert!(e.proof.verify(&t, &q, Some(&q)).is_err());
        let mut augmented = t.clone();
        augmented.facts.push(e.added.clone());
        assert_eq!(
            augmented.solve(&q, false).unwrap().verdict,
            Verdict::Supported
        );
    }
    assert_eq!(old, t);
    let removed = Theory {
        facts: vec![],
        rules: t.rules.clone(),
    };
    let missing = removed.solve(&q, true).unwrap().alternatives.unwrap();
    assert!(
        missing
            .iter()
            .all(|e| !suggestions.contains(&e.added.to_string()))
    );
}

#[test]
fn malformed_or_exhausted_search_never_claims_a_proof() {
    for bad in [
        "Does Kai?",
        "Is?",
        "Tia likes.",
        "She is not angry or blue.",
        "Yara must be helpful.",
        "Does the cat?",
        "Someone is kind.",
    ] {
        assert!(parse_claim(bad).is_err(), "{bad}");
    }
    for bad in [
        "If someone is fast then they are tall unless sick.",
        "Mara is kind. Sometimes.",
        "Alice is nice or warm.",
        "If ?x knows ?y then ?z is popular.",
        "If someone is ready then it is warm.",
    ] {
        assert!(
            Theory::parse(bad)
                .and_then(|t| t.solve(&parse_claim("Alice is ready.")?, false))
                .is_err(),
            "{bad}"
        );
    }
    let people = (0..21)
        .map(|i| format!("Person{i} is calm."))
        .collect::<String>();
    let t =
        Theory::parse(&(people + "If ?x trusts ?y and ?y trusts ?z then ?x trusts ?z.")).unwrap();
    let err = t
        .solve(&parse_claim("Person1 trusts Person2.").unwrap(), false)
        .unwrap_err();
    assert!(err.to_string().contains("budget"));
}

#[test]
fn graph_reachability_matches_independent_boolean_closure() {
    // All 64 directed graphs on three vertices without initial self loops.
    let edges = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)];
    for mask in 0..64 {
        let mut path = [[false; 3]; 3];
        let mut text = "If ?x reaches ?y and ?y reaches ?z then ?x reaches ?z.".to_owned();
        for (i, &(a, b)) in edges.iter().enumerate() {
            if mask & (1 << i) != 0 {
                path[a][b] = true;
                text.push_str(&format!(" N{a} reaches N{b}."));
            }
        }
        for k in 0..3 {
            for i in 0..3 {
                for j in 0..3 {
                    path[i][j] |= path[i][k] && path[k][j];
                }
            }
        }
        let t = Theory::parse(&text).unwrap();
        for (i, row) in path.iter().enumerate() {
            for (j, &yes) in row.iter().enumerate() {
                let q = parse_claim(&format!("Does N{i} reach N{j}?")).unwrap();
                let r = t.solve(&q, false).unwrap();
                assert_eq!(
                    r.verdict,
                    if yes {
                        Verdict::Supported
                    } else {
                        Verdict::Unknown
                    },
                    "{text} {i} {j}"
                );
            }
        }
    }
}

use brain::{Action, Brain, Command, Evidence, Stimulus, cortex::Reflex, live::Live};
const CASE: &str = "Rules: Mira is trained. If someone is trained and rested then they are alert. If someone is alert then they are ready. Is Mira ready?";
#[test]
fn a_voluntary_thought_identifies_missing_evidence_but_cannot_supply_it() {
    let mut b = Brain::default();
    let mut live = Live::default();
    let say = |text: &str| Command::Say { text: text.into() };
    let (out, job) = live.step(&mut b, say(CASE), true).unwrap();
    assert!(job.is_none());
    let t = out.turn.unwrap();
    assert!(t.reply.contains("Unknown"));
    assert_eq!(t.audit.unwrap().evidence, Evidence::Insufficient);
    let old = b.investigation.as_ref().unwrap().theory.clone();
    let (out, job) = live.step(&mut b, Command::Think, true).unwrap();
    assert!(job.is_none());
    let t = out.turn.unwrap();
    assert_eq!(t.action, Action::Reflect);
    assert!(
        t.reply.contains("mira is rested") && t.reply.contains("confirm"),
        "{}",
        t.reply
    );
    assert_eq!(b.memory.working.len(), 1);
    assert_eq!(b.investigation.as_ref().unwrap().theory, old);
    let (out, _) = live
        .step(&mut b, say("Add premise: Mira is rested."), true)
        .unwrap();
    let t = out.turn.unwrap();
    assert!(t.reply.starts_with("Yes."));
    assert_eq!(t.audit.unwrap().evidence, Evidence::Exact);
    assert!(b.investigation.as_ref().unwrap().theory.facts.len() == 2);
    assert!(!b.monitor.unresolved);
    let (out, _) = live
        .step(&mut b, say("Check claim: Mira is not alert."), true)
        .unwrap();
    assert!(out.turn.unwrap().reply.starts_with("No."));
    let (out, _) = live
        .step(&mut b, say("Add premise: Mira is not alert."), true)
        .unwrap();
    assert!(out.turn.unwrap().reply.contains("conflict"));
}

#[test]
fn plain_rules_respect_the_access_gate_and_bad_premises_are_atomic() {
    let mut b = Brain::default();
    for s in [
        Stimulus {
            text: CASE.into(),
            mask: 1.,
            ..Default::default()
        },
        Stimulus {
            text: CASE.into(),
            pain: 0.91,
            ..Default::default()
        },
    ] {
        let mut copy = b.clone();
        copy.perceive(s, &Reflex).unwrap();
        assert!(copy.investigation.is_none());
    }
    let t = b
        .perceive(
            Stimulus::parse("Nils is cold. If someone is cold then they are awake. Is Nils awake?"),
            &Reflex,
        )
        .unwrap();
    assert_eq!(t.audit.unwrap().route, "rules");
    let active = b.investigation.as_ref().unwrap().clone();
    for bad in [
        "Add premise: Hello.",
        "Add premise: Nina is big. Nina is green.",
        "Rules: Maybe Nils is bright. Is Nils bright?",
    ] {
        let t = b.perceive(Stimulus::parse(bad), &Reflex).unwrap();
        assert_eq!(t.audit.unwrap().route, "rule_input");
        assert_eq!(b.investigation.as_ref().unwrap().theory, active.theory);
    }
    let before = serde_json::to_value(&b).unwrap();
    let proof = b
        .execute(
            Command::Prove {
                theory: "Jun is calm. If someone is calm and awake then they are alert.".into(),
                query: "Jun is alert.".into(),
                abduce: true,
            },
            &Reflex,
        )
        .unwrap()
        .proof
        .unwrap();
    assert_eq!(proof.alternatives.unwrap().len(), 1);
    assert_eq!(serde_json::to_value(&b).unwrap(), before);
}

#[test]
fn inquiry_prefers_a_test_that_can_resolve_both_outcomes() {
    let mut b = Brain::default();
    let text = "Rules: Jin is calm. If someone is rested then they are active. If someone is fed then they are active. If someone is not fed then they are not active. Is Jin active?";
    b.perceive(Stimulus::parse(text), &Reflex).unwrap();
    let t = b.think(&Reflex).unwrap();
    assert!(t.reply.contains("jin is fed"), "{}", t.reply);
    let t = b
        .perceive(Stimulus::parse("Add premise: Jin is not fed."), &Reflex)
        .unwrap();
    assert!(t.reply.starts_with("No."));
}
