use brain::{
    Brain, Command, Evidence, Stimulus,
    cortex::Reflex,
    deduction::{Verdict, entails, positions, wait_minutes},
    exact::evaluate,
    reason::Router,
};
fn plain() -> Router {
    Router {
        fast: Box::new(Reflex),
        deep: None,
    }
}
#[test]
fn exact_decimals_linear_equations_and_checked_programs() {
    for (s, n) in [
        ("0.1+0.2", "0.3"),
        ("1/3+1/6", "0.5"),
        ("7/12", "7/12"),
        ("-1/8", "-0.125"),
        ("x/3+7=10", "9"),
        ("2x+5=5*x-19", "8"),
        ("2^3^2", "512"),
        ("-2^2", "-4"),
        ("4^-2", "0.0625"),
        ("20% of 36.5", "7.3"),
        ("apples=73; cartons=ceil(apples/6);cartons*1.25", "16.25"),
        ("max(abs(-2),min(3,4))", "3"),
        ("mod(-1,7)", "6"),
    ] {
        assert_eq!(evaluate(s).unwrap().result, n, "{s}");
    }
    for i in -50..=50 {
        for m in 1..=13 {
            let s = format!("{m}x+39={}", m * i + 39);
            assert_eq!(evaluate(&s).unwrap().result, i.to_string());
        }
    }
}
#[test]
fn rejects_untrusted_or_unsupported_math() {
    for s in [
        "1/0",
        "x=x",
        "x=x+9",
        "3x*x=1",
        "2/x=3",
        "1 0 +2",
        "a=2;a=1;a",
        "a=2;not_a",
        "system('x')",
        "1;2;3",
        "3*4foobar",
        "0^-2",
        "2^999999",
        "10^16^16",
        "a=10^16;b=a^16;b^16",
        "NaN",
        "x=1;x=2",
        "1%7",
    ] {
        assert!(evaluate(s).is_err(), "{s}");
    }
    assert!(evaluate(&"(".repeat(500)).is_err());
}
#[test]
fn interval_wait_matches_brute_force() {
    for first in (0..1440).step_by(113) {
        for period in 1..=123 {
            for t in (0..1440).step_by(31) {
                let actual = wait_minutes(first, period, t).unwrap();
                let target = (first..3000)
                    .step_by(period as usize)
                    .find(|&p| p >= t)
                    .unwrap();
                assert_eq!(actual, target - t);
            }
        }
    }
    assert_eq!(wait_minutes(2, 0, 7), None);
}
#[test]
fn ordering_matches_all_permutations() {
    // Each of six pairs is unconstrained, forward or reverse. Includes cycles.
    let names = ["A", "B", "C", "D"];
    let pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let mut tested = 0;
    for mut mask in 1..3_u32.pow(6) {
        let mut edges = vec![];
        for (i, j) in pairs {
            match mask % 3 {
                1 => edges.push((names[i], names[j])),
                2 => edges.push((names[j], names[i])),
                _ => {}
            }
            mask /= 3;
        }
        if !names
            .iter()
            .all(|k| edges.iter().any(|(a, b)| a == k || b == k))
        {
            continue;
        }
        let mut orders = vec![];
        for a in names {
            for b in names {
                for c in names {
                    for d in names {
                        let order = [a, b, c, d];
                        if !names.iter().all(|k| order.contains(k)) {
                            continue;
                        }
                        if edges.iter().all(|(x, y)| {
                            order.iter().position(|k| k == x) < order.iter().position(|k| k == y)
                        }) {
                            orders.push(order);
                        }
                    }
                }
            }
        }
        let result = positions(&edges);
        if orders.is_empty() {
            assert!(result.is_err());
            continue;
        }
        let result = result.unwrap();
        for (k, v) in result {
            let pos: Vec<_> = orders
                .iter()
                .map(|o| o.iter().position(|name| *name == k).unwrap() + 1)
                .collect();
            assert_eq!(v, (*pos.iter().min().unwrap(), *pos.iter().max().unwrap()));
        }
        tested += 1;
    }
    assert!(tested > 300);
}
#[test]
fn categorical_reasoning_checks_possible_counterexamples() {
    assert_eq!(
        entails(
            &["All owls are birds", "No birds are fish"],
            "No owls are fish"
        )
        .unwrap(),
        Verdict::Entailed
    );
    assert_eq!(
        entails(&["All owls are birds"], "Some owls are birds").unwrap(),
        Verdict::Undetermined
    );
    assert_eq!(
        entails(
            &["All owls are birds", "Some birds are blue"],
            "Some owls are blue"
        )
        .unwrap(),
        Verdict::Undetermined
    );
    assert_eq!(
        entails(
            &["Some owls are birds", "No birds are blue"],
            "All owls are blue"
        )
        .unwrap(),
        Verdict::Impossible
    );
    assert_eq!(
        entails(
            &["Some owls are birds", "No birds are owls"],
            "Some birds are blue"
        )
        .unwrap(),
        Verdict::Inconsistent
    );
}
#[test]
fn router_audits_and_avoids_extra_model_calls() {
    for (text, want, route) in [
        ("What is 12.5% of 320?", "40", "arithmetic"),
        ("Solve 2x + 7 = 25", "x = 9", "arithmetic"),
        (
            "A train leaves every 18 minutes starting at 09:00. Arriving at 10:08, how many minutes must I wait for the next departure?",
            "4 minutes",
            "schedule",
        ),
        (
            "Pia arrived before Jae but after Lev. Nia arrived before Lev. Who arrived second?",
            "Lev",
            "order",
        ),
        (
            "All birds are animals. No animals are rocks. Must no birds be rocks?",
            "Yes.",
            "logic",
        ),
        (
            "All birds are animals. Some animals are pets. Must some birds be pets?",
            "It does not follow.",
            "logic",
        ),
        (
            "All birds are animals. No animals are rocks. Does it follow that no birds are rocks?",
            "Yes.",
            "logic",
        ),
    ] {
        let t = Brain::default()
            .perceive(Stimulus::parse(text), &plain())
            .unwrap();
        let a = t.audit.unwrap();
        assert_eq!(a.calls, 0);
        assert_eq!(a.route, route);
        assert!(t.reply.starts_with(want), "{text} -> {}", t.reply);
    }
}
#[test]
fn grading_updates_reliability_without_reward() {
    let mut b = Brain::default();
    let t = b.perceive(Stimulus::parse("3+4"), &plain()).unwrap();
    assert_eq!(t.audit.unwrap().confidence, None);
    b.execute(Command::Grade { correct: false }, &plain())
        .unwrap();
    assert!(b.monitor.unresolved);
    assert!(
        b.execute(Command::Grade { correct: true }, &plain())
            .is_err()
    );
    let t = b
        .perceive(Stimulus::parse("1/4"), &plain())
        .unwrap()
        .audit
        .unwrap();
    assert_eq!(t.confidence, Some(1. / 3.));
    assert_eq!(t.evidence, Evidence::Exact);
    assert!(b.learning.habits.is_empty());
    assert_eq!(b.monitor.history[&t.key()].brier(), Some(0.25));
}
