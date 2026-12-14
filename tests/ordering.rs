use Rule::*;
use brain::ordering::{Rule, count, solve_text};

#[test]
fn ranked_choices_handle_relative_and_absolute_clues() {
    let ask = "People: Noor, Jae, Lee, and Quinn. Lee finished below Noor. Jae finished second-to-last. Quinn finished first. Who finished second?";
    assert_eq!(solve_text(ask).unwrap().reply, "Noor");
    let ask = "On a desk, there are three keys: a brass key, a red key, and a blue key. The blue key is the rightmost. The red key is to the left of the brass key.\nOptions:\n(C) The blue key is the leftmost\n(B) The brass key is the second from the right\n(A) The red key is the rightmost\nReply with only the letter.";
    let d = solve_text(ask).unwrap();
    assert_eq!(d.reply, "B");
    assert!(d.check.contains("1 valid orders"));
    assert_eq!(solve_text("Items: pens, erasers, crayons. Pens are cheaper than crayons. Erasers are the cheapest. What is the second-most expensive?").unwrap().reply,"Pens");
    assert_eq!(solve_text("Names: Kim, Ali, Jo. Kim is taller than Jo. Ali is the tallest. Who is the second-tallest?").unwrap().reply,"Kim");
    assert_eq!(solve_text("Items: fern, ash, ivy. The ash is the oldest. The fern is newer than the ivy. What is the newest?").unwrap().reply,"Fern");
}

#[test]
fn no_picking_the_first_witness_or_skipping_unknown_clues() {
    let prefix = "Racers: Jan, Enzo, Kit. Jan finished after Enzo.";
    for (prompt, key) in [
        ("Who finished first?", "Underdetermined"),
        ("Jan finished first. Who finished first?", "Inconsistent"),
        (
            "Jan finished last. Kit finished first. Who finished second?",
            "Enzo",
        ),
        (
            "Options:\n(A) Jan finished after Enzo\n(B) Enzo finished before Jan",
            "Several",
        ),
        (
            "Options:\n(C) Jan finished first\n(D) Enzo finished last",
            "None of",
        ),
    ] {
        let ans = solve_text(&format!("{prefix} {prompt}")).unwrap();
        assert!(ans.reply.starts_with(key), "{ans:?}");
    }
    for prompt in [
        "Enzo is the cheapest. Who finished last?",
        "Rain canceled the event. Who finished last?",
        "Who finished fifth?",
        "Options:\n(A) Kit finished first\n(A) Jan finished last",
    ] {
        assert!(solve_text(&format!("{prefix} {prompt}")).is_none());
    }
    assert!(solve_text("Items: Jan, Jan, Kit. Kit is last. Who is first?").is_none());
    assert!(
        solve_text("There are two people: Jan, Lee, Kit. Kit is last. Who is first?").is_none()
    );
    assert!(count(9, &[], &[], 12).is_err());
    assert!(count(3, &[At(0, 3)], &[], 100).is_err());
    assert!(count(11, &[], &[], 1_000_000).is_err());
}

#[test]
fn enumerating_pruned_prefixes_matches_independent_base_n_search() {
    fn holds(p: &[usize], r: Rule) -> bool {
        match r {
            At(i, j) => p[i] == j,
            NotAt(i, j) => p[i] != j,
            Before(i, j) => p[i] < p[j],
            Gap(i, j, d) => p[i].abs_diff(p[j]) == d,
            Between(i, j, k) => (p[i] < p[j] && p[k] < p[i]) || (p[j] < p[i] && p[i] < p[k]),
        }
    }
    let n = 5usize;
    let mut assignments = vec![];
    for mut k in 0..n.pow(n as u32) {
        let p = (0..n)
            .map(|_| {
                let d = k % n;
                k /= n;
                d
            })
            .collect::<Vec<_>>();
        if (0..n).all(|i| p.contains(&i)) {
            assignments.push(p);
        }
    }
    assert_eq!(assignments.len(), 120);
    let mut seed = 934014u64;
    let mut r = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 40) as usize % n
    };
    for round in 0..500 {
        let mut rules = vec![];
        for _ in 0..10 {
            rules.push(match r() {
                0 => At(r(), r()),
                1 => Before(r(), r()),
                2 => Gap(r(), r(), r()),
                3 => NotAt(r(), r()),
                _ => Between(r(), r(), r()),
            });
        }
        let (facts, queries) = rules.split_at(round % 6);
        let valid = assignments
            .iter()
            .filter(|p| facts.iter().all(|f| holds(p, *f)))
            .collect::<Vec<_>>();
        let c = count(n, facts, queries, 1000).unwrap();
        assert_eq!(c.orders, valid.len(), "{facts:?}");
        assert_eq!(c.witness.is_some(), c.orders > 0);
        for (i, q) in queries.iter().enumerate() {
            assert_eq!(c.matches[i], valid.iter().filter(|p| holds(p, *q)).count());
        }
    }
}
