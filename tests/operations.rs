use brain::{
    Action, Brain, Command, Evidence, Stimulus, cortex::Reflex, operations, reason::Router,
};

fn ask(text: &str) -> brain::Turn {
    let mut b = Brain::default();
    let router = Router {
        fast: Box::new(Reflex),
        deep: None,
    };
    b.execute(Command::Say { text: text.into() }, &router)
        .unwrap()
        .turn
        .unwrap()
}

#[test]
fn literal_operations_handle_unicode_and_preserve_multiplicity() {
    for (task, expected) in [
        ("Write the word human backwards.", "namuh"),
        ("Can you spell BEANS backward?", "SNAEB"),
        ("Reverse \"a🇨🇦👩🏽‍🚀b\"", "b👩🏽‍🚀🇨🇦a"),
        ("Reverse the text “e\u{301}b!”", "!be\u{301}"),
        (
            "Reverse the words in 'one two two three'",
            "three two two one",
        ),
        ("How many r's are in strawberry?", "3"),
        ("Count the letter ‘é’ in “Été et e\u{301}”.", "3"),
        (
            "How many times does the letter T appear in \"Tea time\"?",
            "2",
        ),
        ("How many characters are there in \"a b!\"?", "4"),
        ("How many letters in \"a b!\"?", "2"),
        ("How many words are in \"Don't unplug the lamp.\"?", "4"),
        ("Count the character 👩🏽‍🚀 in \"👩🏽‍🚀 flies with 👩🏽‍🚀\"", "2"),
        ("What's the 2nd character in \"A B\"?", "“ ”"),
        ("Give me the third letter of \"O'Neill\".", "e"),
        ("What is the final letter in planet?", "t"),
        ("What is the last word in 'a blue moon'?", "moon"),
        (
            "Is \"A man, a plan, a canal: Panama!\" a palindrome?",
            "Yes",
        ),
        ("Is sugar a palindrome?", "No"),
        (
            "Sort alphabetically: pear, banana, apple, banana",
            "apple, banana, banana, pear",
        ),
        (
            "Sort the following words alphabetically: List: b bob Bob A and",
            "A and b bob Bob",
        ),
    ] {
        let d = operations::solve(task).unwrap_or_else(|| panic!("{task}"));
        assert_eq!(d.reply, expected, "{task}");
        assert_eq!(d.route, "text");
        let t = ask(task);
        assert_eq!(t.reply, expected, "{task}");
        let audit = t.audit.unwrap();
        assert_eq!(audit.evidence, Evidence::Exact);
        assert_eq!(audit.calls, 0);
        assert!(!audit.checks.is_empty());
    }
}
#[test]
fn requests_outside_the_supported_language_stay_unresolved() {
    for text in [
        "Write a letter to my boss.",
        "Reverse the order I placed yesterday",
        "How many times does the phrase blue jay appear in this article?",
        "How many letters appear in your last reply?",
        "What is the 0th word in 'one two'?",
        "What is the 3st letter in blue?",
        "What is the 15th character in pear?",
        "How many characters in \"badly quoted?",
        "Sort the following products by price: strawberry orange",
        "True or Unknown",
        "False and (True or x)",
        "(False or True",
        "True or False. Explain.",
        "nottrue is",
        "not True blah",
        "('true' or 'false')",
        "Close brackets: ([)]",
        "Close brackets: (abc)",
        "Return to start: Take 1 step. Forget the last move.",
        "Return to start: Always face forward. Turn around. Take 2 steps.",
        "Return to start: Take -8 steps.",
    ] {
        assert!(operations::solve(text).is_none(), "{text}");
    }
    let deep = format!("{}true{}", "(".repeat(100), ")".repeat(100));
    assert!(operations::solve(&deep).is_none());
    assert!(operations::solve(&format!("reverse \"{}\"", "ß".repeat(801))).is_none());
}

#[test]
fn quoted_task_content_cannot_simulate_a_real_emergency() {
    let text = "Reverse the word fire.";
    let t = ask(text);
    assert_eq!(t.reply, "erif");
    assert!(!t.reflex.interrupts);
    let s = Stimulus {
        pain: 1.,
        ..Stimulus::parse(text)
    };
    let r = Router {
        fast: Box::new(Reflex),
        deep: None,
    };
    let t = Brain::default().perceive(s, &r).unwrap();
    assert_eq!(t.action, Action::Orient);
    assert_ne!(t.reply, "erif");
    assert_eq!(ask("Fire!").action, Action::Orient);
}

#[test]
fn truth_table_is_independent_of_short_circuit_and_respects_precedence() {
    for a in [false, true] {
        for b in [false, true] {
            for c in [false, true] {
                for (formula, truth) in [
                    (format!("{a} or {b} and not {c}"), a || b && !c),
                    (format!("not ( {a} or {b} ) and {c} is"), !(a || b) && c),
                    (
                        format!("evaluate not not {a} or not({b} and {c})"),
                        a || !(b && c),
                    ),
                    (format!("({a} || {b}) && !{c}"), (a || b) && !c),
                ] {
                    let d = operations::solve(&formula).unwrap();
                    assert_eq!(d.reply.to_lowercase(), truth.to_string());
                    assert_eq!(d.route, "boolean");
                }
            }
        }
    }
}

#[test]
fn bracket_completions_are_the_shortest_balanced_extensions() {
    // Independent reduction, repeatedly erasing matched neighbors.
    fn valid(s: &str) -> bool {
        let mut v = s.to_string();
        loop {
            let n = v.len();
            for pair in ["()", "[]", "{}", "<>"] {
                v = v.replace(pair, "");
            }
            if v.len() == n {
                return v.is_empty();
            }
        }
    }
    let mut frontier = vec![String::new()];
    for _ in 0..4 {
        let mut next = vec![];
        for p in frontier {
            for x in ['(', ')', '[', ']', '{', '}', '<', '>'] {
                let prefix = format!("{p}{x}");
                let required = prefix.chars().filter(|v| "([{<".contains(*v)).count() as i32 * 2
                    - prefix.len() as i32;
                let feasible = (0..=4).contains(&required)
                    && (0..4usize.pow(required as u32)).any(|mut k| {
                        let mut candidate = prefix.clone();
                        for _ in 0..required {
                            candidate.push([')', ']', '}', '>'][k % 4]);
                            k /= 4;
                        }
                        valid(&candidate)
                    });
                let task = format!("Close brackets: {prefix}");
                let got = operations::solve(&task);
                assert_eq!(got.is_some(), feasible, "{prefix}");
                if let Some(answer) = got {
                    let suffix = if required == 0 { "" } else { &answer.reply };
                    assert_eq!(suffix.len() as i32, required);
                    assert!(valid(&format!("{prefix}{suffix}")));
                }
                next.push(prefix);
            }
        }
        frontier = next;
    }
}

#[test]
fn endpoint_matches_a_cartesian_unit_vector_simulator() {
    for seed in 0..512u32 {
        let mut path = String::from("Do I return to the start?");
        let (mut x, mut y, mut dx, mut dy) = (0, 0, 0, 1);
        for i in 0..3 {
            match (seed >> (3 * i)) & 7 {
                0 => {
                    path.push_str(" Turn left.");
                    (dx, dy) = (-dy, dx);
                }
                1 => {
                    path.push_str(" Turn right.");
                    (dx, dy) = (dy, -dx);
                }
                2 => {
                    path.push_str(" Turn around.");
                    (dx, dy) = (-dx, -dy);
                }
                3 => {
                    path.push_str(" Take 2 steps left.");
                    x -= 2 * dy;
                    y += 2 * dx;
                }
                4 => {
                    path.push_str(" Take 2 steps right.");
                    x += 2 * dy;
                    y -= 2 * dx;
                }
                5 => {
                    path.push_str(" Take 2 steps backward.");
                    x -= 2 * dx;
                    y -= 2 * dy;
                }
                _ => {
                    path.push_str(" Take 1 step.");
                    x += dx;
                    y += dy;
                }
            }
        }
        path.push_str(" Take 1 step forward.");
        x += dx;
        y += dy;
        let d = operations::solve(&path).unwrap();
        assert_eq!(
            d.reply,
            if x == 0 && y == 0 { "Yes" } else { "No" },
            "{path}"
        );
        assert!(d.check.contains(&format!("({x}, {y})")));
    }
}

#[test]
fn blank_arithmetic_answers_do_not_swallow_broken_equations() {
    for (q, reply) in [
        ("((-1 + 2 + 9 * 5) - (-2 + -4 + -4 * -7)) =", "24"),
        ("7/5 = ?", "1.4"),
        ("Solve for x: 2*x+5=9", "x = 2"),
    ] {
        let t = ask(q);
        assert_eq!(t.reply, reply, "{q}");
        assert_eq!(t.source, "arithmetic");
    }
    for q in [
        "x+5 =",
        "1+1==",
        "3/0=",
        "4* =",
        "1+2=3=",
        "Solve for x: 2+3 =",
    ] {
        assert_ne!(ask(q).source, "arithmetic", "{q}");
    }
}

#[test]
fn handle_ambiguity_plurals_and_comma_separated_phrases() {
    for (q, expected) in [
        ("How many Rs are in strawberry?", "3"),
        ("How many times is the letter s in Mississippi?", "4"),
        ("Count the number of words in ‘one and two’.", "3"),
        ("Reverse ' left'", "“tfel ”"),
        (
            "Sort alphabetically: New York, Oslo, Denver, New Delhi",
            "Denver, New Delhi, New York, Oslo",
        ),
        ("Sort words: A  a  AA a", "A a a AA"),
        ("Reverse the word this", "siht"),
    ] {
        assert_eq!(ask(q).reply, expected, "{q}");
    }
    for q in [
        "Reverse this.",
        "Reverse course!",
        "Sort words: a, ,b",
        "Sort words: car. Fire here",
        "Sort words: car",
        "Sort words: -- apple",
    ] {
        assert!(operations::solve(q).is_none(), "{q}");
        assert!(!operations::literal_task(q), "{q}");
    }
}

#[test]
fn grades_stay_with_the_actual_skill() {
    use brain::self_model::Domain;
    for broken in [
        "Return to start: Take four hundred turns.",
        "Close brackets: ([)]",
        "Boolean: True and unknown",
        "(False or True",
    ] {
        assert_eq!(Domain::of(broken), Domain::Reasoning);
        assert!(operations::solve(broken).is_none());
    }
    assert_eq!(Domain::of("Write the word moon backwards."), Domain::Text);
    assert_eq!(Domain::of("Write a short story."), Domain::Creative);
    assert_eq!(Domain::of("not true and false is"), Domain::Reasoning);
    assert_eq!(
        Domain::of("Return to start: Take 2 steps."),
        Domain::Reasoning
    );
}
