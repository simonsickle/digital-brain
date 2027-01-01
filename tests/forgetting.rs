use brain::{cortex::Reflex, *};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    process::{Command as Process, Output, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
};

const DAY: u64 = 1440;
const FACT: &str = "The copper kettle belongs to Orla.";

fn near(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() <= tolerance, "{a} is not close to {b}");
}
fn episode(minute: u64, text: &str, salience: f64) -> Episode {
    serde_json::from_value(json!({
        "minute":minute, "text":text, "reply":"", "salience":salience, "valence":0., "speaker":""
    }))
    .unwrap()
}
/// A memory of one fact heard at these minutes without any sleep.
fn heard(minutes: impl IntoIterator<Item = u64>, salience: f64) -> Memory {
    let mut m = Memory::default();
    for minute in minutes {
        m.encode(episode(minute, FACT, salience), 4);
        m.consolidate(minute);
    }
    m
}
fn activation(m: &Memory, now: u64) -> f64 {
    let t = m.long_term.iter().find(|t| t.gist == FACT).unwrap();
    m.activation(t, now)
}
fn say(b: &mut Brain, text: &str) -> Turn {
    b.perceive(Stimulus::parse(text), &Reflex).unwrap()
}
/// Advance and count the minutes that began asleep.
fn pass(b: &mut Brain, minutes: u64) -> u64 {
    let mut asleep = 0;
    for _ in 0..minutes {
        asleep += u64::from(b.body.stage != Stage::Awake);
        b.advance(1);
    }
    asleep
}
/// Run one status command in a new process that loads this state.
fn resume(state: &Value) -> Output {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("forgetting-{}-{id}.brain", std::process::id()));
    fs::write(&path, serde_json::to_vec(state).unwrap()).unwrap();
    let mut child = Process::new(env!("CARGO_BIN_EXE_brain"))
        .args(["run", "--state", path.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // A rejected state closes the pipe before the command arrives.
    let _ = writeln!(child.stdin.take().unwrap(), r#"{{"op":"status"}}"#);
    let out = child.wait_with_output().unwrap();
    fs::remove_file(path).unwrap();
    out
}

#[test]
fn a_single_hearing_follows_the_human_forgetting_curve() {
    let m = heard([500], 0.);
    assert_eq!(m.long_term[0].strength, 1.);
    // 20^-.167, 1440^-.167 and 44640^-.167, worked out separately.
    for (age, expected) in [(20, 0.6064), (DAY, 0.2969), (31 * DAY, 0.1673)] {
        near(activation(&m, 500 + age), expected, 0.0001);
    }
    let mut m = m;
    m.consolidate(500 + DAY);
    near(m.long_term[0].strength, 0.2969, 0.0001);
}

#[test]
fn cramming_wins_after_ten_minutes_and_spacing_wins_after_a_week() {
    // Sums worked out separately. The four decays are 0.167, 0.399, 0.6056
    // and 0.7681 a minute apart, but 0.167, 0.2359, 0.2701 and 0.2923 a day apart.
    for (gap, soon, later) in [(1, 1.4272, 0.2444), (DAY, 1.0498, 0.4568)] {
        let m = heard((0..4).map(|i| 500 + i * gap), 0.);
        let last = 500 + 3 * gap;
        near(activation(&m, last + 10), soon, 0.0001);
        near(activation(&m, last + 7 * DAY), later, 0.0001);
        assert_eq!(m.long_term[0].count, 4);
    }
}

#[test]
fn a_week_of_nights_weakens_an_unrehearsed_memory() {
    let mut b = Brain::default();
    say(&mut b, FACT);
    let start = b.memory.working[0].minute;
    let salience = b.memory.working[0].salience;
    let mut asleep = 0;
    let mut days = vec![];
    for _ in 0..7 {
        asleep += pass(&mut b, DAY);
        let age = (b.body.minute - start) as f64 - 0.9 * asleep as f64;
        let expected = age.powf(-0.167 * (1. - 0.15 * salience));
        near(activation(&b.memory, b.body.minute), expected, 1e-9);
        days.push((expected, b.memory.long_term[0].strength));
    }
    assert!(b.memory.replays > 20 && asleep > 2000);
    assert!(days.windows(2).all(|d| d[1].0 < d[0].0 && d[1].1 < d[0].1));
    assert!(days[6].1 < 0.3, "{days:?}");
    let t = &b.memory.long_term[0];
    assert_eq!((t.count, t.exposures.len(), t.minute), (1, 1, start));
}

#[test]
fn twelve_hours_with_a_night_cost_less_than_twelve_hours_awake() {
    let retain = |hour: u64| {
        let mut b = Brain::default();
        b.advance((hour * 60 - b.body.minute) as u32);
        say(&mut b, FACT);
        let e = b.memory.working[0].clone();
        let asleep = pass(&mut b, 12 * 60 - 1);
        b.memory.consolidate(b.body.minute);
        let decay = 0.167 * (1. - 0.15 * e.salience);
        let kept = activation(&b.memory, b.body.minute);
        near(kept, (720. - 0.9 * asleep as f64).powf(-decay), 1e-9);
        (asleep, kept)
    };
    let (awake, day) = retain(9);
    let (asleep, night) = retain(21);
    assert!(awake == 0 && asleep > 360, "{awake} {asleep}");
    assert!(night > day + 0.02, "{night} {day}");
}

#[test]
fn salience_slows_forgetting_without_adding_strength() {
    let (dull, vivid) = (heard([500], 0.), heard([500], 1.));
    assert_eq!(activation(&dull, 500), activation(&vivid, 500));
    let mut last = 1.;
    for age in [20, DAY, 7 * DAY, 31 * DAY] {
        let t = age as f64;
        let advantage = activation(&vivid, 500 + age) / activation(&dull, 500 + age);
        near(advantage, t.powf(0.15 * 0.167), 1e-9);
        assert!(advantage > last);
        last = advantage;
    }
}

#[test]
fn a_dream_uses_a_memory_without_rehearsing_it() {
    let mut m = heard([500, 500 + DAY], 0.4);
    m.encode(episode(500 + DAY, "Tomas moved the ladder.", 0.2), 4);
    m.consolidate(500 + DAY);
    let before = json!(m.long_term);
    for i in 0..100 {
        m.replay(500 + DAY + i);
        assert_eq!(m.last_replay.len(), 2);
    }
    assert_eq!(m.replays, 100);
    assert_eq!(json!(m.long_term), before);
}

#[test]
fn a_voluntary_rehearsal_strengthens_a_memory_without_hearing_it_again() {
    let mut b = Brain::default();
    say(&mut b, FACT);
    b.advance(2 * DAY as u32 + 300);
    assert_eq!(b.body.stage, Stage::Awake);
    b.goal = "Return the copper kettle to Orla".into();
    b.wiring.limbic.bias.insert(Action::Reflect, 5.);
    let before = b.memory.long_term[0].clone();
    let earlier = activation(&b.memory, b.body.minute);
    let now = b.body.minute;
    b.think(&Reflex).unwrap();
    assert_eq!(b.attention.reflection, FACT);
    let t = &b.memory.long_term[0];
    assert_eq!((t.count, t.minute), (before.count, before.minute));
    assert_eq!(t.exposures.len(), 2);
    let rehearsal = &t.exposures[1];
    assert!((now..=b.body.minute).contains(&rehearsal.minute));
    near(rehearsal.decay, 0.167 + 0.05 * earlier, 1e-4);
    // A week later the rehearsed memory is still ahead of its twin.
    let later = b.body.minute + 7 * DAY;
    let twin = b.memory.activation(&before, later);
    assert!(activation(&b.memory, later) > 1.4 * twin);
}

#[test]
fn a_thousand_repetitions_stay_bounded_and_older_ones_still_count() {
    let mut m = heard((0..1000).map(|i| 500 + i * DAY), 0.3);
    m.validate(500 + 999 * DAY).unwrap();
    let t = &m.long_term[0];
    assert_eq!(
        (t.count, t.exposures.len(), t.exposures[0].minute),
        (1000, 8, 500)
    );
    assert!(serde_json::to_vec(&m).unwrap().len() < 2000);
    m.consolidate(500 + 1100 * DAY);
    assert!((0.0..=1.).contains(&m.long_term[0].strength));
    // Keep every one of thirty daily exposures in the test and compare.
    let mut all: Vec<(f64, f64)> = vec![];
    let sum = |all: &[(f64, f64)], now: f64| -> f64 {
        all.iter().map(|(t, d)| (now - t).max(1.).powf(-d)).sum()
    };
    for i in 0..30 {
        let t = (500 + i * DAY) as f64;
        all.push((t, 0.167 + 0.232 * sum(&all, t)));
    }
    let m = heard((0..30).map(|i| 500 + i * DAY), 0.);
    for days in [1, 7, 30] {
        let now = 500 + (29 + days) * DAY;
        let exact = sum(&all, now as f64);
        near(activation(&m, now), exact, 0.1 * exact);
    }
}

#[test]
fn a_weak_memory_is_still_found_when_it_is_the_best_match() {
    let mut m = heard([500], 0.);
    let year = 500 + 365 * DAY;
    for i in 0..60 {
        m.encode(episode(year + i, &format!("Kettle {i} is on sale."), 1.), 4);
    }
    m.consolidate(year + 60);
    let t = m.long_term.last().unwrap();
    assert_eq!(t.gist, FACT);
    assert!(t.strength < 0.12);
    assert_eq!(m.recall("Who owns the copper kettle?", 0., 1), [FACT]);
}

#[test]
fn a_moving_event_outlasts_a_flood_of_dull_talk() {
    let mut m = heard([500], 0.8);
    m.encode(episode(501, "The bus was on time.", 0.2), 4);
    for i in 0..150 {
        let minute = 500 + DAY + i;
        m.encode(episode(minute, &format!("Bus {i} passed."), 0.2), 4);
    }
    m.consolidate(500 + DAY + 150);
    assert_eq!((m.long_term.len(), m.evicted), (128, 24));
    let has = |s: &str| m.long_term.iter().any(|t| t.gist == s);
    assert!(has(FACT) && has("Bus 149 passed.") && !has("The bus was on time."));
}

#[test]
fn a_correction_from_today_outranks_an_equal_match_from_last_week() {
    let mut b = Brain::default();
    say(&mut b, "The spare key is under the green pot.");
    b.advance(7 * DAY as u32 + 300);
    // A week alone would otherwise crowd the recollection out of awareness.
    b.body.loneliness = 0.2;
    say(&mut b, "The spare key is under the blue pot.");
    // Enough talk to push the correction out of working memory.
    for i in 0..8 {
        say(&mut b, &format!("Boat {i} left."));
    }
    assert!(b.memory.episodic.iter().any(|e| e.text.contains("blue")));
    let t = say(&mut b, "Remember where the spare key is");
    assert_eq!(
        t.context.unwrap().recalled,
        [
            "The spare key is under the blue pot.",
            "The spare key is under the green pot."
        ]
    );
}

/// A state saved after the fact was heard `count` times, without the fields
/// added for the forgetting curve.
fn old_state(count: u64) -> Value {
    let mut b = Brain::default();
    say(&mut b, FACT);
    b.advance(2 * DAY as u32);
    let mut v = json!(b);
    let m = v["memory"].as_object_mut().unwrap();
    m.remove("slept").unwrap();
    let t = m["long_term"][0].as_object_mut().unwrap();
    t.remove("exposures").unwrap();
    t.remove("folded").unwrap();
    t["count"] = json!(count);
    // What two nights of replay used to leave behind.
    t["strength"] = json!(0.97);
    v
}

#[test]
fn an_older_state_loads_and_forgets_from_its_last_known_minute() {
    for (count, decays) in [
        (1, vec![0.167]),
        (3, vec![0.167, 0.399, 0.631]),
        (40, vec![0.167, 0.399, 0.631, 0.863, 1., 1., 1., 1.]),
    ] {
        let old = old_state(count);
        let mut b: Brain = serde_json::from_value(old.clone()).unwrap();
        b.memory.validate(b.body.minute).unwrap();
        let age = (b.body.minute - b.memory.long_term[0].minute) as f64;
        let expected: f64 = decays.iter().map(|d| age.powf(-d)).sum();
        near(activation(&b.memory, b.body.minute), expected, 1e-9);
        assert_eq!(b.memory.long_term[0].count, count);
        b.advance(DAY as u32);
        let strength = b.memory.long_term[0].strength;
        assert!(strength < expected && strength > 0.2, "{strength}");
        let out = resume(&old);
        assert!(out.status.success(), "{out:?}");
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(
            v["brain"]["memory"]["long_term"][0]["exposures"]
                .as_array()
                .unwrap()
                .len(),
            decays.len()
        );
    }
}

#[test]
fn an_impossible_history_is_rejected() {
    let mut b = Brain::default();
    say(&mut b, FACT);
    b.advance(2 * DAY as u32);
    let state = json!(b);
    assert!(resume(&state).status.success());
    let mut talk = Brain::default();
    say(&mut talk, FACT);
    let state_with_talk = json!(talk);
    assert!(resume(&state_with_talk).status.success());
    for part in ["working", "episodic"] {
        for (key, value) in [
            ("salience", json!(7.)),
            ("salience", json!(-0.1)),
            ("minute", json!(talk.body.minute + 1)),
        ] {
            let mut bad = state_with_talk.clone();
            let mut episode = bad["memory"]["working"][0].clone();
            episode[key] = value.clone();
            bad["memory"][part] = json!([episode]);
            let out = resume(&bad);
            let message = String::from_utf8_lossy(&out.stderr).into_owned();
            assert!(!out.status.success(), "{part} {key} = {value}");
            assert!(message.contains("invalid memory history"), "{message}");
        }
    }
    let trace = "/memory/long_term/0";
    let exposure = format!("{trace}/exposures/0");
    let many = vec![state.pointer(&exposure).unwrap().clone(); 9];
    for (path, value) in [
        (format!("{exposure}/decay"), json!(0.)),
        (format!("{exposure}/decay"), json!(-0.2)),
        (format!("{exposure}/decay"), json!(1.01)),
        (format!("{exposure}/decay"), Value::Null),
        (format!("{exposure}/minute"), json!(b.body.minute + 1)),
        (format!("{exposure}/slept"), json!(b.memory.slept + 1)),
        (format!("{trace}/exposures"), json!(many)),
        (format!("{trace}/folded"), json!(-0.1)),
        ("/memory/slept".into(), json!(b.body.minute + 1)),
    ] {
        let mut bad = state.clone();
        *bad.pointer_mut(&path).unwrap() = value.clone();
        let out = resume(&bad);
        assert!(!out.status.success(), "{path} = {value}");
        if !value.is_null() {
            let message = String::from_utf8_lossy(&out.stderr).into_owned();
            assert!(message.contains("invalid memory history"), "{message}");
        }
    }
}

/// Hear the bell with this outcome, then wait. Ten minutes in all.
fn bell(b: &mut Brain, threat: f64) {
    let s = Stimulus {
        text: "A bell sounds".into(),
        cue: "bell".into(),
        threat,
        ..Default::default()
    };
    b.perceive(s, &Reflex).unwrap();
    b.advance(9);
}
fn fear(b: &Brain) -> f64 {
    b.learning.cues["bell"].expected_danger(b.body.minute)
}
fn afraid() -> Brain {
    let mut b = Brain::default();
    for _ in 0..6 {
        bell(&mut b, 0.9);
    }
    b
}
fn reassured() -> Brain {
    let mut b = afraid();
    for _ in 0..12 {
        bell(&mut b, 0.);
    }
    b
}
/// What six pairings teach at a rate of 0.55 per trial.
fn learned() -> f64 {
    0.9 * (1. - 0.45_f64.powi(6))
}

#[test]
fn safe_outcomes_hide_a_fear_without_erasing_it() {
    near(fear(&afraid()), learned(), 1e-12);
    let b = reassured();
    // Twelve safe trials at 0.22 used to leave this much of the danger itself.
    let left = learned() * 0.78_f64.powi(12);
    assert!(fear(&b) <= left + 0.005, "{} {left}", fear(&b));
    let p = &b.learning.cues["bell"];
    near(p.danger, learned(), 1e-12);
    assert!(p.safety > 0.8 && p.safety <= p.danger);
}

#[test]
fn fear_returns_in_part_as_days_pass() {
    let b = reassured();
    let p = &b.learning.cues["bell"];
    let mut last = fear(&b);
    for (days, low, high) in [(1, 0.15, 0.5), (10, 0.5, 0.85), (365, 0.85, 0.99)] {
        let mut later = b.clone();
        later.advance(days * DAY as u32);
        let since = (later.body.minute - p.safe_minute) as f64 / 1440.;
        near(
            fear(&later),
            p.danger - p.safety / (1. + since).sqrt(),
            1e-12,
        );
        let share = fear(&later) / learned();
        assert!((low..high).contains(&share), "{share} after {days} days");
        assert!(fear(&later) > last);
        last = fear(&later);
        // The brain itself expects this much when the bell next sounds.
        bell(&mut later, 0.);
        near(later.learning.predicted_danger, last, 1e-12);
    }
}

#[test]
fn a_returned_fear_is_calmed_faster_than_the_first_time() {
    let trials = |b: &mut Brain| {
        let mut n = 0;
        while fear(b) > 0.1 {
            bell(b, 0.);
            n += 1;
        }
        n
    };
    let first = trials(&mut afraid());
    let mut b = reassured();
    b.advance(10 * DAY as u32);
    assert!(fear(&b) > 0.5);
    let again = trials(&mut b);
    assert!(first >= 8 && again < first / 2, "{first} {again}");
}

#[test]
fn an_old_fear_is_relearned_faster_than_a_new_one() {
    let mut naive = Brain::default();
    bell(&mut naive, 0.9);
    near(fear(&naive), 0.55 * 0.9, 1e-12);
    let mut b = reassured();
    let safety = b.learning.cues["bell"].safety;
    bell(&mut b, 0.9);
    assert!(fear(&b) > 0.85);
    assert!(b.learning.cues["bell"].safety < 0.1 * safety);
    // A milder outcome restores no more than it shows.
    let mut mild = reassured();
    bell(&mut mild, 0.3);
    near(fear(&mild), 0.3, 0.005);
}

#[test]
fn random_histories_are_met_with_as_much_alarm_as_under_the_former_rule() {
    let mut b = Brain::default();
    let mut seed = 7_u32;
    let mut draw = |n: u32| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) % n
    };
    // The former rule moved one value both ways and forgot nothing.
    let mut former = 0.;
    let (mut trials, mut alarms) = (0, 0);
    for _ in 0..600 {
        let threat = [0., 0., 0., 0.2, 0.5, 0.7, 0.8, 0.9, 1.][draw(9) as usize];
        let before = b.learning.cues.get("bell").cloned().unwrap_or_default();
        let expected = before.expected_danger(b.body.minute);
        bell(&mut b, threat);
        let after = &b.learning.cues["bell"];
        // Sleep and competing signals can keep the bell from being heard.
        if after.exposures > before.exposures {
            trials += 1;
            // A cue evokes 0.76 of what it predicts. From 0.65 the agent orients.
            alarms += u32::from(0.76 * former >= 0.65);
            assert!(expected >= former - 1e-12, "{expected} {former}");
            let rate = if threat > former { 0.55 } else { 0.22 };
            former += rate * (threat - former);
            assert!(after.danger >= before.danger);
            assert!((0.0..=1.).contains(&after.safety));
            assert!(fear(&b) >= threat.min(after.danger) - 1e-12);
            assert!(fear(&b) >= former - 1e-12, "{} {former}", fear(&b));
        }
        b.advance([0, 60, DAY as u32, 5 * DAY as u32][draw(4) as usize]);
    }
    assert!(trials > 200 && alarms > 10, "{trials} {alarms}");
}

#[test]
fn milder_shocks_months_apart_never_talk_the_alarm_down() {
    // Each is a little safer than expected. Their relief must not add up
    // faster than the evidence does.
    let mut b = Brain::default();
    for _ in 0..12 {
        bell(&mut b, 1.);
        b.advance(9);
    }
    let mut former = 1. - 0.45_f64.powi(b.learning.cues["bell"].exposures as i32);
    for _ in 0..4 {
        b.advance(30 * DAY as u32 + 600);
        let heard = b.learning.cues["bell"].exposures;
        bell(&mut b, 0.8);
        if b.learning.cues["bell"].exposures > heard {
            former += 0.22 * (0.8 - former);
        }
        assert!(fear(&b) >= former - 1e-12, "{} {former}", fear(&b));
    }
    assert!(0.76 * fear(&b) >= 0.65, "{}", fear(&b));
}

#[test]
fn learned_safety_is_optional_on_load_and_checked() {
    let b = reassured();
    let state = json!(b);
    let mut old = state.clone();
    let p = old["learning"]["cues"]["bell"].as_object_mut().unwrap();
    p.remove("safety").unwrap();
    p.remove("safe_minute").unwrap();
    p.remove("usual").unwrap();
    p["danger"] = json!(0.045);
    let mut restored: Brain = serde_json::from_value(old.clone()).unwrap();
    assert_eq!(fear(&restored), 0.045);
    // The former value was the average, so it goes on from there.
    bell(&mut restored, 0.);
    near(fear(&restored), 0.78 * 0.045, 1e-4);
    assert!(resume(&old).status.success() && resume(&state).status.success());
    for (key, value) in [
        ("safety", json!(1.2)),
        ("safety", json!(-0.1)),
        ("danger", json!(1.2)),
        ("safe_minute", json!(b.body.minute + 1)),
        ("usual", json!(1.2)),
        ("usual", json!(-0.1)),
    ] {
        let mut bad = state.clone();
        bad["learning"]["cues"]["bell"][key] = value;
        let out = resume(&bad);
        let message = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(!out.status.success() && message.contains("invalid cue history"));
    }
}
