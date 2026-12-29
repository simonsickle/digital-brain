//! Learned expectations about cues and people when their tables are full.
use brain::{Brain, Stimulus, cortex::Reflex};

fn sense(b: &mut Brain, cue: &str, speaker: &str, threat: f64, social: f64) {
    let s = Stimulus {
        text: "Something happens".into(),
        cue: cue.into(),
        speaker: speaker.into(),
        threat,
        social,
        ..Default::default()
    };
    b.perceive(s, &Reflex).unwrap();
    b.advance(1);
}

#[test]
fn a_full_life_still_learns_a_new_danger_and_keeps_the_old_one() {
    let mut b = Brain::default();
    for _ in 0..4 {
        sense(&mut b, "siren", "", 0.9, 0.);
    }
    for i in 0..300 {
        sense(&mut b, &format!("sight {i}"), "", 0., 0.);
    }
    for _ in 0..4 {
        sense(&mut b, "bell", "", 0.9, 0.);
    }
    let danger = |cue: &str| b.learning.cues.get(cue).map_or(0., |p| p.danger);
    assert!(danger("bell") > 0.5, "{}", danger("bell"));
    assert!(danger("siren") > 0.5, "{}", danger("siren"));
    assert_eq!(b.learning.cues.len(), 128);
}

#[test]
fn a_full_circle_still_learns_to_trust_and_distrust() {
    let mut b = Brain::default();
    for _ in 0..6 {
        sense(&mut b, "", "Ada", 0., 0.9);
        sense(&mut b, "", "Mallory", 0., -0.9);
    }
    for i in 0..150 {
        sense(&mut b, "", &format!("passer-by {i}"), 0., 0.);
    }
    for _ in 0..6 {
        sense(&mut b, "", "Noor", 0., 0.9);
    }
    let trust = |who: &str| b.learning.trust.get(who).copied().unwrap_or_default();
    assert!(trust("Noor") > 0.4, "{}", trust("Noor"));
    assert!(trust("Ada") > 0.4 && trust("Mallory") < -0.4);
    assert_eq!(b.learning.trust.len(), 64);
}

#[test]
fn a_crowd_of_strong_memories_makes_room_for_the_weakest_only() {
    let mut b = Brain::default();
    for i in 0..128 {
        let threat = if i == 77 { 0.3 } else { 0.9 };
        sense(&mut b, &format!("alarm {i}"), "", threat, 0.);
    }
    sense(&mut b, "kettle", "", 0., 0.);
    assert!(b.learning.cues.contains_key("kettle"));
    assert!(!b.learning.cues.contains_key("alarm 77"));
    // The next new cue replaces the uninformative newcomer, not an alarm.
    sense(&mut b, "clock", "", 0., 0.);
    assert!(!b.learning.cues.contains_key("kettle"));
    assert_eq!(b.learning.cues.len(), 128);
}
