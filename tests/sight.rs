use brain::{
    Brain, Command, ConfidenceLevel, Stage, Stimulus, confidence::Basis, cortex::Reflex,
    live::Live, self_model::Domain, sensors, vision::Encoder,
};
use std::{path::Path, sync::Arc};

fn picture(offset: u8) -> Stimulus {
    let mut data = b"P6\n48 48\n255\n".to_vec();
    for i in 0..48u16 * 48 {
        data.extend_from_slice(&[(i as u8).wrapping_add(offset), (i / 48) as u8, 180]);
    }
    sensors::decode_media(&data, true).unwrap()
}
fn teach(label: &str, view: Option<&str>) -> Command {
    Command::LabelImage {
        label: label.into(),
        view: view.map(str::to_owned),
    }
}
fn enabled() -> Brain {
    let mut b = Brain::default();
    b.sight.encoder = Some(Arc::new(Encoder::load(Path::new(".local/vision")).unwrap()));
    b
}

#[test]
fn pixels_are_transient_and_cannot_be_injected_in_json() {
    let s = picture(2);
    assert!(s.frame.is_some());
    let mut json = serde_json::to_value(&s).unwrap();
    assert!(json.get("frame").is_none());
    let recovered: Stimulus = serde_json::from_value(json.clone()).unwrap();
    assert!(recovered.frame.is_none());
    assert_eq!(recovered.text, s.text);
    json["frame"] = serde_json::json!([]);
    assert!(serde_json::from_value::<Stimulus>(json).is_err());
    let mut b = Brain::default();
    b.perceive(s, &Reflex).unwrap();
    assert!(b.sight.current().is_none());
    assert!(b.execute(teach("cloud", None), &Reflex).is_err());
    assert!(serde_json::to_value(&b).unwrap().get("sight").is_none());
}

#[test]
fn empty_inventory_is_read_only_and_old_checkpoints_load() {
    let saved = serde_json::to_value(Brain::default()).unwrap();
    let mut b: Brain = serde_json::from_value(saved.clone()).unwrap();
    assert!(Command::VisualMemory.read_only());
    let out = b.execute(Command::VisualMemory, &Reflex).unwrap();
    assert!(out.visual_memory.unwrap().is_empty());
    assert_eq!(serde_json::to_value(b).unwrap(), saved);
}

#[test]
#[ignore = "requires scripts/vision.sh"]
fn global_vision_flag_works_on_either_side_of_observe_and_saved_examples_are_reused() {
    use std::{fs, process::Command as Process};
    let dir = std::env::temp_dir().join(format!("brain-sight-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let state = dir.join("example.brain");
    let file = dir.join("not-a-label.ppm");
    fs::write(&file, b"P6\n2 2\n255\nabcdefghijkl").unwrap();
    let run = |args: &[&str]| {
        let out = Process::new(env!("CARGO_BIN_EXE_brain"))
            .arg("--state")
            .arg(&state)
            .args(args)
            .arg(&file)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };
    assert!(run(&["--vision", ".local/vision", "observe", "--label", "flag"]).contains("Unknown"));
    assert!(run(&["observe", "--vision", ".local/vision"]).contains("You labeled it “flag”"));
    let saved = fs::read_to_string(&state).unwrap();
    assert!(!saved.contains("not-a-label") && !saved.contains("abcdefghijkl"));
    fs::remove_file(&state).unwrap();
    fs::remove_file(&file).unwrap();
    fs::remove_dir(&dir).unwrap();
}

#[test]
#[ignore = "requires scripts/vision.sh"]
fn learning_requires_a_current_view_and_survives_a_restart() {
    let mut b = enabled();
    let mut live = Live::default();
    let (out, job) = live
        .step(
            &mut b,
            Command::Sense {
                stimulus: picture(0),
            },
            true,
        )
        .unwrap();
    assert!(
        job.is_none(),
        "local recognition should not queue language inference"
    );
    let first = out.turn.unwrap();
    assert_eq!(first.source, "vision");
    assert_eq!(first.audit.unwrap().calls, 0);
    assert!(first.reply.contains('?'));
    assert_eq!(b.assessment().unwrap().level, ConfidenceLevel::Unknown);
    let previous = b.sight.current().unwrap().id.clone();
    b.perceive(picture(6), &Reflex).unwrap();
    assert!(b.execute(teach("cloud", Some(&previous)), &Reflex).is_err());
    let valid = b.sight.current().unwrap().id.clone();
    assert_ne!(previous, valid);
    assert!(b.execute(teach("<view>", Some(&valid)), &Reflex).is_err());
    let labels = b.execute(teach("Cloud", Some(&valid)), &Reflex).unwrap();
    assert_eq!(labels.visual_memory.unwrap()["cloud"], 1);
    assert!(b.sight.current().is_none());
    assert!(b.execute(teach("extra", Some(&valid)), &Reflex).is_err());
    let features = serde_json::to_value(&b.sight.concepts).unwrap();
    let novel = b.perceive(picture(17), &Reflex).unwrap();
    let current = b.sight.current().unwrap();
    assert!(!current.recognition.neighbors.as_ref().unwrap().repeated);
    let c = b.assessment().unwrap();
    assert_eq!(c.basis, Basis::Appearance);
    assert!(b.experience.information_gap > 0.0);
    assert_eq!(c, current.recognition.confidence);
    assert_eq!(
        novel.context.unwrap().signals["vision"]["confidence"],
        serde_json::to_value(c).unwrap()
    );
    assert_eq!(
        b.self_model.latest.as_ref().unwrap().forecast.domain,
        Domain::Vision
    );
    b.execute(Command::Grade { correct: false }, &Reflex)
        .unwrap();
    assert_eq!(b.self_model.initial[&Domain::Vision].graded, 1);
    assert!(b.notebook.gaps().is_empty());
    assert_eq!(serde_json::to_value(&b.sight.concepts).unwrap(), features);
    assert!(
        b.memory
            .working
            .iter()
            .all(|e| !e.text.to_lowercase().contains("cloud"))
    );
    b.self_model.validate().unwrap();
    let mut restored: Brain = serde_json::from_slice(&serde_json::to_vec(&b).unwrap()).unwrap();
    assert!(restored.sight.current().is_none() && restored.sight.encoder.is_none());
    restored.sight.encoder = b.sight.encoder.clone();
    let replay = restored.perceive(picture(6), &Reflex).unwrap();
    assert!(replay.reply.contains("cloud"));
    assert_eq!(restored.assessment().unwrap().basis, Basis::Record);
    assert!(restored.execute(teach("cloud", None), &Reflex).is_err());
    restored
        .execute(
            Command::ForgetImage {
                label: "CLOUD".into(),
            },
            &Reflex,
        )
        .unwrap();
    assert!(restored.sight.concepts.is_empty() && restored.sight.current().is_none());
}

#[test]
#[ignore = "requires scripts/vision.sh"]
fn the_reflex_and_access_gates_precede_visual_recognition() {
    let b = enabled();
    for condition in ["interrupted", "masked", "unreportable", "asleep", "lost"] {
        let mut brain = b.clone();
        let mut image = picture(3);
        let mut items = vec![];
        match condition {
            "interrupted" => image.pain = 0.9,
            "masked" => image.mask = 1.,
            "unreportable" => brain.wiring.access.report = false,
            "asleep" => brain.body.stage = Stage::Nrem,
            "lost" => {
                image.mask = 0.85;
                items.push(Stimulus {
                    novelty: 1.,
                    text: "Attend here.".into(),
                    ..Default::default()
                });
            }
            _ => unreachable!(),
        }
        items.push(image);
        let turn = brain.perceive_scene(items, &Reflex).unwrap();
        if condition == "interrupted" {
            assert!(turn.reflex.interrupts);
        }
        assert_ne!(turn.source, "vision", "{condition}");
        assert!(brain.sight.current().is_none(), "{condition}");
        assert!(brain.execute(teach("cloud", None), &Reflex).is_err());
    }
    let mut brain = b;
    brain.perceive(picture(9), &Reflex).unwrap();
    assert!(brain.sight.current().is_some());
    brain
        .perceive(Stimulus::parse("Next topic."), &Reflex)
        .unwrap();
    assert!(brain.execute(teach("cloud", None), &Reflex).is_err());
}
