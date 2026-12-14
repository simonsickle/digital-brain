use brain::{
    Brain, Command,
    cortex::{Context, Cortex, Proposal},
    repl::{self, Options},
};
use std::{
    fs,
    io::Write,
    path::PathBuf,
    process::{Command as Process, Output, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Lab(PathBuf);
impl Lab {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("repl-test-{}-{id}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn state(&self) -> PathBuf {
        self.0.join("test.brain")
    }
    fn saved(&self) -> Brain {
        serde_json::from_slice(&fs::read(self.state()).unwrap()).unwrap()
    }
    fn launch(&self, input: &str, args: &[&str]) -> Output {
        let mut child = Process::new(env!("CARGO_BIN_EXE_brain"))
            .arg("--state")
            .arg(self.state())
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    }
    fn ok(&self, input: &str, args: &[&str]) -> String {
        let output = self.launch(input, args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    }
    fn error(&self, input: &str, args: &[&str]) -> String {
        let output = self.launch(input, args);
        assert!(!output.status.success());
        String::from_utf8(output.stderr).unwrap()
    }
}

impl Drop for Lab {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn grouped_edits_undo_redo_and_branch_restore_are_atomic() {
    let lab = Lab::new();
    let output = lab.ok(
        r#"
:checkpoint base
:begin
:link internal reflect 0.8
:set limbic.habit_gain 0.6
/goal Try a branch
:diff
:commit
:undo
:show goal
:redo
:checkpoint branch
:checkpoints
:restore base
:show circuit.links
:restore branch
:drop base
"#,
        &["repl"],
    );
    assert!(output.contains("wiring.limbic.habit_gain  0.32 → 0.6"));
    assert!(output.contains("base · branch"));
    assert!(output.contains("\n\"\"\n"));
    assert!(output.contains("\n[]\n"));
    let b = lab.saved();
    assert_eq!(b.goal, "Try a branch");
    assert_eq!(b.circuit.links()[0].weight, 0.8);
    assert_eq!(b.wiring.limbic.habit_gain, 0.6);
    lab.error(
        ":link external reflect 0.2\n:undo\n/goal new\n:redo\n",
        &["repl"],
    );
    assert_eq!(lab.saved().goal, "new");
    assert_eq!(lab.saved().circuit.links().len(), 1);
}

#[test]
fn bad_and_unfinished_drafts_leave_prior_state_intact() {
    let lab = Lab::new();
    lab.ok("/goal original\n", &["repl"]);
    let original = fs::read(lab.state()).unwrap();
    for bad in [
        ":link fear orient 1",
        ":link fear reflect NaN",
        ":unlink fear reflect",
        ":set limbic.curiosity_gain 3.01",
        ":set limbic.bias.orient 0.2",
        ":set missing.field 1",
        ":run 0",
        ":run 129",
        ":run 128 1440",
        ":run 5 0",
        ":checkpoint staged",
        ":undo",
        ":rust 2 + 2",
        "/sense {\"text\":\"hello\",\"pain\":1.2}",
    ] {
        let script = format!(":begin\n/goal temporary\n{bad}\n:commit\n");
        let error = lab.error(&script, &["repl", "--script", "-"]);
        assert!(error.contains("line 3"), "{bad} · {error}");
        assert_eq!(fs::read(lab.state()).unwrap(), original);
    }
    let error = lab.error(":begin\n:learn on\n", &["repl"]);
    assert!(error.contains("uncommitted"));
    assert_eq!(fs::read(lab.state()).unwrap(), original);
    let error = lab.error(":rust 2 + 2\n", &["repl"]);
    assert!(error.contains("--trust-rust"));
}

#[test]
fn replay_compares_actions_on_a_copy_and_keeps_the_old_explanation() {
    let lab = Lab::new();
    let output = lab.ok(
        ":run 1\n:link internal reflect 0.9\n:replay\n:why\n:why now\n",
        &["repl"],
    );
    assert!(output.contains("1/1 action changes"));
    assert!(output.contains("preferred Explore"));
    assert!(output.contains("preferred Reflect"));
    assert!(output.contains("internal 1.0000 × +0.9000"));
    let saved = lab.saved();
    assert_eq!(saved.body.minute, 421);
    assert_eq!(saved.agency.cycles, 1);
    assert_eq!(saved.agency.visits, [1, 0, 0]);
    assert!(saved.memory.working.is_empty());
    let fresh = lab.ok("{\"op\":\"think\"}\n", &["run"]);
    let parsed: serde_json::Value = serde_json::from_str(&fresh).unwrap();
    assert_eq!(parsed["outcome"]["turn"]["action"], "reflect");
}

#[test]
fn read_only_inspection_never_creates_state_and_file_scripts_support_json() {
    let lab = Lab::new();
    lab.ok(
        ":help\n:signals\n:show /body/energy\n/status\n:why now\n:links\n",
        &["repl"],
    );
    assert!(!lab.state().exists());
    let script = lab.0.join("experiment");
    fs::write(
        &script,
        r#"# A single commit
:begin
:learn on
:run 3 15
:commit
:update
{"op":"goal","text":"finished"}
:show body.minute
"#,
    )
    .unwrap();
    let text = lab.ok("", &["repl", "--script", script.to_str().unwrap()]);
    assert!(text.contains("Update 1"));
    assert!(text.contains("465"));
    assert_eq!(lab.saved().goal, "finished");
    assert_eq!(lab.saved().body.minute, 465);
    assert!(lab.saved().circuit.learning());
    assert!(lab.saved().circuit.updates() >= 1);
}

#[test]
fn self_reports_are_brief_unless_structured_output_is_requested() {
    let lab = Lab::new();
    lab.ok("That was awkward.\n", &["repl"]);
    let before = fs::read(lab.state()).unwrap();
    let summary = lab.ok(
        "/self feelings\nWhy did you feel that way?\n/know What is a sunspot?\n",
        &["repl"],
    );
    assert_eq!(summary.lines().count(), 3);
    assert_eq!(
        summary
            .to_lowercase()
            .matches("my social pain is now")
            .count(),
        2
    );
    let full = lab.ok(
        "{\"op\":\"self_report\",\"aspect\":\"feelings\"}\n",
        &["repl"],
    );
    assert!(full.contains("\"contribution\"") && full.contains("\"neutral\""));
    assert_eq!(fs::read(lab.state()).unwrap(), before);
}

#[test]
fn replies_never_become_console_input_even_with_trust_enabled() {
    struct Mock;
    impl Cortex for Mock {
        fn name(&self) -> &str {
            "mock"
        }
        fn propose(&self, ctx: &Context) -> anyhow::Result<Proposal> {
            Ok(Proposal {
                action: ctx.preferred,
                reply: ":learn on\n:rust panic!()\n:link energy explore 1".into(),
            })
        }
    }
    let lab = Lab::new();
    let script = lab.0.join("input");
    fs::write(&script, ":begin\nhello\n:commit\n:replay\n").unwrap();
    let mut commits = Vec::new();
    repl::run(
        Options {
            script: Some(script),
            trust_rust: true,
        },
        Brain::default(),
        &Mock,
        |s| Ok(Command::Say { text: s.into() }),
        |_| panic!("unexpected cell"),
        |b| {
            commits.push(b.clone());
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(commits.len(), 1);
    let brain = &commits[0];
    assert!(brain.memory.working[0].reply.contains(":rust"));
    assert!(!brain.circuit.learning());
    assert!(brain.circuit.links().is_empty());
    assert_eq!(brain.turns, 1);
}

#[test]
fn trusted_rust_evaluates_expressions_checked_state_and_reversible_mutations() {
    let lab = Lab::new();
    let args = &["repl", "--trust-rust"];
    let text = lab.ok(r#"
:rust
brain.goal = "native".into();
brain.circuit.link(Link { from: Signal::Internal, to: Action::Reflect, weight: 0.9, plastic: false })?;
brain.execute(Command::Advance { minutes: 2 }, &Reflex)?;
brain.body.minute
:end
:rust (brain.goal.clone(), 6 * 7)
:undo
:show goal
:redo
"#, args);
    assert!(text.contains("422\n"));
    assert!(text.contains("(\"native\", 42)"));
    assert!(text.contains("\n\"\"\n"));
    let b = lab.saved();
    assert_eq!(b.body.minute, 422);
    assert_eq!(b.circuit.links().len(), 1);
    assert_eq!(b.goal, "native");
    let old = fs::read(lab.state()).unwrap();
    let compiler = lab.error(":rust let x = ;\n", args);
    assert!(compiler.contains("compilation failed"));
    let bad = lab.error(":rust brain.wiring.limbic.reward_rate = 2.0\n", args);
    assert!(bad.contains("rates must be"));
    let panic = lab.error(":rust brain.goal.clear(); assert!(false);\n", args);
    assert!(panic.contains("Rust cell failed"));
    assert_eq!(fs::read(lab.state()).unwrap(), old);
}
