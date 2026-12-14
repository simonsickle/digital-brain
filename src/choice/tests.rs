use super::*;
use crate::{Aspect, Brain, Stimulus, cortex::Reflex, self_model::Domain};

const TEST: &str =
    "Which word is a color?\n1. silk\n2. red\n3. horse\nReply with only the correct option label.";

fn context() -> Context {
    let mut c = Brain::default()
        .perceive(Stimulus::parse(TEST), &Reflex)
        .unwrap()
        .context
        .unwrap();
    c.effort.tokens = 208;
    c.effort.resources = 0.8;
    c
}
fn round(i: usize, gap: f64) -> Round {
    let mut scores = vec![-gap - 0.1; 3];
    scores[i] = -0.1;
    Round {
        chosen: i,
        scores: Some(scores),
    }
}
#[test]
fn rotations_present_every_answer_under_each_label_once() {
    for n in 2..=6 {
        let answers = ["élan", "B", "猫", "dolor", "harbor", "plane"];
        let q = question("Which?", &answers[..n]).unwrap();
        let o = Options::parse(&q).unwrap();
        for k in 0..n {
            let s = o.present(k).unwrap();
            let r = Options::parse(&s).unwrap();
            for (i, &displayed) in r.answers.iter().enumerate() {
                let expected = (k + i) % n;
                assert_eq!(displayed, answers[expected]);
                let x = json!({"choices":[{"message":{"content":letter(i)}}]});
                let y = Round::parse(&x, n, k).unwrap();
                assert_eq!(y.chosen, expected);
                assert!(y.scores.is_none());
            }
        }
    }
}
#[test]
fn do_not_relabel_references_or_open_ended_requests() {
    assert_eq!(Domain::of(TEST), Domain::Selection);
    for bad in [
        TEST.replace("horse", "all of the above"),
        TEST.replace("horse", "1 and 2"),
        TEST.replace("horse", "option 2"),
        TEST.replace("2. red", "3. red"),
        TEST.replace("horse", "RED"),
        TEST.replace(SUFFIX, "Explain your choice."),
        TEST.replace("a color", "a color in my previous message"),
        TEST.replace("Which", "Select all"),
        TEST.replace(SUFFIX, ""),
        TEST.replace("2. red", "2. "),
    ] {
        assert!(!recognized(&bad), "{bad}");
    }
    assert!(question("Choose", &["one"]).is_err());
    assert!(question("Choose", &["one", "two\nthree"]).is_err());
    assert!(question("Choose", &["one", &"X".repeat(1200)]).is_err());
    let x = json!({"choices":[{"message":{"content":"A. Also do something else."}}]});
    assert!(Round::parse(&x, 3, 2).is_err());
}
#[test]
fn map_probabilities_and_original_numeric_labels_before_pooling() {
    let q = Options::parse(TEST).unwrap();
    let c = context();
    let a=choose(&q,&c,|offset|{
        if offset==0{return Ok(round(0,0.5));}
        let label=(1+3-offset)%3;
        let probs=(0..3).map(|i|json!({"token":letter(i),"logprob":if i==label{-0.1}else{-3.1}})).collect::<Vec<_>>();
        let x=json!({"choices":[{"message":{"content":letter(label)},"logprobs":{"content":[{"top_logprobs":probs}]}}]});
        let r=Round::parse(&x,3,offset)?;
        assert_eq!(r.chosen,1);
        assert_eq!(r.scores.as_ref().unwrap(),&[-3.1,-0.1,-3.1]);
        Ok(r)
    }).unwrap();
    assert_eq!(a.proposal.action, c.preferred);
    assert_eq!(a.proposal.reply, "2");
    assert_eq!(a.audit.evidence, Evidence::Disagreement);
    let decision = a.audit.selection.as_ref().unwrap();
    assert_eq!(decision.votes, ['1', '2', '2']);
    assert!(decision.pooled_scores && decision.valid());
    let mut b = Brain::default();
    let forecast = b.self_model.forecast(TEST, false);
    b.self_model
        .begin(0, TEST, forecast, &a.audit, &a.proposal.reply);
    let s = b.self_report(Aspect::Confidence, None);
    assert!(s.description.contains("2 of 3") && s.description.contains("affected my choice"));
}
#[test]
fn use_log_scores_instead_of_counting_marginal_votes() {
    let q = Options::parse(TEST).unwrap();
    let a = choose(&q, &context(), |k| {
        Ok(if k < 2 { round(0, 0.1) } else { round(1, 6.) })
    })
    .unwrap();
    assert_eq!(a.proposal.reply, "2");
    assert_eq!(a.audit.calls, 3);
    let b = choose(&q, &context(), |k| {
        Ok(Round {
            chosen: usize::from(k == 2),
            scores: None,
        })
    })
    .unwrap();
    assert!(!b.audit.selection.unwrap().pooled_scores);
    assert_eq!(b.proposal.reply, "1");
}
#[test]
fn stop_early_or_review_depending_on_resources_margin_and_learned_skill() {
    let q = Options::parse(TEST).unwrap();
    let mut c = context();
    let run = |c: &Context, gap| choose(&q, c, |_| Ok(round(0, gap))).unwrap().audit;
    let one = run(&c, 3.);
    assert_eq!(one.calls, 1);
    assert_eq!(one.evidence, Evidence::Unchecked);
    assert_eq!(run(&c, 0.4).evidence, Evidence::Agreement);
    c.signals["prior_skill"] = json!({"needs_check":true});
    assert_eq!(run(&c, 5.).calls, 3);
    c.effort.tokens = 80;
    assert_eq!(run(&c, 0.1).calls, 1);
    c.effort.tokens = 208;
    c.effort.resources = 0.21;
    assert_eq!(run(&c, 0.2).calls, 1);
}
#[test]
fn incomplete_scores_and_interrupted_review_never_make_up_probability_mass() {
    let x = json!({"choices":[{"message":{"content":"C"},"logprobs":{"content":[{"top_logprobs":[{"token":"C","logprob":-0.01},{"token":"B","logprob":-1.4}]}]}}]});
    assert!(Round::parse(&x, 3, 1).unwrap().scores.is_none());
    let q = Options::parse(TEST).unwrap();
    let a = choose(&q, &context(), |i| match i {
        0 => Ok(round(1, 0.2)),
        1 => Ok(round(2, 5.)),
        _ => anyhow::bail!("interrupted"),
    })
    .unwrap();
    assert_eq!(a.audit.calls, 3);
    assert_eq!(a.proposal.reply, "2");
    assert!(a.audit.checks[0].contains("failed"));
    let decision = a.audit.selection.unwrap();
    assert!(!decision.pooled_scores && decision.interrupted);
    assert_eq!(a.audit.evidence, Evidence::Unchecked);
    assert!(decision.describe().contains("interrupted"));
    let other = choose(&q, &context(), |k| {
        if k < 2 {
            Ok(round(1, 0.2))
        } else {
            anyhow::bail!("interrupted")
        }
    })
    .unwrap();
    assert_eq!(other.audit.evidence, Evidence::Unchecked);
}

#[test]
fn hypothetical_events_are_not_immediate_hazards_or_rewards() {
    let q = question(
        "What happens to a person standing near a fire?",
        &["receives heat", "won a reward", "lost a friend"],
    )
    .unwrap();
    let s = Stimulus::parse(&q);
    assert_eq!(
        (s.threat, s.urgency, s.social, s.loss, s.reward),
        (0., 0., 0., 0., 0.)
    );
    let alarm = Stimulus::parse("There's a fire!");
    let mut b = Brain::default();
    assert!(b.wiring.reflex.decide(&alarm).interrupts);
    let measured = Stimulus { pain: 1., ..s };
    let t = b.perceive(measured, &Reflex).unwrap();
    assert!(t.reflex.interrupts);
    assert_eq!(t.action, Action::Orient);
    assert!(t.audit.unwrap().selection.is_none());
}

fn first_pass(i: usize, margin: Option<f64>) -> Result<Answer> {
    let mut ctx = context();
    ctx.effort.tokens = 80;
    choose(&Options::parse(TEST).unwrap(), &ctx, |pos| {
        assert_eq!(pos, 0);
        Ok(if let Some(m) = margin {
            round(i, m)
        } else {
            Round {
                chosen: i,
                scores: None,
            }
        })
    })
}

#[test]
fn fast_choice_exits_only_after_a_complete_confident_pass() {
    use crate::cortex::Cortex;
    let router = crate::reason::Router {
        fast: Box::new(Reflex),
        deep: None,
    };
    let a = screen::resolve(first_pass(1, Some(3.)), || panic!("unneeded inference")).unwrap();
    let s = a.audit.selection.as_ref().unwrap();
    assert_eq!(a.audit.calls, 1);
    assert_eq!(a.audit.evidence, Evidence::Unchecked);
    assert_eq!(a.proposal.reply, "2");
    assert_eq!(s.screen.unwrap().resolution, Resolution::Accepted);
    assert!(s.valid());
    assert_eq!(router.answered_by(&context(), &a.audit), "reflex");
    for margin in [None, Some(2.99), Some(0.)] {
        let a = screen::resolve(first_pass(1, margin), || first_pass(0, Some(6.))).unwrap();
        let s = a.audit.selection.as_ref().unwrap();
        assert!(s.valid());
        assert_eq!(s.votes, ['1']);
        assert_eq!(s.screen.unwrap().label, Some('2'));
        assert_eq!(s.screen.unwrap().resolution, Resolution::Escalated);
        assert_eq!(a.audit.calls, 2);
        assert_eq!(a.proposal.reply, "1");
        assert_eq!(router.answered_by(&context(), &a.audit), "deep");
        assert!(s.describe().contains("changed"));
    }
}

#[test]
fn fast_scores_never_vote_in_the_independent_check() {
    let a = screen::resolve(first_pass(2, Some(0.1)), || {
        choose(&Options::parse(TEST).unwrap(), &context(), |i| {
            Ok(round(1, 1. + i as f64))
        })
    })
    .unwrap();
    let s = a.audit.selection.unwrap();
    assert_eq!(a.audit.calls, 4);
    assert_eq!(a.audit.evidence, Evidence::Agreement);
    assert_eq!(s.votes, ['2', '2', '2']);
    assert_eq!(s.selected, '2');
    assert_eq!(s.screen.unwrap().label, Some('3'));
    assert!(s.describe().contains("3 of 3"));
    assert!(s.valid());
}

#[test]
fn choice_failures_keep_only_observed_answers_and_preserve_call_counts() {
    let fail = || -> Result<Answer> { anyhow::bail!("failed") };
    let a = screen::resolve(first_pass(1, None), fail).unwrap();
    let s = a.audit.selection.unwrap();
    assert!(s.valid());
    assert_eq!(a.audit.evidence, Evidence::Fallback);
    assert_eq!(a.proposal.reply, "2");
    assert_eq!(a.audit.calls, 2);
    assert!(s.describe().contains("kept the fast answer"));
    let retry = screen::resolve(fail(), || first_pass(0, Some(3.))).unwrap();
    assert_eq!(retry.audit.calls, 2);
    let mut selection = retry.audit.selection.unwrap();
    assert!(selection.valid());
    assert_eq!(selection.screen.unwrap().label, None);
    selection.screen.as_mut().unwrap().label = Some('3');
    assert!(!selection.valid());
    assert!(screen::resolve(fail(), fail).is_err());
}

#[test]
fn optional_local_screening_yields_to_effort_limits_and_deliberation() {
    use crate::cortex::Cortex;
    let mut chat = Chat::new(
        "http://127.0.0.1:1/v1/chat/completions".into(),
        "qwen".into(),
        true,
    )
    .unwrap();
    assert!(chat.screen_choice(&context()).is_none());
    chat.enable_choice_screen().unwrap();
    let mut c = context();
    c.signals["prior_skill"] = json!({"needs_check":true});
    assert!(chat.screen_choice(&c).is_none());
    for instructions in ["Think carefully.", "Verify.", "Double check."] {
        c = context();
        c.input = format!("{instructions} {}", c.input);
        assert!(chat.screen_choice(&c).is_none());
    }
    c = context();
    c.effort.resources = 0.45;
    assert!(chat.screen_choice(&c).is_none());
    c = context();
    c.effort.tokens = 80;
    assert!(chat.screen_choice(&c).is_none());
    c = context();
    c.preferred = Action::Orient;
    assert!(chat.screen_choice(&c).is_none());
    c = context();
    c.autonomous = true;
    assert!(chat.screen_choice(&c).is_none());
    chat.detailed = true;
    assert!(chat.screen_choice(&context()).is_none());
    let mut remote = Chat::new("https://example.org".into(), "other".into(), true).unwrap();
    assert!(remote.enable_choice_screen().is_err());
}
