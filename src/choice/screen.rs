//! One fast option score may avoid a second model call. This is an optional
//! efficiency policy. A large score gap cannot guarantee factual accuracy.
use super::{Answer, Context, Evidence, Options, Selection};
use crate::cortex::Chat;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

const REQUIRED_GAP: f64 = 3.0;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Resolution {
    Accepted,
    Escalated,
    FastUnavailable,
    DeepUnavailable,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Screen {
    pub label: Option<char>,
    pub gap: Option<f64>,
    pub resolution: Resolution,
}
impl Screen {
    pub(super) fn valid(&self, decision: &Selection) -> bool {
        let valid_label = self.label.is_some_and(|v| matches!(v,'A'..='F'|'1'..='6'));
        if self.gap.is_some_and(|v| !(0.0..=1000.).contains(&v)) {
            return false;
        }
        match self.resolution {
            Resolution::Accepted | Resolution::DeepUnavailable => {
                valid_label
                    && self.label == Some(decision.selected)
                    && self.gap == decision.first_gap
                    && decision.votes.len() == 1
                    && self.accept() == (self.resolution == Resolution::Accepted)
            }
            Resolution::FastUnavailable => self.label.is_none() && self.gap.is_none(),
            Resolution::Escalated => valid_label && !self.accept(),
        }
    }
    fn accept(self) -> bool {
        self.gap.is_some_and(|g| g >= REQUIRED_GAP)
    }
    pub(crate) fn used_fast(self) -> bool {
        matches!(
            self.resolution,
            Resolution::Accepted | Resolution::DeepUnavailable
        )
    }
    pub(super) fn describe(self, answer: char) -> String {
        let first = match (self.label, self.gap) {
            (Some(v), Some(g)) => format!("The fast model favored {v} by {g:.2} log units."),
            (Some(v), None) => {
                format!("The fast model favored {v} but did not return all option scores.")
            }
            _ => "The fast model did not give a usable selection.".into(),
        };
        let detail = match self.resolution {
            Resolution::Accepted => "I stopped there. A large gap can still be wrong.",
            Resolution::Escalated if self.label == Some(answer) => {
                "I checked with the larger model. It reached the same answer."
            }
            Resolution::Escalated => "I checked with the larger model and changed the answer.",
            Resolution::DeepUnavailable => {
                "I could not complete the larger check and kept the fast answer."
            }
            Resolution::FastUnavailable => "I used the larger model.",
        };
        format!("{first} {detail}")
    }
}

pub(crate) fn quick(chat: &Chat, ctx: &Context) -> Option<Result<Answer>> {
    if ctx.effort.tokens <= 80
        || ctx.effort.resources < 0.48
        || ctx.preferred == crate::Action::Orient
        || !chat.loopback()
        || !chat.strict
        || chat.detailed
        || ctx.autonomous
    {
        return None;
    }
    let q = Options::parse(&ctx.input)?;
    if super::careful(ctx, &q) {
        return None;
    }
    let mut first = ctx.clone();
    first.effort.tokens = 80;
    first.effort.passes = 1;
    super::infer(chat, &first)
}

/// The larger model is asked independently. It never receives the preliminary
/// selection. Only a completed fast answer can back up a failed second call.
pub(crate) fn resolve(
    first: Result<Answer>,
    second: impl FnOnce() -> Result<Answer>,
) -> Result<Answer> {
    let mut screen = Screen {
        label: None,
        gap: None,
        resolution: Resolution::FastUnavailable,
    };
    if let Ok(answer) = &first {
        let selection = answer
            .audit
            .selection
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing fast selection"))?;
        ensure!(
            selection.votes.len() == 1 && answer.audit.calls == 1,
            "expected a single pass"
        );
        screen.label = Some(selection.selected);
        screen.gap = selection.first_gap;
        screen.resolution = Resolution::Escalated;
    }
    let mut answer = if screen.accept() {
        screen.resolution = Resolution::Accepted;
        first?
    } else {
        match second() {
            Ok(mut deep) => {
                deep.audit.calls = deep.audit.calls.saturating_add(1);
                deep
            }
            Err(error) => {
                let Ok(mut backup) = first else {
                    return Err(error);
                };
                screen.resolution = Resolution::DeepUnavailable;
                backup.audit.calls = backup.audit.calls.saturating_add(1);
                backup.audit.evidence = Evidence::Fallback;
                backup
            }
        }
    };
    let audit = &mut answer.audit;
    audit.route = match screen.resolution {
        Resolution::Accepted => "choice_shortcut",
        Resolution::DeepUnavailable => "choice_backup",
        Resolution::Escalated => "choice_escalated",
        Resolution::FastUnavailable => "choice_retry",
    }
    .into();
    let selection = audit
        .selection
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("missing final selection"))?;
    selection.screen = Some(screen);
    audit.checks.push(screen.describe(selection.selected));
    Ok(answer)
}
