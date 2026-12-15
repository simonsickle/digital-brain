//! Bounded symbolic arithmetic for explicit expressions. No eval or shell.
use crate::{
    Action,
    cortex::{Chat, Context, Cortex, Proposal},
};
use anyhow::Result;

use crate::{Answer, Audit, Evidence, deduction, exact, verification};
pub fn calculate(text: &str) -> Option<i128> {
    exact::direct(text)?.result.parse().ok()
}
pub struct Router {
    pub fast: Box<dyn Cortex + Sync>,
    pub deep: Option<Chat>,
}
impl Router {
    fn formal(c: &Context) -> Option<Answer> {
        if (c.autonomous && !c.reconsidering()) || c.preferred == Action::Orient {
            return None;
        }
        if c.input
            .trim_start()
            .get(..7)
            .is_some_and(|v| v.eq_ignore_ascii_case("causal:"))
        {
            return Some(crate::causal::reading::route(c));
        }
        if c.input
            .trim_start()
            .get(..12)
            .is_some_and(|s| s.eq_ignore_ascii_case("plan puzzle:"))
        {
            return crate::planning::route(c);
        }
        let (route, reply, check) = if let Some(n) = exact::direct(&c.input) {
            let check = if n.equation {
                "Linear solution substituted into both sides.".into()
            } else {
                format!("{} operations with exact fractions.", n.operations)
            };
            (
                "arithmetic".into(),
                if n.equation {
                    format!("x = {}", n.result)
                } else {
                    n.result
                },
                check,
            )
        } else {
            let d = deduction::from_text(&c.input)?;
            (d.route, d.reply, d.check)
        };
        Some(Answer {
            proposal: Proposal {
                action: c.preferred,
                reply,
            },
            audit: Audit::new(&route, Evidence::Exact, 0).checked(check),
        })
    }
    fn deliberate(&self, c: &Context) -> bool {
        self.deep.is_some()
            && (!c.autonomous || c.reconsidering() || c.preferred == Action::Create)
            && c.preferred != Action::Orient
            && c.effort.tokens > 80
            && (c.effort.passes == 2
                || c.input.len() >= 70
                || c.input.contains('?')
                || c.input.to_lowercase().starts_with("reason ")
                || c.input
                    .trim_start()
                    .to_ascii_lowercase()
                    .starts_with("plan puzzle:")
                || matches!(c.preferred, Action::Reflect | Action::Create)
                || verification::quantitative(c))
    }
}
impl Cortex for Router {
    fn lookup(
        &self,
        request: &crate::research::Request,
    ) -> Result<Option<crate::research::Finding>> {
        self.fast.lookup(request)
    }
    fn name(&self) -> &str {
        if self.deep.is_some() {
            "dual"
        } else {
            self.fast.name()
        }
    }
    fn source(&self, c: &Context) -> &str {
        if let Some(answer) = Self::formal(c) {
            match answer.audit.route.as_str() {
                "causal_text" => "causal_text",
                "text" => "text",
                "boolean" => "boolean",
                "brackets" => "brackets",
                "walk" => "walk",
                "schedule" => "schedule",
                "order" => "order",
                "ranking" => "ranking",
                "perspective" => "perspective",
                "route" => "route",
                "logic" => "logic",
                _ => "arithmetic",
            }
        } else if self.deliberate(c) {
            "deep"
        } else {
            self.fast.name()
        }
    }
    fn answered_by<'a>(&'a self, c: &Context, audit: &'a Audit) -> &'a str {
        if audit.evidence == Evidence::Exact {
            return &audit.route;
        }
        if let Some(screen) = audit.selection.as_ref().and_then(|v| v.screen) {
            return if screen.used_fast() {
                self.fast.name()
            } else {
                "deep"
            };
        }
        if let Some(review) = audit.fact_review {
            return if review.switched() {
                "deep"
            } else {
                self.fast.name()
            };
        }
        self.source(c)
    }
    fn propose(&self, c: &Context) -> Result<Proposal> {
        Ok(self.infer(c)?.proposal)
    }
    fn infer(&self, c: &Context) -> Result<Answer> {
        if let Some(answer) = Self::formal(c) {
            return Ok(answer);
        }
        if let Some(deep) = &self.deep
            && self.deliberate(c)
        {
            let mut ctx = c.clone();
            ctx.adapter = None;
            if c.input
                .trim_start()
                .to_ascii_lowercase()
                .starts_with("plan puzzle:")
            {
                return crate::planning::translate(deep, &ctx);
            }
            if verification::quantitative(c) && !crate::choice::recognized(&c.input) {
                return verification::solve(deep, &ctx);
            }
            if let Some(first) = self.fast.screen_choice(c) {
                return crate::choice::screen::resolve(first, || deep.infer(&ctx));
            }
            if deep.fact_profile(c) == Some(crate::cortex::FactProfile::Quiz)
                && !crate::choice::recognized(&c.input)
                && let Some(first) = self.fast.screen_fact(c)
            {
                return crate::confidence::review::resolve(c, first?, || deep.infer(&ctx));
            }
            return deep.infer(&ctx);
        }
        self.fast.infer(c)
    }
}
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct Effort {
    pub tokens: u32,
    pub passes: u8,
    pub difficulty: f64,
    pub resources: f64,
}
impl Effort {
    pub fn allocate(b: &crate::Brain, s: &crate::Stimulus, action: Action) -> Self {
        let text = s.text.to_lowercase();
        let explicit = [
            "think carefully",
            "reason ",
            "double check",
            "verify",
            "analyze",
            "prove",
            "think harder",
        ]
        .iter()
        .any(|key| text.contains(key));
        let brief = ["quickly", "be brief", "quick answer"]
            .iter()
            .any(|key| text.contains(key));
        let demands = text
            .split_whitespace()
            .filter(|w| {
                matches!(
                    *w,
                    "then"
                        | "if"
                        | "but"
                        | "after"
                        | "before"
                        | "each"
                        | "why"
                        | "all"
                        | "without"
                        | "compare"
                        | "explain"
                )
            })
            .count();
        let numbers = text
            .split_whitespace()
            .filter(|w| w.contains(|c: char| c.is_ascii_digit()))
            .count();
        let skill = b.self_model.forecast(&s.text, false);
        let curiosity = b
            .notebook
            .gaps()
            .iter()
            .find(|g| g.question.eq_ignore_ascii_case(s.text.trim()))
            .map_or(0., |g| g.priority());
        let difficulty = crate::clamp(
            0.0035 * text.chars().count() as f64
                + 0.09 * demands as f64
                + 0.07 * numbers as f64
                + 0.16 * f64::from(text.contains('?'))
                + 0.1 * b.attention.goal_match
                + 0.15 * f64::from(action == Action::Create)
                + f64::from(explicit)
                + 0.36 * f64::from(skill.weak())
                + 0.34 * b.wiring.limbic.curiosity_gain * curiosity
                + 0.23 * b.monitor.recent_error
                + 0.12 * f64::from(b.needs_check())
                + 0.13 * f64::from(b.workspace.has(crate::Origin::Conflict))
                + 0.22 * s.mask
                + 0.17 * f64::from(b.source_uncertainty() > 0.65),
        );
        let resources = crate::clamp(
            0.68 * b.control + 0.22 * b.body.energy + 0.1 * b.experience.agency
                - 0.28 * b.body.alarm
                - 0.22 * b.experience.social_pain,
        );
        let (tokens, passes) = if brief || action == Action::Orient || resources < 0.22 {
            (80, 1)
        } else if difficulty >= 0.55 && resources >= 0.48 {
            (384, 2)
        } else if difficulty >= 0.28
            || matches!(action, Action::Create | Action::Mourn | Action::Reflect)
        {
            (208, 1)
        } else {
            (112, 1)
        };
        Self {
            tokens,
            passes,
            difficulty,
            resources,
        }
    }
}
