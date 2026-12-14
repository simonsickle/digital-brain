//! A one-axis simulated effector. The prediction is committed before any
//! movement feedback. The observer never receives simulation parameters or
//! the ground truth about who moved the effector.
use crate::{Brain, Stage, clamp};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fusion {
    #[default]
    Infer,
    Always,
    Proprioception,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MotorPolicy {
    pub common_prior: f64,
    pub control_prior: f64,
    pub goal_weight: f64,
    pub adaptive: bool,
    /// Per-observation prior probability that the mapping changed.
    pub change_rate: f64,
    pub fusion: Fusion,
}
impl Default for MotorPolicy {
    fn default() -> Self {
        Self {
            common_prior: 0.50,
            control_prior: 0.70,
            goal_weight: 0.50,
            adaptive: true,
            change_rate: 0.025,
            fusion: Fusion::Infer,
        }
    }
}
impl MotorPolicy {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (0.01..=0.99).contains(&self.common_prior)
                && (0.01..=0.99).contains(&self.control_prior),
            "motor priors must be in 0.01–0.99"
        );
        ensure!(
            (0.0..=1.).contains(&self.goal_weight),
            "motor goal weight must be in 0–1"
        );
        ensure!(
            (0.0..=0.3).contains(&self.change_rate),
            "motor change rate must be in 0–0.3"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Reach {
    pub id: u64,
    pub minute: u64,
    pub target: f64,
    pub command: f64,
    pub prediction: f64,
    pub variance: f64,
}
/// All positions use the interval [-1, 1]. Standard deviations describe the
/// measurement process. Visual delay relative to touch and movement onset
/// delay relative to the command are different observations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Contact {
    pub id: u64,
    pub felt: f64,
    pub seen: f64,
    #[serde(default = "touch_sd")]
    pub felt_sd: f64,
    #[serde(default = "sight_sd")]
    pub seen_sd: f64,
    #[serde(default)]
    pub asynchrony_ms: f64,
    #[serde(default = "usual_delay")]
    pub delay_ms: f64,
}
fn touch_sd() -> f64 {
    0.08
}
fn sight_sd() -> f64 {
    0.04
}
fn usual_delay() -> f64 {
    90.0
}
impl Contact {
    fn validate(&self) -> Result<()> {
        ensure!(
            [self.felt, self.seen]
                .iter()
                .all(|x| (-1.0..=1.).contains(x)),
            "positions must be in [-1,1]"
        );
        ensure!(
            [self.felt_sd, self.seen_sd]
                .iter()
                .all(|x| (0.005..=0.6).contains(x)),
            "sensory uncertainty must be in 0.005–0.6"
        );
        check_delays(self.asynchrony_ms, self.delay_ms)
    }
}
fn check_delays(offset: f64, delay: f64) -> Result<()> {
    ensure!(
        (-2000.0..=2000.).contains(&offset) && (0.0..=2000.).contains(&delay),
        "timing outside simulated range"
    );
    Ok(())
}

/// Optional local environment for a single interactive trial. This type is
/// never passed to the estimator and is not retained in long-term state.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Rig {
    pub gain: f64,
    pub bias: f64,
    pub visual_shift: f64,
    pub asynchrony_ms: f64,
    pub delay_ms: f64,
}
impl Default for Rig {
    fn default() -> Self {
        Self {
            gain: 1.,
            bias: 0.,
            visual_shift: 0.,
            asynchrony_ms: 0.,
            delay_ms: usual_delay(),
        }
    }
}
impl Rig {
    fn validate(&self) -> Result<()> {
        ensure!(
            (0.0..=2.).contains(&self.gain)
                && (-1.0..=1.).contains(&self.bias)
                && (-2.0..=2.).contains(&self.visual_shift),
            "invalid simulated rig"
        );
        check_delays(self.asynchrony_ms, self.delay_ms)
    }
    pub fn measure(self, r: Reach) -> Result<Contact> {
        self.validate()?;
        let felt = (r.command * self.gain + self.bias).clamp(-1., 1.);
        Ok(Contact {
            id: r.id,
            felt,
            seen: (felt + self.visual_shift).clamp(-1., 1.),
            felt_sd: touch_sd(),
            seen_sd: sight_sd(),
            asynchrony_ms: self.asynchrony_ms,
            delay_ms: self.delay_ms,
        })
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Movement {
    pub minute: u64,
    pub reach: Reach,
    pub feedback: Contact,
    pub common_cause: f64,
    pub estimate: f64,
    pub drift: f64,
    pub control: f64,
    pub goal_match: f64,
    pub agency: f64,
    pub reward_error: f64,
    pub prediction_error: f64,
}
impl Movement {
    pub fn description(&self) -> String {
        let location = if self.common_cause >= 0.7 {
            "Sight and touch seem to come from the same hand."
        } else if self.common_cause <= 0.3 {
            "The hand I see seems separate from the one I feel."
        } else {
            "I am unsure whether I see my own hand."
        };
        let success = if self.goal_match >= 0.7 {
            "I came close to my target."
        } else {
            "I may have missed my target."
        };
        let agency = if self.control >= 0.7 {
            "The movement fits my prediction."
        } else if self.control <= 0.3 {
            "I doubt that I controlled the movement."
        } else {
            "My control of the movement is unclear."
        };
        format!("{location} {success} {agency}")
    }
    pub fn surprise(&self) -> f64 {
        clamp(
            (1. - self.common_cause)
                .max(1. - self.control)
                .max(self.prediction_error.abs()),
        )
    }
}

/// A locally linear command-to-position model conditioned on the most
/// recent change having occurred at a particular observation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Mapping {
    pub began_at: u64,
    pub gain: f64,
    pub bias: f64,
    pub covariance: [f64; 3],
    pub mass: f64,
}
impl Mapping {
    fn update(&mut self, m: Movement, temporal: Option<f64>) {
        let u = m.reach.command;
        let [p, q, r] = self.covariance;
        let (a, b) = (p * u + q, q * u + r);
        let s = (u * a + b + m.feedback.felt_sd.powi(2) + 0.003).max(0.0001);
        let error = m.estimate - (self.gain * u + self.bias).clamp(-1., 1.);
        let weight = if let Some(t) = temporal {
            // Alternative: a passive displacement uniform on [-1,1].
            // This component can explain an isolated implausible reading
            // without fitting a whole new mapping to it.
            let density = (-0.5 * error * error / s).exp() / (std::f64::consts::TAU * s).sqrt();
            let likelihood = t * density + (1. - t) * 0.5;
            self.mass *= likelihood;
            t * density / likelihood
        } else {
            m.control
        };
        let rate = weight / s;
        self.gain = (self.gain + rate * a * error).clamp(0.25, 2.);
        self.bias = (self.bias + rate * b * error).clamp(-0.8, 0.8);
        let aa = (p - rate * a * a + 0.00015).clamp(1e-6, 0.20);
        let bb = (r - rate * b * b + 0.00008).clamp(1e-6, 0.12);
        let limit = 0.999 * (aa * bb).sqrt();
        self.covariance = [aa, (q - rate * a * b).clamp(-limit, limit), bb];
    }
}

const MAX_MAPPINGS: usize = 6;
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MotorModel {
    pub pending: Option<Reach>,
    pub last: Option<Movement>,
    pub issued: u64,
    pub observed: u64,
    pub gain: f64,
    pub bias: f64,
    /// Symmetric covariance for the estimated gain and bias, [P00, P01, P11].
    pub covariance: [f64; 3],
    pub expected_success: f64,
    #[serde(default)]
    pub candidates: Vec<Mapping>,
    /// Posterior mass on changes in the last four observations, excluding
    /// the start of the experiment.
    #[serde(default)]
    pub recent_change: f64,
}
impl Default for MotorModel {
    fn default() -> Self {
        Self {
            pending: None,
            last: None,
            issued: 0,
            observed: 0,
            gain: 1.,
            bias: 0.,
            covariance: [0.09, 0., 0.025],
            expected_success: 0.5,
            candidates: Vec::new(),
            recent_change: 0.,
        }
    }
}

/// Log likelihood ratio for a narrow centered Gaussian against the same
/// measurement channel with additional broad independent variation.
fn log_ratio(delta: f64, variance: f64, alternative_sd: f64) -> f64 {
    let alternative = variance + alternative_sd.powi(2);
    0.5 * ((alternative / variance).ln() - delta * delta * (1. / variance - 1. / alternative))
}
fn posterior(prior: f64, evidence: f64) -> f64 {
    let odds = (prior / (1. - prior)).ln() + evidence;
    1. / (1. + (-odds.clamp(-60., 60.)).exp())
}
impl MotorModel {
    pub fn recent(&self, now: u64) -> Option<&Movement> {
        self.last
            .as_ref()
            .filter(|m| now.saturating_sub(m.minute) < 6)
    }
    fn predict(&self, target: f64, now: u64) -> Result<Reach> {
        ensure!((-1.0..=1.).contains(&target), "target must be in [-1,1]");
        ensure!(self.pending.is_none(), "waiting for a movement observation");
        let u = ((target - self.bias) / self.gain).clamp(-1., 1.);
        let [a, b, c] = self.covariance;
        let variance = (u * u * a + 2. * u * b + c).clamp(0., 0.6);
        Ok(Reach {
            id: self
                .issued
                .checked_add(1)
                .context("movement serial exhausted")?,
            minute: now,
            target,
            command: u,
            prediction: (self.gain * u + self.bias).clamp(-1., 1.),
            variance,
        })
    }
    /// Estimate the consequences of the already issued command. Neither the
    /// target nor any external label enters the common-cause computation.
    fn infer(&self, r: Reach, v: Contact, now: u64, policy: &MotorPolicy) -> Movement {
        let (t, w) = (v.felt_sd.powi(2), v.seen_sd.powi(2));
        let common_cause = posterior(
            policy.common_prior,
            log_ratio(v.seen - v.felt, t + w, 0.48)
                + log_ratio(v.asynchrony_ms, 70_f64.powi(2), 360.),
        );
        let mix = match policy.fusion {
            Fusion::Infer => common_cause,
            Fusion::Always => 1.,
            Fusion::Proprioception => 0.,
        };
        let drift = mix * t / (t + w) * (v.seen - v.felt);
        let estimate = (v.felt + drift).clamp(-1., 1.);
        let prediction_error = estimate - r.prediction;
        // Proprioceptive control uses timing and the uncertainty of the
        // forward mapping. Goal satisfaction is an independent readout.
        let control = posterior(
            policy.control_prior,
            log_ratio(prediction_error, r.variance + t + 0.055_f64.powi(2), 0.5)
                + log_ratio(v.delay_ms - usual_delay(), 75_f64.powi(2), 340.),
        );
        let goal_match = (-0.5 * ((estimate - r.target) / 0.18).powi(2)).exp();
        let agency = policy.goal_weight * goal_match + (1. - policy.goal_weight) * control;
        Movement {
            minute: now,
            reach: r,
            feedback: v,
            common_cause,
            estimate,
            drift,
            control,
            goal_match,
            agency,
            reward_error: goal_match - self.expected_success,
            prediction_error,
        }
    }
    /// Approximate online changepoint filtering. At each observation the
    /// old explanation competes with a fresh prior, with change times
    /// marginalized before selecting the next command.
    fn learn(&mut self, m: Movement, policy: &MotorPolicy) {
        self.expected_success = clamp(self.expected_success + 0.15 * m.reward_error);
        let mut current = Mapping {
            began_at: 1,
            gain: self.gain,
            bias: self.bias,
            covariance: self.covariance,
            mass: 1.,
        };
        self.recent_change = 0.;
        if policy.change_rate == 0. {
            self.candidates.clear();
            current.update(m, None);
            self.gain = current.gain;
            self.bias = current.bias;
            self.covariance = current.covariance;
            return;
        }
        if self.candidates.is_empty() {
            self.candidates.push(current);
        }
        if self.observed > 1 {
            for c in &mut self.candidates {
                c.mass *= 1. - policy.change_rate;
            }
            self.candidates.push(Mapping {
                began_at: self.observed,
                gain: 1.,
                bias: 0.,
                covariance: [0.09, 0., 0.025],
                mass: policy.change_rate,
            });
        }
        let temporal = posterior(
            policy.control_prior,
            log_ratio(m.feedback.delay_ms - usual_delay(), 75_f64.powi(2), 340.),
        );
        for c in &mut self.candidates {
            c.update(m, Some(temporal));
        }
        self.candidates.sort_by(|a, b| b.mass.total_cmp(&a.mass));
        self.candidates.truncate(MAX_MAPPINGS);
        let total: f64 = self.candidates.iter().map(|x| x.mass).sum();
        self.gain = 0.;
        self.bias = 0.;
        for c in &mut self.candidates {
            c.mass /= total;
            self.gain += c.mass * c.gain;
            self.bias += c.mass * c.bias;
            if c.began_at > 1 && self.observed.saturating_sub(c.began_at) < 4 {
                self.recent_change += c.mass;
            }
        }
        self.recent_change = clamp(self.recent_change);
        // Law of total covariance. Disagreement between two narrow
        // hypotheses still makes the next prediction uncertain.
        let mut cov = [0.; 3];
        for c in &self.candidates {
            let (x, y) = (c.gain - self.gain, c.bias - self.bias);
            cov[0] += c.mass * (c.covariance[0] + x * x);
            cov[1] += c.mass * (c.covariance[1] + x * y);
            cov[2] += c.mass * (c.covariance[2] + y * y);
        }
        self.covariance = cov;
    }
}
impl Brain {
    /// Commit a prediction. The host can supply independent sensory feedback
    /// later, or pass an optional simulated rig to the step API.
    pub fn reach(&mut self, target: f64) -> Result<Reach> {
        self.wiring.motor.validate()?;
        ensure!(self.body.stage == Stage::Awake, "asleep");
        ensure!(
            self.body.alarm < self.wiring.limbic.alarm_threshold && self.body.pain < 0.75,
            "movement interrupted by alarm or pain"
        );
        let r = self.motor.predict(target, self.body.minute)?;
        self.motor.issued = r.id;
        self.motor.pending = Some(r);
        Ok(r)
    }
    pub fn contact(&mut self, v: Contact) -> Result<Movement> {
        v.validate()?;
        self.wiring.motor.validate()?;
        let r = self.motor.pending.context("no pending movement")?;
        ensure!(v.id == r.id, "observation belongs to another movement");
        ensure!(
            self.body.stage == Stage::Awake && self.body.minute.saturating_sub(r.minute) < 3,
            "stale movement"
        );
        let m = self.motor.infer(r, v, self.body.minute, &self.wiring.motor);
        self.motor.pending = None;
        self.motor.observed = self.motor.observed.saturating_add(1);
        self.motor.last = Some(m);
        if self.wiring.motor.adaptive {
            self.motor.learn(m, &self.wiring.motor);
        }
        // Changing this judgment cannot change the measured sensory values,
        // and an unreliable visual observation can never suppress a reflex.
        let x = &mut self.experience;
        x.agency = clamp(0.65 * x.agency + 0.35 * m.agency);
        x.mastery = clamp(x.mastery + 0.06 * m.reward_error);
        x.activation = clamp(x.activation + 0.20 * m.surprise());
        x.valence = (x.valence + 0.18 * m.reward_error - 0.08 * (1. - m.control)).clamp(-1., 1.);
        self.chemistry.dopamine = clamp(self.chemistry.dopamine + 0.16 * m.reward_error);
        self.affect.surprise = clamp(self.affect.surprise + 0.35 * m.surprise());
        self.body.energy = clamp(self.body.energy - 0.001 * r.command.abs());
        self.refresh();
        self.integrate(None, None);
        Ok(m)
    }
    pub(crate) fn perform_reach(
        &mut self,
        target: f64,
        rig: Option<Rig>,
    ) -> Result<(Reach, Option<Movement>)> {
        if let Some(device) = rig {
            device.validate()?;
        }
        let r = self.reach(target)?;
        let motion = match rig {
            Some(device) => Some(self.contact(device.measure(r)?)?),
            None => None,
        };
        Ok((r, motion))
    }
}
