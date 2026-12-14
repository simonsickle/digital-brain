//! Independent simulated measurements. Truth labels are for scoring only.
use anyhow::Result;
use brain::{
    Brain,
    motor::{Contact, Fusion, Reach},
};
use serde_json::{Value, json};
struct Draw(u64);
impl Draw {
    fn uniform(&mut self, a: f64, b: f64) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let x = (self.0 >> 11) as f64 / ((1_u64 << 53) as f64);
        a + (b - a) * x
    }
    fn gaussian(&mut self) -> f64 {
        let t = self.uniform(0., std::f64::consts::TAU);
        let u = self.uniform(1e-12, 1.);
        t.cos() * (-2. * u.ln()).sqrt()
    }
    fn sample(&mut self, attempt: Reach, physical: f64, controlled: bool, common: bool) -> Contact {
        let prop = self.uniform(0.045, 0.115);
        let visual = self.uniform(0.02, 0.21);
        let felt = (physical + self.gaussian() * prop).clamp(-1., 1.);
        let independent = self.uniform(-0.85, 0.85);
        let image = if common { physical } else { independent };
        let seen = (image + self.gaussian() * visual).clamp(-1., 1.);
        let scale = if common { 80. } else { 550. };
        let limit = if controlled { 160. } else { 650. };
        Contact {
            id: attempt.id,
            felt,
            seen,
            felt_sd: prop,
            seen_sd: visual,
            asynchrony_ms: self.uniform(-scale, scale),
            delay_ms: self.uniform(30., limit),
        }
    }
}
#[derive(Default)]
struct Score {
    n: u32,
    correct: u32,
    squared: f64,
}
impl Score {
    fn add(&mut self, p: f64, y: bool) {
        self.n += 1;
        self.correct += u32::from((p >= 0.5) == y);
        self.squared += (p - f64::from(y)).powi(2);
    }
    fn result(&self) -> Value {
        json!({"n":self.n,"correct":self.correct,"brier":self.squared/self.n as f64})
    }
}
fn localization(fusion: Fusion) -> Result<Value> {
    let mut rng = Draw(579054);
    let mut ownership = Score::default();
    let mut control = Score::default();
    let mut near = Score::default();
    let mut mae = 0.;
    let mut goal_without_control = 0;
    let mut control_without_goal = 0;
    for i in 0..4096 {
        let mut b = Brain::default();
        b.wiring.motor.fusion = fusion;
        let attempt = b.reach(rng.uniform(-0.7, 0.7))?;
        let common = i % 2 == 0;
        let controlled = i % 4 < 2;
        let position = if controlled {
            (attempt.command + rng.gaussian() * 0.03).clamp(-1., 1.)
        } else {
            rng.uniform(-0.85, 0.85)
        };
        let frame = rng.sample(attempt, position, controlled, common);
        let m = b.contact(frame)?;
        mae += (m.estimate - position).abs();
        ownership.add(m.common_cause, common);
        control.add(m.control, controlled);
        if !common && frame.asynchrony_ms.abs() <= 80. {
            near.add(m.common_cause, false);
        }
        if m.goal_match > 0.7 && m.control < 0.3 {
            goal_without_control += 1;
        }
        if m.goal_match < 0.3 && m.control > 0.7 {
            control_without_goal += 1;
        }
    }
    Ok(
        json!({"position_mae":mae/4096.,"common_cause":ownership.result(),"control":control.result(),"unrelated_but_synchronous":near.result(),"goal_without_control":goal_without_control,"control_without_goal":control_without_goal}),
    )
}
#[derive(Clone, Copy)]
enum Condition {
    Original,
    Stable,
    Switch,
}
fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}
fn se(xs: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let avg = mean(xs);
    (xs.iter().map(|x| (x - avg).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt()
}
fn adaptation(
    condition: Condition,
    policy: brain::motor::MotorPolicy,
) -> Result<(Value, Vec<f64>)> {
    let original = matches!(condition, Condition::Original);
    let mut rng = Draw(if original { 819772 } else { 293516 });
    let n = if original { 128 } else { 256 };
    let mut errors = [0.; 48];
    let mut all = vec![0.; n];
    let (mut pre, mut post) = (0., 0.);
    for session in &mut all {
        let mut b = Brain::default();
        b.wiring.motor = policy;
        let gain1 = rng.uniform(0.60, 0.90);
        let gain2 = rng.uniform(1.10, 1.40);
        let bias = rng.uniform(-0.12, 0.12);
        let transition = if original {
            24
        } else {
            rng.uniform(12., 36.) as usize
        };
        let mut trial = [0.; 48];
        for (t, loss) in trial.iter_mut().enumerate() {
            let (g, d) = if t < transition || matches!(condition, Condition::Stable) {
                (gain1, bias)
            } else {
                (gain2, -bias)
            };
            let r = b.reach(rng.uniform(-0.55, 0.55))?;
            let physical = (g * r.command + d + 0.02 * rng.gaussian()).clamp(-1., 1.);
            let frame = rng.sample(r, physical, true, t % 4 != 3);
            b.contact(frame)?;
            *loss = (physical - r.target).abs();
            errors[t] += *loss / n as f64;
            *session += *loss / 48.;
            b.advance(1);
        }
        pre += mean(&trial[transition - 8..transition]) / n as f64;
        post += mean(&trial[transition..transition + 4]) / n as f64;
    }
    let mut data = json!({"physical_mae":mean(&all),"session_se":se(&all),"first4":mean(&errors[..4]),"before_switch":pre,"after_switch":post,"last8":mean(&errors[40..])});
    if original {
        data["by_trial"] = json!(errors.as_slice());
        // Match the summation order of the first experiment for reproduction.
        data["before_switch"] = json!(mean(&errors[16..24]));
        data["after_switch"] = json!(mean(&errors[24..28]));
    }
    Ok((data, all))
}
fn main() -> Result<()> {
    use brain::motor::MotorPolicy;
    let mut results = json!({});
    if std::env::args().nth(1).as_deref() == Some("--original") {
        let policy = MotorPolicy {
            change_rate: 0.,
            ..Default::default()
        };
        for mode in [Fusion::Infer, Fusion::Always, Fusion::Proprioception] {
            let name = format!("{mode:?}");
            results["position"][&name] = localization(mode)?;
            results["adaptation"][&name] = adaptation(
                Condition::Original,
                MotorPolicy {
                    fusion: mode,
                    ..policy
                },
            )?
            .0;
        }
        results["adaptation"]["Frozen"] = adaptation(
            Condition::Original,
            MotorPolicy {
                adaptive: false,
                ..policy
            },
        )?
        .0;
    } else {
        let policy = MotorPolicy::default();
        for (name, scenario) in [("stable", Condition::Stable), ("switch", Condition::Switch)] {
            let (full, reference) = adaptation(scenario, policy)?;
            results[name]["Infer"] = full;
            for (label, arm) in [
                (
                    "Single",
                    MotorPolicy {
                        change_rate: 0.,
                        ..policy
                    },
                ),
                (
                    "Always",
                    MotorPolicy {
                        fusion: Fusion::Always,
                        ..policy
                    },
                ),
                (
                    "Proprioception",
                    MotorPolicy {
                        fusion: Fusion::Proprioception,
                        ..policy
                    },
                ),
                (
                    "Frozen",
                    MotorPolicy {
                        adaptive: false,
                        ..policy
                    },
                ),
            ] {
                let (data, other) = adaptation(scenario, arm)?;
                let differences: Vec<_> = reference.iter().zip(other).map(|(a, b)| a - b).collect();
                results[name][label] = data;
                results[name]["infer_minus_control"][label] = json!({"mean":mean(&differences),"se":se(&differences),"wins":differences.iter().filter(|x| **x<0.).count(),"n":differences.len()});
            }
        }
    }
    println!("{}", serde_json::to_string_pretty(&results)?);
    Ok(())
}
