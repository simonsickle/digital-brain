//! Reduced dynamics. One integration step is one simulated minute.
//! All chemical channels are unitless signals, never clinical concentrations.
use crate::{Brain, approach, clamp};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Stage {
    Awake,
    Nrem,
    Rem,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Body {
    pub minute: u64,
    pub stage: Stage,
    pub phase_minutes: u64,
    pub sleep_minutes: u64,
    pub light_override: Option<f64>,
    pub light: f64,
    pub adenosine: f64,
    pub hunger: f64,
    pub thirst: f64,
    pub pain: f64,
    pub energy: f64,
    pub loneliness: f64,
    pub arousal: f64,
    pub sympathetic: f64,
    pub heart_bpm: f64,
    pub breaths_per_min: f64,
    pub temperature_c: f64,
    pub alarm: f64,
    pub sleep_drive: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Chemistry {
    pub melatonin: f64,
    pub cortisol: f64,
    pub dopamine: f64,
    pub serotonin: f64,
    pub oxytocin: f64,
    pub norepinephrine: f64,
    pub acetylcholine: f64,
    pub orexin: f64,
    pub endorphins: f64,
    pub adrenaline: f64,
}
impl Default for Chemistry {
    fn default() -> Self {
        Self {
            melatonin: 0.03,
            cortisol: 0.52,
            dopamine: 0.4,
            serotonin: 0.55,
            oxytocin: 0.25,
            norepinephrine: 0.4,
            acetylcholine: 0.6,
            orexin: 0.7,
            endorphins: 0.1,
            adrenaline: 0.1,
        }
    }
}
impl Default for Body {
    fn default() -> Self {
        Self {
            minute: 420,
            stage: Stage::Awake,
            phase_minutes: 0,
            sleep_minutes: 0,
            light_override: None,
            light: 1.,
            adenosine: 0.12,
            hunger: 0.22,
            thirst: 0.18,
            pain: 0.,
            energy: 0.96,
            loneliness: 0.2,
            arousal: 0.7,
            sympathetic: 0.25,
            heart_bpm: 68.,
            breaths_per_min: 14.,
            temperature_c: 36.6,
            alarm: 0.,
            sleep_drive: 0.1,
        }
    }
}

impl Brain {
    pub(crate) fn switch(&mut self, stage: Stage) {
        let b = &mut self.body;
        if stage == b.stage {
            return;
        }
        b.stage = stage;
        b.phase_minutes = 0;
        if stage == Stage::Awake {
            b.sleep_minutes = 0;
        }
        if stage != Stage::Awake {
            self.motor.pending = None;
            self.sight.dismiss();
        }
        if stage == Stage::Nrem {
            self.memory.consolidate(b.minute);
            self.circuit.sleep(&self.wiring.plasticity);
            self.notebook.refresh_observations(&self.memory, None);
            if self.wiring.access.source_learning && self.wiring.access.source_monitor {
                self.perspective.consolidate();
            }
        }
        if stage == Stage::Rem {
            self.memory.replay(b.minute);
            self.affect.fear *= 0.8;
            self.affect.anger *= 0.8;
        }
        self.shift_access();
        self.refresh();
    }
    pub(crate) fn refresh(&mut self) {
        let b = &mut self.body;
        let c = &self.chemistry;
        let awake = b.stage == Stage::Awake;
        b.sleep_drive =
            clamp(0.78 * b.adenosine + 0.37 * c.melatonin - 0.14 * c.orexin - 0.35 * b.alarm);
        b.sympathetic = clamp(
            0.08 + 0.46 * c.adrenaline
                + 0.24 * c.norepinephrine
                + 0.25 * b.pain
                + 0.18 * self.experience.social_pain
                + 0.2 * self.affect.fear,
        );
        b.arousal = if awake {
            clamp(
                0.43 + 0.42 * c.orexin + 0.35 * c.norepinephrine + 0.3 * b.alarm
                    - 0.47 * b.sleep_drive,
            )
        } else if b.stage == Stage::Rem {
            0.19
        } else {
            0.07
        };
        b.heart_bpm = 51. + 11. * b.arousal + 56. * b.sympathetic;
        b.breaths_per_min = 10. + 3. * b.arousal + 10. * b.sympathetic;
        self.control = if awake {
            clamp(
                0.58 + 0.33 * b.energy + 0.18 * c.serotonin
                    - 0.44 * b.sleep_drive
                    - 0.4 * c.cortisol
                    - 0.26 * self.affect.fear
                    - 0.15 * (b.thirst + b.hunger)
                    - 0.3 * b.pain
                    - 0.18 * self.experience.shame,
            )
        } else {
            0.
        };
    }
    pub(crate) fn tick(&mut self) {
        let b = &mut self.body;
        let c = &mut self.chemistry;
        b.minute += 1;
        if self
            .motor
            .pending
            .is_some_and(|r| b.minute.saturating_sub(r.minute) >= 3)
        {
            self.motor.pending = None;
        }
        self.workspace
            .contents
            .retain(|item| b.minute.saturating_sub(item.minute) <= 20);
        b.phase_minutes += 1;
        let h = (b.minute % 1440) as f64 / 60.;
        let wave = |peak: f64| ((h - peak) * std::f64::consts::TAU / 24.).cos();
        b.light = b
            .light_override
            .unwrap_or(if (7.0..20.0).contains(&h) { 1. } else { 0. });
        let awake = b.stage == Stage::Awake;
        if !awake {
            b.sleep_minutes += 1;
            self.memory.slept += 1;
        }
        approach(
            &mut b.adenosine,
            if awake { 1. } else { 0. },
            if awake { 760. } else { 245. },
        );
        approach(
            &mut c.melatonin,
            0.02 + 0.97 * clamp((wave(2.) - 0.14) * 2.6) * (1. - 0.96 * b.light),
            32.,
        );
        approach(
            &mut c.orexin,
            if awake {
                clamp(0.85 - 0.55 * c.melatonin + 0.25 * b.alarm)
            } else {
                0.06
            },
            18.,
        );
        approach(
            &mut c.cortisol,
            clamp(
                0.27 + 0.19 * wave(8.)
                    + 0.52 * self.affect.fear
                    + 0.22 * b.pain
                    + 0.23 * self.experience.social_pain
                    + 0.26 * self.affect.anger,
            ),
            44.,
        );
        approach(&mut c.adrenaline, 0.06 + 0.68 * b.alarm, 5.);
        approach(
            &mut c.norepinephrine,
            if awake {
                0.34 + 0.48 * b.alarm + 0.15 * self.affect.interest
            } else {
                0.05
            },
            8.,
        );
        approach(
            &mut c.acetylcholine,
            match b.stage {
                Stage::Awake => 0.55 + 0.35 * self.affect.interest,
                Stage::Rem => 0.92,
                Stage::Nrem => 0.12,
            },
            6.,
        );
        approach(&mut c.dopamine, 0.4, 17.);
        approach(&mut c.oxytocin, 0.2, 95.);
        approach(&mut c.endorphins, 0.1, 40.);
        approach(
            &mut c.serotonin,
            0.5 + 0.14 * b.light - 0.2 * c.cortisol,
            100.,
        );
        approach(&mut b.alarm, 0., 7.);
        approach(&mut b.pain, 0., 120. / (1. + c.endorphins));
        let rate = if awake { 1. } else { 0.3 };
        b.hunger = clamp(b.hunger + rate / 1100.);
        b.thirst = clamp(b.thirst + rate / 880.);
        b.loneliness = clamp(b.loneliness + rate / 2200.);
        b.energy = clamp(if awake {
            b.energy - (0.56 + 0.14 * b.hunger + 0.16 * b.thirst + 0.12 * b.sympathetic) / 1000.
        } else {
            b.energy + 0.002
        });
        b.temperature_c = 36.7 + 0.32 * wave(17.) + 0.14 * b.sympathetic;
        self.affect.decay(c.serotonin);
        self.integrate_experience();
        self.refresh();
        let b = &self.body;
        // Hysteresis, an alert override, and a hard homeostatic backstop.
        let next = match b.stage {
            Stage::Awake if b.alarm < 0.32 && (b.sleep_drive >= 0.792 || b.adenosine >= 0.825) => {
                Stage::Nrem
            }
            Stage::Nrem | Stage::Rem
                if b.alarm > 0.72
                    || b.sleep_minutes >= 540
                    || (b.sleep_minutes >= 390 && b.sleep_drive < 0.18) =>
            {
                Stage::Awake
            }
            Stage::Nrem if b.phase_minutes >= 70 => Stage::Rem,
            Stage::Rem if b.phase_minutes >= 20 => Stage::Nrem,
            _ => b.stage,
        };
        self.switch(next);
        self.background();
    }
}
