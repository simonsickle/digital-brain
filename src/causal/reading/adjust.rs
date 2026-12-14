//! Back-door standardization. Treat unreported stratum weights as unknown,
//! even when a different population's proportions are available.
use super::*;

fn strata(mask: Set) -> impl Iterator<Item = Event> {
    (0..=mask)
        .filter(move |on| on & !mask == 0)
        .map(move |on| Event { mask, on })
}

impl World {
    fn standardize(
        &self,
        mask: Set,
        x: usize,
        y: usize,
        treated: bool,
        r: &Rates,
    ) -> Result<Option<Interval>> {
        let exposed = Event::one(x, true);
        let independent = members(mask).all(|z| self.g.independent(x, z, 0, 0));
        let joint = |s: Event| {
            r.weight(s.join(exposed).ok()?)
                .or_else(|| Some(r.weight(s)? * r.prob(x, s)?))
        };
        let exposure = r
            .base(x)
            .or_else(|| strata(mask).map(joint).sum::<Option<f64>>());
        if treated && exposure == Some(0.) {
            return Ok(None);
        }
        let weight = |s: Event| -> Option<f64> {
            if !treated {
                return r.weight(s);
            }
            if let Some(w) = r.conditional(s, exposed) {
                return Some(w);
            }
            if independent {
                return r.weight(s);
            }
            Some(joint(s)? / exposure?)
        };
        let mut total = 0.;
        let mut sum = 0.;
        let mut min = 1.0_f64;
        let mut max = -1.0_f64;
        for s in strata(mask) {
            let w = weight(s);
            if w == Some(0.) {
                continue;
            }
            if matches!(r.prob(x, s), Some(0. | 1.)) {
                return Ok(None);
            }
            let Some(diff) = r.difference(x, y, s) else {
                return Ok(None);
            };
            if let Some(v) = w {
                total += v;
                sum += v * diff;
            } else {
                min = min.min(diff);
                max = max.max(diff);
            }
        }
        ensure!(total <= 1. + EPS, "subgroup weights exceed one");
        if (1. - total).abs() < EPS {
            return Ok(Some(Interval::point(sum)));
        }
        ensure!(min <= max, "subgroup probabilities do not sum to one");
        Ok(Some(Interval {
            low: sum + (1. - total) * min,
            high: sum + (1. - total) * max,
        }))
    }

    pub(super) fn adjust(
        &self,
        x: usize,
        y: usize,
        positive: bool,
        treated: bool,
        r: &Rates,
    ) -> Result<Option<Finding>> {
        let eligible = self.g.all() & !(self.hidden | bit(x) | bit(y) | self.g.descendants(x, 0));
        let mut best: Option<(Set, Interval)> = None;
        // Require both conditional rates for every compared stratum.
        // With at most 128 sentences, larger tables would be incomplete.
        for mask in 1..=eligible {
            if mask & !eligible != 0 || mask.count_ones() > 5 || !self.g.backdoor(x, y, mask) {
                continue;
            }
            let Some(current) = self.standardize(mask, x, y, treated, r)? else {
                continue;
            };
            if let Some((_, earlier)) = best {
                ensure!(
                    current.low <= earlier.high + EPS && earlier.low <= current.high + EPS,
                    "inconsistent adjustment estimates"
                );
            }
            if best.is_none_or(|(_, v)| current.high - current.low < v.high - v.low) {
                best = Some((mask, current));
            }
        }
        let Some((mask, range)) = best else {
            return Ok(None);
        };
        let variables = members(mask)
            .map(|i| self.g.names[i].as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let group = if treated {
            "among treated individuals"
        } else {
            "in the population"
        };
        let why = if range.high - range.low < EPS {
            format!(
                "Adjusted for {variables}. Aggregated within-group differences using the constraints on their distribution {group}."
            )
        } else {
            format!(
                "Adjusted for {variables}. I bounded the missing mixture {group} using the smallest and largest remaining subgroup differences."
            )
        };
        Ok(Some(Finding::estimate(range, positive, why)))
    }
}
