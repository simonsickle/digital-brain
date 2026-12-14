use super::*;

/// Store only reported probabilities and their elementary complements.
/// A missing row is meaningful. Never impute it from a model or a prior.
#[derive(Default)]
pub(super) struct Rates {
    rows: BTreeMap<(Event, Event), f64>,
    pub percent: bool,
}
impl Rates {
    pub fn parse(g: &Graph, text: &str) -> Result<Self> {
        let mut r = Self::default();
        ensure!(
            parse::statements(text).count() <= 128,
            "too many reported probabilities"
        );
        for s in parse::statements(text) {
            let (given, rate) = if let Some(a) = s.strip_prefix("for those who are ") {
                let (names, row) = a
                    .split_once(", the probability of ")
                    .context("expected conditional probability")?;
                (Event::parse(g, names)?, row)
            } else {
                let row = s
                    .strip_prefix("the overall probability of ")
                    .or_else(|| s.strip_prefix("the probability of "))
                    .context("expected a probability")?;
                (Event::default(), row)
            };
            let (target, n) = rate.rsplit_once(" is ").context("missing numerical rate")?;
            let e = Event::parse(g, target)?;
            ensure!(e.mask & given.mask == 0, "target overlaps conditioning set");
            let p = if let Some(number) = n.strip_suffix('%') {
                r.percent = true;
                number.trim().parse::<f64>()? / 100.
            } else {
                n.parse::<f64>()?
            };
            ensure!(
                (0.0..=1.0).contains(&p),
                "probability must lie between 0 and 1"
            );
            r.insert(e, given, p)?;
            if e.mask.count_ones() == 1 {
                r.insert(
                    Event {
                        mask: e.mask,
                        on: e.mask ^ e.on,
                    },
                    given,
                    1. - p,
                )?;
            }
        }
        // Reject inconsistent partitions, including impossible intersections.
        let mut sums = BTreeMap::new();
        for (&(e, given), &value) in &r.rows {
            let total = sums.entry((e.mask, given)).or_insert(0.);
            *total += value;
            ensure!(
                *total <= 1. + EPS,
                "incompatible probabilities in one partition"
            );
            if given.mask == 0 {
                for i in members(e.mask) {
                    if let Some(w) = r.base(i) {
                        let max = if e.on & bit(i) == 0 { 1. - w } else { w };
                        ensure!(
                            value <= max + EPS,
                            "a joint probability exceeds its marginal"
                        );
                    }
                }
            } else if let Some(w) = r.weight(given) {
                // A reported zero can be rounded. Never rely on that group's
                // conditional rate. Its complement can still fix a marginal.
                if let Some(joint) = r.get(given.join(e)?, Event::default()) {
                    ensure!(
                        (joint - w * value).abs() < EPS,
                        "joint and conditional probabilities disagree"
                    );
                }
            }
        }
        Ok(r)
    }
    fn insert(&mut self, target: Event, given: Event, v: f64) -> Result<()> {
        if let Some(old) = self.rows.insert((target, given), v) {
            ensure!(
                (old - v).abs() < EPS,
                "two reported values for one probability disagree"
            );
        }
        Ok(())
    }
    fn get(&self, event: Event, given: Event) -> Option<f64> {
        self.rows.get(&(event, given)).copied()
    }
    pub fn base(&self, i: usize) -> Option<f64> {
        self.get(Event::one(i, true), Event::default())
    }
    pub fn weight(&self, e: Event) -> Option<f64> {
        if e.mask == 0 {
            Some(1.)
        } else {
            self.get(e, Event::default())
        }
    }
    pub fn prob(&self, target: usize, given: Event) -> Option<f64> {
        self.conditional(Event::one(target, true), given)
    }
    pub(super) fn conditional(&self, e: Event, given: Event) -> Option<f64> {
        if self.weight(given) == Some(0.) {
            return None;
        }
        if let Some(p) = self.get(e, given) {
            return Some(p);
        }
        let w = self.weight(given)?;
        if w <= 0. {
            return None;
        }
        let joint = self.weight(given.join(e).ok()?)?;
        (joint <= w + EPS).then_some((joint / w).clamp(0., 1.))
    }
    pub fn marginal(&self, target: usize, graph: &Graph) -> Result<Option<f64>> {
        let mut answer = self.base(target);
        for z in members(graph.all() & !bit(target)) {
            let Some(w) = self.base(z) else { continue };
            let contribution = |v, weight| {
                if weight == 0. {
                    Some(0.)
                } else {
                    self.prob(target, Event::one(z, v)).map(|p| p * weight)
                }
            };
            let Some((on, off)) = contribution(true, w).zip(contribution(false, 1. - w)) else {
                continue;
            };
            let mixed = on + off;
            if let Some(old) = answer {
                ensure!(
                    (old - mixed).abs() < EPS,
                    "incompatible estimates for the marginal probability"
                );
            }
            answer = Some(mixed);
        }
        Ok(answer)
    }
    pub fn difference(&self, x: usize, y: usize, given: Event) -> Option<f64> {
        let on = self.prob(y, given.with(x, true).ok()?)?;
        let off = self.prob(y, given.with(x, false).ok()?)?;
        Some(on - off)
    }
}
