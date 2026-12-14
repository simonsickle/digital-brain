use super::*;

/// An identification region conditional on the supplied numbers and graph.
/// This interval represents missing information, not sampling uncertainty.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Interval {
    pub low: f64,
    pub high: f64,
}
impl Interval {
    pub(super) fn point(x: f64) -> Self {
        Self { low: x, high: x }
    }
    pub(super) fn hull(a: f64, b: f64) -> Self {
        Self {
            low: a.min(b),
            high: a.max(b),
        }
    }
    pub(super) fn plus(self, other: Self) -> Self {
        Self {
            low: self.low + other.low,
            high: self.high + other.high,
        }
    }
}

/// For a single (treatment, mediator) cell the two conditional outcome
/// probabilities v are unknown. We know dot(observed, v) = mass, 0 <= v <= 1.
/// Bound dot(alternative, v) by assigning observed mass in order of its value
/// under the alternative. Strata absent from the observation remain free.
pub(super) fn reweight(observed: [f64; 2], alternative: [f64; 2], mass: f64) -> Result<Interval> {
    ensure!(
        mass >= -EPS && mass <= observed.iter().sum::<f64>() + EPS,
        "infeasible outcome mass"
    );
    let score = |max: bool| {
        let mut order = [0, 1];
        if (alternative[0] * observed[1] < alternative[1] * observed[0]) == max {
            order.swap(0, 1);
        }
        let mut rest = mass;
        let mut total = 0.;
        for i in order {
            let v = if observed[i] > 0. {
                let take = rest.min(observed[i]).max(0.);
                rest -= take;
                take / observed[i]
            } else {
                f64::from(max)
            };
            total += v * alternative[i];
        }
        total
    };
    Ok(Interval {
        low: score(false),
        high: score(true),
    })
}

/// A valid instrument with only two marginal rates per arm does not
/// generally identify the ATE. Bound each potential outcome by consistency,
/// exogeneity and the Fréchet bounds on the unknown joint probabilities.
pub(super) fn instrument(x: [f64; 2], y: [f64; 2]) -> Result<Interval> {
    let mut lo = [0.0_f64; 2];
    let mut hi = [1.0_f64; 2];
    for z in 0..2 {
        for t in 0..2 {
            let group = if t == 1 { x[z] } else { 1. - x[z] };
            lo[t] = lo[t].max(y[z] + group - 1.);
            hi[t] = hi[t].min(y[z] + 1. - group);
        }
    }
    ensure!(
        lo[0] <= hi[0] + EPS && lo[1] <= hi[1] + EPS,
        "instrument and reported rates are inconsistent"
    );
    Ok(Interval {
        low: lo[1] - hi[0],
        high: hi[1] - lo[0],
    })
}
