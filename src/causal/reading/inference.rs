use super::*;

fn mix(z: f64, when_on: f64, when_off: f64) -> f64 {
    z * when_on + (1. - z) * when_off
}
impl World {
    pub fn infer(&self, q: &Problem, r: &Rates) -> Result<Finding> {
        let (x, y, p) = (q.x, q.y, q.positive);
        let effect = match q.test {
            Test::Marginal => {
                return Ok(match r.marginal(y, &self.g)? {
                    Some(w) => Finding::point(
                        2. * w - 1.,
                        p,
                        "Compared the marginal probability with its complement, averaging over the reported groups.",
                    ),
                    None => Finding::unknown(
                        "I need a marginal outcome probability or the rates and sizes of the groups.",
                    ),
                });
            }
            Test::Association { given } => {
                return Ok(match r.difference(x, y, given) {
                    Some(d) => Finding::point(
                        d,
                        p,
                        "Compared conditional outcome rates in the two observed groups, holding the stated selection fixed.",
                    ),
                    None => {
                        Finding::unknown("I need the outcome probability in both observed groups.")
                    }
                });
            }
            Test::Effect(e) => e,
            _ => unreachable!(),
        };
        if self.g.descendants(x, 0) & bit(y) == 0 {
            return Ok(Finding::point(
                0.,
                p,
                "No causal path reaches the outcome from the treatment.",
            ));
        }
        let via = effect.mediators();
        if via != 0 {
            // Every path visits a designated mediator. With all mediators
            // restored to their natural values the rest of the effect is zero.
            if self.g.descendants(x, via) & bit(y) == 0 {
                if matches!(effect, Effect::Direct(_)) {
                    return Ok(Finding::point(
                        0.,
                        p,
                        "Holding the mediators fixed blocks every directed path.",
                    ));
                }
                let mut effect = self.total(x, y, p, false, r)?;
                effect.explanation.insert_str(
                    0,
                    "All directed paths pass through the specified mediators. ",
                );
                return Ok(effect);
            }
            let direct = matches!(effect, Effect::Direct(_));
            if via.count_ones() == 1 && self.g.parents[x] == 0 {
                let m = via.trailing_zeros() as usize;
                if let Some(f) = self.mediation(q, r, m, direct)? {
                    return Ok(f);
                }
            }
            return Ok(Finding::unknown(
                "The reported rates do not isolate this mediated effect with the available adjustment rules.",
            ));
        }
        self.total(x, y, p, matches!(effect, Effect::Treated), r)
    }

    fn total(
        &self,
        x: usize,
        y: usize,
        positive: bool,
        treated: bool,
        r: &Rates,
    ) -> Result<Finding> {
        let g = &self.g;
        let report = |d, why| Finding::point(d, positive, why);
        let others = g.all() & !(bit(x) | bit(y));
        if g.backdoor(x, y, 0)
            && let Some(d) = r.difference(x, y, Event::default())
        {
            return Ok(report(
                d,
                "No back-door path is open. Subtracted the untreated outcome rate from the treated rate.",
            ));
        }
        let mut bound = self.adjust(x, y, positive, treated, r)?;
        if bound
            .as_ref()
            .is_some_and(|f| f.basis == Basis::ReportedRates)
        {
            return Ok(bound.unwrap());
        }
        for m in members(others & !self.hidden) {
            if !g.frontdoor(x, y, m) {
                continue;
            }
            let Some(change) = r.difference(x, m, Event::default()) else {
                continue;
            };
            let at = |v| r.difference(m, y, Event::one(x, v)).map(|d| d * change);
            let Some(on) = at(true) else { continue };
            if treated {
                return Ok(report(
                    on,
                    "Used the front-door formula in the treated population. Weighted its response to the mediator by the treatment-induced change in that mediator.",
                ));
            }
            let Some(off) = at(false) else { continue };
            if let Some(w) = r.base(x) {
                return Ok(report(
                    mix(w, on, off),
                    "Used the front-door formula. Averaged mediator response over exposure groups and multiplied by the change in mediator probability.",
                ));
            }
            bound = Some(Finding::estimate(
                Interval::hull(on, off),
                positive,
                "The mediator satisfies the front-door criterion, but the exposure prevalence is missing.",
            ));
        }
        if let Some(f) = bound {
            return Ok(f);
        }
        if !treated {
            for z in members(g.parents[x] & !self.hidden) {
                if g.parents[z] != 0 || g.descendants(z, bit(x)) & bit(y) != 0 {
                    continue;
                }
                let pair = |target| {
                    Some([
                        r.prob(target, Event::one(z, false))?,
                        r.prob(target, Event::one(z, true))?,
                    ])
                };
                if let Some((exposure, outcome)) = pair(x).zip(pair(y)) {
                    let region = bounds::instrument(exposure, outcome)?;
                    let mut f = Finding::estimate(
                        region,
                        positive,
                        format!(
                            "Bounded each potential outcome using the two arms of the exogenous instrument {}.",
                            g.names[z]
                        ),
                    );
                    f.caveats.push("A ratio of the two changes would require more assumptions to represent the population effect.".into());
                    return Ok(f);
                }
            }
        }
        Ok(Finding::unknown(
            "I need additional adjustment information or an identified intervention distribution.",
        ))
    }

    /// Natural effects for a randomized binary treatment. With an unobserved
    /// common cause Z of mediator M and outcome Y, only the mean outcome in
    /// each observed (X,M) group may be known. Reweight over Z with bounds.
    fn mediation(&self, q: &Problem, r: &Rates, m: usize, direct: bool) -> Result<Option<Finding>> {
        let (x, y) = (q.x, q.y);
        let g = &self.g;
        let rates = |t| -> Option<[f64; 2]> {
            let e = Event::one(x, t);
            Some([
                r.prob(y, e.with(m, false).ok()?)?,
                r.prob(y, e.with(m, true).ok()?)?,
            ])
        };
        let Some(off) = rates(false) else {
            return Ok(None);
        };
        let Some(active) = rates(direct) else {
            return Ok(None);
        };
        if g.backdoor(m, y, bit(x)) {
            let Some(base_m) = r.prob(m, Event::one(x, false)) else {
                return Ok(None);
            };
            let Some(other_m) = r.prob(m, Event::one(x, !direct)) else {
                return Ok(None);
            };
            let delta = mix(other_m, active[1], active[0]) - mix(base_m, off[1], off[0]);
            return Ok(Some(Finding::point(
                delta,
                q.positive,
                if direct {
                    "Compared both treatment arms using the untreated mediator distribution."
                } else {
                    "Compared the two mediator distributions using the untreated outcome rates."
                },
            )));
        }
        let extra = g.parents[m] & !bit(x);
        if extra.count_ones() != 1 || g.parents[m] & bit(x) == 0 {
            return Ok(None);
        }
        let z = extra.trailing_zeros() as usize;
        if g.parents[z] != 0 || !g.backdoor(m, y, bit(x) | bit(z)) {
            return Ok(None);
        }
        let Some(p) = r.base(z) else { return Ok(None) };
        let table = |t| -> Option<[f64; 2]> {
            let e = Event::one(x, t);
            Some([
                r.prob(m, e.with(z, false).ok()?)?,
                r.prob(m, e.with(z, true).ok()?)?,
            ])
        };
        let Some((m0, m1)) = table(false).zip(table(true)) else {
            return Ok(None);
        };
        let base = mix(mix(p, m0[1], m0[0]), off[1], off[0]);
        let mut region = Interval::point(-base);
        for (j, outcome_rate) in active.into_iter().enumerate() {
            let weights = |arm: bool| {
                let rates = if arm { m1 } else { m0 };
                let pick = |v| if j == 1 { v } else { 1. - v };
                [(1. - p) * pick(rates[0]), p * pick(rates[1])]
            };
            let obs = weights(direct);
            let alt = weights(!direct);
            let mass = (obs[0] + obs[1]) * outcome_rate;
            region = region.plus(bounds::reweight(obs, alt, mass)?);
        }
        Ok(Some(Finding::estimate(
            region,
            q.positive,
            format!(
                "The outcome table omits {}. Bounded the reweighted outcome within each mediator stratum using the available mixture constraints.",
                g.names[z]
            ),
        )))
    }
}
