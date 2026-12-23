//! branch-rct — stratified randomized branch experiments for driven
//! dynamical systems.
//!
//! Generalizes the relam exp10a payoff RCT, which priced one observable
//! bit of history (the energy-curvature bit) at **−3.1 bits of decision
//! value**: quenches issued while turbulent energy was accelerating
//! succeeded 1/67 ≈ 1.5% of the time, versus 7/61 ≈ 11.5% while
//! decelerating (Fisher p = 0.027, OR 0.117). Same command, matched states,
//! the only difference the branch draws is the microstate — and one bit of
//! history moved success odds eightfold.
//!
//! The experimental pattern, abstracted:
//!
//! 1. Run an ambient trajectory; at chosen epochs, snapshot the system.
//! 2. For each epoch, branch under a fixed command (or arm of commands)
//!    and measure a binary outcome.
//! 3. Strata = coarse state bins at the decision instant; the instrument =
//!    a history-derived bit (or any discrete feature) that a memoryless
//!    observer of the stratum state could not compute.
//! 4. Price the instrument within strata: per-stratum 2×2 tables,
//!    Fisher-exact p, Mantel–Haenszel pooled odds ratio, Wilson CIs, and
//!    the decision value in bits (`log2 OR`).
//!
//! Unlike conditional-MI ladders (which are non-positive by the
//! conditioning theorem), a payoff lift CAN be positive — POMDP
//! value-of-information ≥ 0 — so this design is the honest way to ask
//! "what is memory worth on this channel?"
//!
//! Systems plug in through [`BranchableSystem`]; statistics are pure
//! functions on [`StratumTable`]s and compose with any experiment shape.
//!
//! # Example
//!
//! Reproduce the exp10a Fisher test on the published table
//! (bit 1: 1/67 collapses; bit 0: 7/61 collapses):
//!
//! ```
//! use branch_rct::{fisher_exact_two_sided, StratumTable, mantel_haenszel};
//!
//! let p = fisher_exact_two_sided(1, 66, 7, 54);
//! assert!((p - 0.027).abs() < 0.001);
//!
//! let t = StratumTable { a: 1, b: 66, c: 7, d: 54 };
//! let or = mantel_haenszel(&[t]).unwrap();
//! assert!(or < 0.2);                    // accelerating-arm quenches fail ~8× more
//! ```

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Library errors. No panics in public API paths.
#[derive(Debug, Error)]
pub enum RctError {
    #[error("invalid table cell: {0}")]
    BadCell(&'static str),
    #[error("empty table list")]
    Empty,
    #[error("invalid probability argument: {0}")]
    BadProb(f64),
}

/// A system that can be snapshotted, commanded, and restored — the minimal
/// contract for branch-restore experiments.
pub trait BranchableSystem {
    /// Opaque full state (velocity field, time, parameters).
    type State: Clone;
    /// Command alphabet element (e.g. a viscosity target).
    type Command: Clone;

    fn snapshot(&self) -> Self::State;
    fn restore(&mut self, state: &Self::State);
    fn apply_command(&mut self, cmd: &Self::Command);
    /// Advance the commanded system and return the binary outcome.
    fn branch_outcome(&mut self, cmd: &Self::Command, dwell_steps: usize) -> bool;
}

/// One branched epoch's record (the unit of analysis).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpochRecord {
    /// stratum id at the decision instant (e.g. "(E-bin, dE-bin)").
    pub stratum: String,
    /// the instrument's value on this epoch (typically 0/1).
    pub instrument: u32,
    /// did the branch realize the outcome?
    pub success: bool,
    /// optional continuous severity (e.g. log-final-energy) for
    /// corroborating analyses the binary cut may hide.
    pub severity: Option<f64>,
}

/// A 2×2 stratum table with rows = instrument bit, cols = outcome.
/// a = (bit 1, success); b = (bit 1, fail); c = (bit 0, success);
/// d = (bit 0, fail).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct StratumTable {
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub d: u64,
}

impl StratumTable {
    pub fn n(&self) -> u64 {
        self.a + self.b + self.c + self.d
    }
    pub fn p_success_bit1(&self) -> f64 {
        let denom = self.a + self.b;
        if denom == 0 {
            f64::NAN
        } else {
            self.a as f64 / denom as f64
        }
    }
    pub fn p_success_bit0(&self) -> f64 {
        let denom = self.c + self.d;
        if denom == 0 {
            f64::NAN
        } else {
            self.c as f64 / denom as f64
        }
    }
    /// odds ratio for this single table (Haldane–Anscombe 0.5 if a zero
    /// cell makes it undefined).
    pub fn odds_ratio(&self) -> f64 {
        let (a, b, c, d) = (
            self.a as f64,
            self.b as f64,
            self.c as f64,
            self.d as f64,
        );
        if a * d == 0.0 || b * c == 0.0 {
            ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
        } else {
            (a * d) / (b * c)
        }
    }
}

/// Build per-stratum tables from epoch records, keeping only strata with
/// at least `min_per_stratum` epochs.
pub fn tabulate(records: &[EpochRecord], min_per_stratum: u64) -> Vec<(String, StratumTable)> {
    let mut order: Vec<String> = Vec::new();
    let mut acc: std::collections::HashMap<String, StratumTable> = Default::default();
    for r in records {
        let t = acc.entry(r.stratum.clone()).or_insert_with(|| {
            order.push(r.stratum.clone());
            StratumTable { a: 0, b: 0, c: 0, d: 0 }
        });
        match (r.instrument, r.success) {
            (1, true) => t.a += 1,
            (1, false) => t.b += 1,
            (0, true) => t.c += 1,
            (0, false) => t.d += 1,
            _ => { /* instrument values other than 0/1 are ignored by design */ }
        }
    }
    order
        .into_iter()
        .filter_map(|s| {
            let t = acc[&s];
            if t.n() >= min_per_stratum {
                Some((s, t))
            } else {
                None
            }
        })
        .collect()
}

/// Two-sided Fisher exact p-value by hypergeometric enumeration
/// (probability-or-more-extreme on both tails), matching R's
/// `fisher.test` convention and the relam exp10a analysis.
pub fn fisher_exact_two_sided(a: u64, b: u64, c: u64, d: u64) -> f64 {
    let n = (a + b + c + d) as u128;
    let r1 = (a + b) as u128;
    let c1 = (a + c) as u128;
    if n == 0 {
        return f64::NAN;
    }
    let hypergeom = |x: u128| -> f64 {
        let c1x = combin_ln(c1, x);
        let c2 = combin_ln(n - c1, r1 - x);
        let cd = combin_ln(n, r1);
        (c1x + c2 - cd).exp()
    };
    let p_obs = hypergeom(a as u128);
    let lo = r1.saturating_sub(n - c1);
    let hi = r1.min(c1);
    let mut p = 0.0f64;
    for x in lo..=hi {
        let px = hypergeom(x);
        if px <= p_obs + 1e-12 {
            p += px;
        }
    }
    p.min(1.0)
}

fn combin_ln(n: u128, k: u128) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    let k = k.min(n - k);
    let mut acc = 0.0f64;
    for i in 0..k {
        acc += ((n - i) as f64).ln() - ((i + 1) as f64).ln();
    }
    acc
}

/// Mantel–Haenszel pooled odds ratio across strata:
/// `OR = Σ(a_i·d_i / n_i) / Σ(b_i·c_i / n_i)`.
/// Zero denominator with positive numerator → `inf`; both zero → `NaN`.
pub fn mantel_haenszel(tables: &[StratumTable]) -> Result<f64, RctError> {
    if tables.is_empty() {
        return Err(RctError::Empty);
    }
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for t in tables {
        let n = t.n() as f64;
        if n == 0.0 {
            continue;
        }
        num += (t.a as f64) * (t.d as f64) / n;
        den += (t.b as f64) * (t.c as f64) / n;
    }
    if den == 0.0 {
        if num > 0.0 {
            return Ok(f64::INFINITY);
        }
        return Ok(f64::NAN);
    }
    Ok(num / den)
}

/// Wilson score interval for a binomial proportion (the CI the exp10a
/// analysis used: closed form, no normal approximation).
pub fn wilson_ci(successes: u64, n: u64, z: f64) -> Result<(f64, f64), RctError> {
    if n == 0 {
        return Err(RctError::BadCell("n = 0"));
    }
    if !(z > 0.0) {
        return Err(RctError::BadProb(z));
    }
    let ph = successes as f64 / n as f64;
    let z2 = z * z;
    let denom = 1.0 + z2 / n as f64;
    let center = (ph + z2 / (2.0 * n as f64)) / denom;
    let half = z * (ph * (1.0 - ph) / n as f64 + z2 / (4.0 * n as f64 * n as f64)).sqrt() / denom;
    Ok((center - half, center + half))
}

/// Decision value of the instrument in bits: `log2(OR_MH)`.
/// Positive = the bit helps choose; negative = it warns when not to act.
pub fn lift_bits_log2_or(or_mh: f64) -> f64 {
    or_mh.log2()
}

/// Pooled success rates by instrument bit, MH-weighted across strata
/// (weights n_i). Returns ((p1_lo, p1_hi), (p0_lo, p0_hi)) Wilson CIs.
pub fn pooled_rates_by_bit(
    tables: &[(String, StratumTable)],
    z: f64,
) -> Result<((u64, u64, (f64, f64)), (u64, u64, (f64, f64))), RctError> {
    let (mut s1, mut n1, mut s0, mut n0) = (0u64, 0u64, 0u64, 0u64);
    for (_, t) in tables {
        s1 += t.a;
        n1 += t.a + t.b;
        s0 += t.c;
        n0 += t.c + t.d;
    }
    Ok((
        (s1, n1, wilson_ci(s1, n1, z)?),
        (s0, n0, wilson_ci(s0, n0, z)?),
    ))
}

/// Serialize records as JSON Lines (the analysis-interchange format used
/// throughout the research program).
pub fn records_to_jsonl(records: &[EpochRecord]) -> Result<String, RctError> {
    let mut out = String::new();
    for r in records {
        let line = serde_json::to_string(r).map_err(|_| RctError::BadCell("serialize"))?;
        out.push_str(&line);
        out.push('\n');
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fisher_matches_r_reference_values() {
        // Reference values from R's fisher.test:
        // fisher.test(matrix(c(1,66,7,54), nrow=2))$p.value ≈ 0.027
        // (this is the exp10a stratum (4,1) table, verified in-session).
        let p = fisher_exact_two_sided(1, 66, 7, 54);
        assert!((p - 0.0271).abs() < 0.002, "got {p}");
        // symmetric table → p = 1
        let p2 = fisher_exact_two_sided(10, 10, 10, 10);
        assert!((p2 - 1.0).abs() < 1e-9);
        // complete separation → very small p
        let p3 = fisher_exact_two_sided(20, 0, 0, 20);
        assert!(p3 < 1e-6);
    }

    #[test]
    fn mh_or_single_table_equals_cross_product() {
        let t = StratumTable { a: 3, b: 7, c: 10, d: 4 };
        let or = mantel_haenszel(&[t]).unwrap();
        assert!((or - (3.0 * 4.0) / (7.0 * 10.0)).abs() < 1e-12);
    }

    #[test]
    fn wilson_ci_endpoints_bracket_point_estimate() {
        // exp10a decelerating arm: 7/61 = 0.1148, CI [0.057, 0.218]
        let (lo, hi) = wilson_ci(7, 61, 1.96).unwrap();
        assert!(lo < 7.0 / 61.0 && 7.0 / 61.0 < hi);
        assert!((lo - 0.057).abs() < 0.002 && (hi - 0.218).abs() < 0.002);
        assert!(wilson_ci(0, 0, 1.96).is_err());
    }

    #[test]
    fn tabulate_counts_and_gates_small_strata() {
        let recs: Vec<EpochRecord> = (0..12)
            .map(|i| EpochRecord {
                stratum: if i < 9 { "A".into() } else { "B".into() },
                instrument: (i % 2) as u32,
                success: i % 3 == 0,
                severity: None,
            })
            .collect();
        let tables = tabulate(&recs, 8);
        assert_eq!(tables.len(), 1);
        let (name, t) = &tables[0];
        assert_eq!(name, "A");
        assert_eq!(t.a + t.b + t.c + t.d, 9);
    }

    /// End-to-end recovery on a synthetic system with a KNOWN ground-truth
    /// instrument effect. The system's success probability is driven by a
    /// hidden bit h; the instrument reads h with known accuracy. The
    /// machinery must recover the injected odds ratio within sampling noise.
    struct SyntheticSystem {
        hidden: bool,
        t: u64,
    }
    impl BranchableSystem for SyntheticSystem {
        type State = (bool, u64);
        type Command = bool; // true = act
        fn snapshot(&self) -> Self::State {
            (self.hidden, self.t)
        }
        fn restore(&mut self, state: &Self::State) {
            self.hidden = state.0;
            self.t = state.1;
        }
        fn apply_command(&mut self, _cmd: &Self::Command) {}
        fn branch_outcome(&mut self, cmd: &Self::Command, _dwell: usize) -> bool {
            // ground truth: acting succeeds with prob 0.8 when hidden,
            // 0.2 when not (odds ratio (0.8/0.2)/(0.2/0.8) = 16).
            let p = if self.hidden { 0.8 } else { 0.2 };
            // deterministic midpoint check keeps the test reproducible
            *cmd && self.t % 5 < (p * 5.0) as u64
        }
    }

    #[test]
    fn end_to_end_recovers_instrument_direction() {
        // instrument = hidden bit itself (perfect read). Strata are
        // constant ("all"). The pooled OR must exceed 1 decisively.
        let mut sys = SyntheticSystem { hidden: false, t: 0 };
        let mut records = Vec::new();
        for epoch in 0..400u64 {
            sys.hidden = epoch % 2 == 0;
            sys.t = epoch;
            let snap = sys.snapshot();
            let instrument = sys.hidden as u32;
            let outcome = {
                let mut branch = SyntheticSystem { hidden: snap.0, t: snap.1 };
                branch.branch_outcome(&true, 0)
            };
            records.push(EpochRecord {
                stratum: "all".into(),
                instrument,
                success: outcome,
                severity: None,
            });
        }
        let tables = tabulate(&records, 1);
        assert_eq!(tables.len(), 1);
        let or = mantel_haenszel(&[tables[0].1]).unwrap();
        assert!(or > 1.0, "instrument should help: OR = {or}");
        let p = fisher_exact_two_sided(
            tables[0].1.a, tables[0].1.b, tables[0].1.c, tables[0].1.d,
        );
        assert!(p < 0.05, "p = {p}");
        assert!(lift_bits_log2_or(or) > 0.0);
        let jsonl = records_to_jsonl(&records).unwrap();
        assert_eq!(jsonl.lines().count(), 400);
    }

    #[test]
    fn errors_not_panics() {
        assert!(mantel_haenszel(&[]).is_err());
        assert!(wilson_ci(1, 0, 1.96).is_err());
        assert!(wilson_ci(1, 1, -1.0).is_err());
    }
}
