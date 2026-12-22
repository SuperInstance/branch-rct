# branch-rct

Stratified randomized **branch experiments** for driven dynamical systems:
snapshot an ambient epoch, branch it under commands, and price an
instrument's decision value with Fisher-exact / Mantel–Haenszel statistics.

The generalization of the relam exp10a payoff RCT, which found — from
matched turbulent states at L = 16π, same quench command, 128 branched
epochs — that **one bit of energy history moves success odds eightfold**:

| curvature bit | collapses | rate | Wilson CI |
|---|---|---|---|
| decelerating (bit 0) | 7/61 | 11.5% | [5.7%, 21.8%] |
| accelerating (bit 1) | 1/67 | 1.5% | [0.3%, 8.0%] |

Fisher two-sided p = 0.027, OR_MH = 0.117, decision value **−3.1 bits**
(`log2 OR`). Negative value is real value: the bit says when *not* to
spend the command.

```toml
[dependencies]
branch-rct = "0.1"
```

```rust
use branch_rct::*;

// 1. implement BranchableSystem for your simulator (snapshot/restore/command)
// 2. run ambient epochs, branching each under your command
let records: Vec<EpochRecord> = /* ... */;
let tables = tabulate(&records, /*min per stratum*/ 8);
let or = mantel_haenszel(&tables.iter().map(|(_, t)| *t).collect::<Vec<_>>())?;
println!("decision value: {:.2} bits", lift_bits_log2_or(or));
```

## Why a payoff RCT and not a mutual-information ladder

The exp09 state-enrichment ladder died twice honestly: (1) by theorem —
`I(X;Y|S,D) ≤ I(X;Y|S)` on average, so conditioning more state can only
flatten a memory price; (2) by sparsity — finer rungs were 53–82% smoothing
prior. A payoff lift has neither problem: POMDP value-of-information ≥ 0,
strictly positive when the bit moves branch-conditional success, and the
stratified 2×2 machinery needs only counts, not dense tensors.

## Statistics

- `fisher_exact_two_sided` — hypergeometric enumeration, R's
  `fisher.test` convention (verified against the exp10a stratum table,
  p ≈ 0.027).
- `mantel_haenszel` — pooled OR with zero-cell semantics preserved
  (`inf` when the numerator is positive; `NaN` when both vanish).
- `wilson_ci` — score interval, no normal approximation.
- `tabulate` — per-stratum 2×2 tables with a minimum-stratum gate.
- `records_to_jsonl` — analysis-interchange format.

## The instrument contract

The instrument is any discrete feature computable at the decision instant
that a memoryless observer of the stratum state could not compute —
typically one bit of history (exp10a's curvature bit `sign(ddE)`, the
second step of energy history beyond the `(E, dE)` state). Two design
deaths from the research program, worth repeating here:

- a history bit that never varies within the ambient regime (e.g.
  `E_prev > 1e-2` at sustained turbulence) is a **degenerate instrument** —
  check the bit's marginal census before burning compute;
- branch-selection artifacts (tiny-noise seeds landing on stable
  equilibria; stable periodic states) make every quench trivially succeed —
  audit the ambient trajectory's energy variance before trusting any arm.

## Independence

No dependency on `ksim` or `ba-capacity`: this crate is pure statistics
plus a two-trait system contract. The KS wiring that produced the table
above lives in the relam repo (`experiments/exp10a_payoff_rct.py`); a
composite example crate is on the roadmap.

## Validation

- Fisher p matches the exp10a stratum (4,1) table's R-verified value.
- Wilson endpoints match the exp10a analysis numbers (7/61 → [0.057, 0.218]).
- `end_to_end_recovers_instrument_direction`: synthetic system with an
  injected ground-truth instrument effect; the machinery recovers the
  direction and significance.

## License

MIT.
