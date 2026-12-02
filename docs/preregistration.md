# Pre-registered expectations: Phase 1 (decomposed online updater)

Logged 2026-12-02, before any code or results exist.

## Setup
Training is split by **parameter blocks**. Each step, the scheduler picks blocks that get a true backward pass. The update rule fills in the other blocks (skip / stale / predicted). A staleness knob `s` computes a block's gradient against weights from `s` updates earlier, mimicking Phase 2's time-separated execution. The reference is ordinary synchronous fine-tuning from the same checkpoint.

## Primary expectation (Evan)
One of two outcomes:

- **H1: aggregate equivalence.** The fractured block updates add up, over training, to the same change the synchronous updater would have made.
- **H2: compensation divergence.** A block updated while its neighbours are frozen or stale learns a different update than it would have, because it compensates for its neighbours' missing moves. Analogy: dropout teaches individual neurons different behaviour than training with all neurons active does.

Refinement (Claude's proposal): H2 has two outcomes that need telling apart:
- **H2a:** different weights, equivalent model. The compensation is harmless, and Phase 1 still passes.
- **H2b:** different weights, worse model. Phase 1 fails.

A model-level equivalence test can't tell H1 from H2a. The weight-space measurements below can.

## Follow-up hypothesis if H2 holds (Evan)
- **H3: a block can infer its neighbours from its own history.** A block can't see what its neighbours are doing now, but it can see how it has been updated so far. If it moved *this* way and not *that* way, the difference must have been covered by its neighbours. So its own history gives an estimate of "how the other blocks are thinking": what share of the learning it should do itself, and which parts, i.e. its domain of responsibility.

Mathematical grounding (Claude): to first order,

    Δg_i ≈ H_ii Δθ_i + Σ_{j≠i} H_ij Δθ_j + minibatch noise

Block `i` knows its own move `Δθ_i`. If it estimates its own curvature `H_ii`, the leftover `Δg_i − H_ii Δθ_i` estimates `Σ_j H_ij Δθ_j`: its neighbours' moves, as felt through the curvature that couples them. The open question is whether this signal survives the minibatch noise once averaged over steps.

**Testable form:** a per-block predictor of the synchronous (counterfactual) update, trained two ways:
1. on the block's current gradient only
2. on its current gradient plus its own update history

H3 is supported if (2) cuts held-out prediction error (MSE) by **≥20% relative** to (1), and that improvement exceeds its own across-seed standard deviation. (20% is the margin, fixed here before any run.)

## Measurements
- **Model equivalence:** held-out loss, two or three benchmarks, and KL between the two models' outputs on fixed prompts. Tested with TOST. The margin δ is the seed-to-seed spread of ordinary fine-tunes, measured on a *separate* pilot set of baseline seeds.
- **Counterfactual update agreement:** at checkpoints, start from the same weights θ and compute both the decomposed update and the synchronous update. Record per-block cosine similarity and norm ratio. The noise floor is the cosine between two synchronous updates from θ on different minibatches.
- **Trajectory drift:** distance from a seed-matched reference run, compared with the distance between baseline seeds.
- **Representation similarity:** per-layer CKA between final models, compared with baseline seed-to-seed CKA.

## Decision rules (fixed now)
| Outcome | Counterfactual cosine / CKA | TOST |
|---|---|---|
| H1 | within baseline noise | pass |
| H2a | below baseline noise, structured by block | pass |
| H2b | — | fail |

"Structured by block" = per-block deviation (1 − cosine) depends significantly on block identity/depth (regression on depth + one-way test across blocks), not iid scatter. Primary equivalence endpoint is held-out loss; see the design doc §7 for the full operationalization. H3 is run only if H2a or H2b is observed.

## Related work to check against
- Dropout and co-adaptation (Srivastava et al. 2014)
- Learned optimizers that use each parameter's own history (Andrychowicz et al. 2016)
- Learners that model other learners' updates (LOLA; Foerster et al. 2018)
- Jacobi vs Gauss-Seidel block coordinate descent
