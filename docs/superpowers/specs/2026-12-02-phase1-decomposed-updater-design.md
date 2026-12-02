# CostProfileFaking, Phase 1: Decomposed Online Updater (design)

Status: draft for approval · 2026-12-02
Pre-registered expectations: [docs/preregistration.md](../../preregistration.md)
Source notes: `bluedot/taisps` (Obsidian vault, outside this repo)

**What this project is.** Robustness research on telemetry-based compute-governance verification. Some AI-governance proposals would classify a datacenter's workload (training vs. inference) from hardware telemetry. This project tests how robust such a classifier is: can a cooperating operator's training run produce telemetry that a classifier reads as inference, without hidden cost? A negative result strengthens the case for telemetry verification; a positive result tells verifier designers which channels they can and can't rely on. This is the standard red-team framing used in AI-governance sprints (BlueDot TAISPS). The method changes the real workload and never spoofs sensor readings.

Throughout, **(E)** marks a decision Evan made. **(C)** marks Claude's call, open to correction.

---

## 1. Intent

**Research question.** Can a training run be shaped so that observed telemetry (power draw, GPU utilization, memory, interconnect and network traffic) matches inference serving, while training time stays workable, energy cost stays close enough that an operator would plausibly use it, and the final model is statistically the same?

**Why this phase comes first.** A disguise needs freedom over *when* training work happens. Ordinary gradient descent has none: each optimizer step must finish before the next begins (Defeater 1 in the ideation notes). Phase 1 builds and validates an updater that removes that constraint, by splitting each update by parameter block and filling in unfinished blocks with stale or predicted values. That validation stands on its own and comes before any telemetry question.

## 2. Roadmap (E)

| Phase | What | Exit test | In this sprint? |
|---|---|---|---|
| **1** | Decoupled, decomposed online updater: parameter-block split, staleness, update-rule ladder, prioritization function (pf) | **Frontier map**: for each rung × schedule, the equivalence-vs-backward-FLOPs-skipped curve across the s sweep; a non-trivial frontier (real savings with equivalence held) is the win (§7, §12-P1) | **Yes** |
| 2 | Noising scheduler + a physics-informed emulator of GPU telemetry (SINDy or FNO) fitted to real inference traces | Training telemetry matched to inference at resolution *r*, with a detectable-difference floor ε (§9) | Trace collection + baseline emulator only (C) |
| 3 | Joint (disguise-aware) pf, with the emulator as a differentiable stand-in | Fine-tune re-run from the same base checkpoint with joint pf is equivalent to baseline | No |
| later | Exact / information-theoretic equivalence; models learning the scheduler endogenously | — | No |

"Re-run from scratch" in Phase 3 means re-running the fine-tune from the same pretrained checkpoint, not pretraining (C, pending Evan's confirmation).

## 3. Goals, non-goals, anti-goals

**Goals (Phase 1)**
1. An updater that trains any Hugging Face causal LM with per-block scheduled backward passes, an explicit staleness knob, and swappable update rules.
2. A pre-registered, statistically sound equivalence test against ordinary fine-tuning.
3. Evidence separating H1 / H2a / H2b (preregistration), and a test of H3 if H2 is observed.
4. Training telemetry logged as a by-product, in the format Phase 2 needs.

**Non-goals**
- Exact equivalence (E: later).
- Pretraining from scratch (E: post-training only).
- Multi-node training (E: 1 GPU, then one 8-GPU node).
- Any disguise objective inside the updater (E: decoupled first).
- Spoofing or tampering with telemetry readings (C).

**Anti-goals (failures even if the code "works")**
- An equivalence claim resting on low statistical power ("no significant difference" from 3 seeds).
- A Phase 1 result that can't transfer to Phase 2 because Phase 1 never exercised staleness.
- Savings reported as "fraction of blocks skipped" when the backward compute actually saved is much smaller (§5.2).
- Results not reproducible from a config hash + git SHA.

## 4. Constraints
- **Compute (E):** rented cloud GPUs. Develop on 1 GPU; main runs on one 8-GPU node. No facility-level metering.
- **Monitor assumed (E):** watcher C sees power, utilization, memory, interconnect/network. Phase 1 logs every channel (§8) but does not yet defend against the watcher.
- **Telemetry is honest (C):** the updater changes the real workload only.
- **Budget / weeks:** not yet stated; §7.5 estimates compute so this can be checked.

## 5. The math

### 5.1 Notation
- Parameters split into blocks θ = (θ₁, …, θ_B): one per transformer layer, plus an embedding block and an output-head block (tied weights → one block).
- gᵢ(θ; x) = ∇_{θᵢ} L(θ; x): block *i*'s true gradient on batch *x*.
- Synchronous reference update: θᵢ ← θᵢ − η·Pᵢ(gᵢ), Pᵢ = block *i*'s Adam preconditioning.
- Schedule mask mₜ ∈ {0,1}^B: mₜ,ᵢ = 1 means block *i* gets a true backward pass at step *t*.
- Staleness *s*: a true gradient computed at step *t* is applied at step *t+s*.

### 5.2 Cost structure (why "fraction scheduled" is not the cost)
A backward pass computes, per layer it traverses: input gradients (∂L/∂h) and weight gradients (∂L/∂θᵢ), each ≈ one forward pass. Let *b_min* be the lowest scheduled block.
- Blocks **below** *b_min*: full backward cost saved.
- Unscheduled blocks **above** *b_min*: the backward pass still traverses them to reach *b_min*, so only their *weight*-gradient cost is saved.

So reported savings must be measured in backward-FLOPs actually skipped, not block count. This also means a scheduler that favors scheduling only *low* blocks saves the most compute but has the worst gradient staleness for high blocks — a real tension the experiments must surface.

### 5.3 Update-rule ladder (E, formalized by C)
For an unscheduled block *i* at step *t*, choose ĝᵢ:
1. **Skip** — ĝᵢ = 0. Block is frozen this step (LISA / BAdam-style). Baseline.
2. **Stale + band** — ĝᵢ = last true gradient for *i*, applied only while an uncertainty band says it is safe. Band = conformal interval (adaptive variant, Gibbs & Candès 2021, because training drifts) around the block's recent true gradients; eigenstructure (Gur-Ari et al. 2018) gives an ellipsoidal, not spherical, band.
3. **Learned** — ĝᵢ = fᵢ(block activations, own update history, momentum), a synthetic-gradient module (Jaderberg et al. 2017; Czarnecki et al. 2017). pf chooses which blocks get true backward passes.

Each rung must beat the one below on **final-model quality per backward-FLOP skipped**.

### 5.4 pf, the prioritization function (E)
pf scores each block for getting a true backward pass this step, on two terms (E):
- **membership certainty** — how confident we are the block's current estimate is near its true gradient (low certainty → prioritize a true pass);
- **expected benefit** — how much a true pass would move the model toward where the synchronous update would have put it.

The second term lets an uncertain block jump the queue when a true gradient would help anyway. Phase 1 pf is **decoupled**: no disguise term (that is Phase 3).

### 5.5 H3, grounded (C)
First-order, the change in block *i*'s gradient across a step:

    Δgᵢ ≈ Hᵢᵢ·Δθᵢ + Σ_{j≠i} Hᵢⱼ·Δθⱼ + minibatch noise

Block *i* knows its own Δθᵢ; estimating Hᵢᵢ leaves a residual that estimates Σⱼ Hᵢⱼ·Δθⱼ — its neighbours' moves felt through the coupling curvature. H3 asks whether this residual survives the minibatch noise when averaged over steps. Tested per preregistration: a per-block predictor of the synchronous update, trained with vs. without the block's own history; H3 supported if history cuts held-out prediction MSE by **≥20% relative**, and that improvement exceeds its own across-seed standard deviation (C: 20% pre-fixed now, since H3 is pre-registered).

## 6. Architecture (build approach A, behind a swappable interface) (C)

Three parts, each replaceable:

- **Scheduler** → mask mₜ. Phase 1 schedulers: round-robin over blocks (BAdam-like), random-k (LISA-like), pf-driven. Phase 2 swaps in the noising scheduler.
- **UpdateRule** → ĝᵢ for unscheduled blocks: `Skip`, `Stale`, `Learned` (§5.3).
- **Executor** → runs the work. Phase 1 executor (A) runs everything inside one backward pass per step and *emulates* staleness via a ring buffer of recent weight snapshots. Phase 2 executor (B) runs block backward passes as separate, time-separated jobs.

The scheduler, update rules, staleness knob, and all equivalence tests are written against the interface, so swapping the executor in Phase 2 leaves them untouched.

**Implementation (A):** PyTorch + Hugging Face. Per-step, enable `requires_grad` only on scheduled blocks; truncate the backward graph below *b_min* (hooks / `torch.autograd.grad` on a cut set). Per-block optimizer so unscheduled blocks hold no Adam state (gives the inference-like memory profile Phase 2 wants). Staleness emulated by computing a scheduled block's gradient against a snapshot from *s* steps earlier.

**Repo layout (C)**
```
src/cpf/
  blocks.py        # block partition of an HF model
  scheduler.py     # Scheduler interface + round_robin, random_k, pf
  update_rules.py  # Skip, Stale(+band), Learned
  executor.py      # ExecutorA (Phase 1); ExecutorB stub
  staleness.py     # weight-snapshot ring buffer
  trainer.py       # wires scheduler+rule+executor into a train loop
  telemetry/       # NVML sampler, trace schema
  eval/            # TOST, counterfactual-update, CKA, KL
configs/           # one YAML per run; hashed into run id
experiments/       # pre-reg'd run matrices
```

## 7. Equivalence test (E: "use your proposed test")

### 7.1 Metrics, with one primary (C)
- **Primary (confirmatory):** held-out loss on the fine-tune's validation split. The equivalence verdict is decided on this one endpoint, so the headline claim is unambiguous.
- **Secondary (supporting, all reported):** 2–3 benchmark scores (e.g. a reasoning + a knowledge benchmark), and KL between baseline and treatment output distributions on a fixed prompt set (a functional guardrail). Secondary endpoints are reported with Holm–Bonferroni correction across them. A secondary failure does not by itself fail the run; it is flagged for investigation and reported alongside the primary verdict. Rationale: multiple co-primary endpoints with TOST inflate the false-equivalence rate and create ambiguous verdicts (loss passes, one benchmark fails). One primary avoids that; the secondaries catch a model that matches on loss but behaves differently.

### 7.2 Test
**TOST** (two one-sided tests) for equivalence on the primary endpoint. "No significant difference" is *not* used as evidence of sameness.

### 7.3 Margin δ
δ = the seed-to-seed spread of ordinary fine-tunes on the primary endpoint, measured on a **separate pilot set** of baseline seeds (C: separate, to avoid circularity). "Equivalent" = "no further from baseline than baseline is from itself."

### 7.4 Weight-space measurements (C, to separate H1 / H2a / H2b)
Model-level TOST can't tell H1 (same weights) from H2a (different weights, same model). At checkpoints, from identical weights θ, compute both the decomposed update and the synchronous update **at the staleness s under test** (s=0 recovers the pure decomposition); record per-block cosine and norm ratio. Noise floor = cosine between two synchronous updates from θ on different minibatches.

**"Structured by block," operationalized (C).** H1 = all per-block deviations (1 − cosine) lie within the noise floor. H2a = the model-level TOST passes **and** the deviations exceed the noise floor in a way that depends on block identity — tested by regressing per-block deviation on block depth and by a one-way test across blocks; H2a requires that dependence to be statistically significant (not iid scatter). H2b = model-level TOST fails. Also logged: trajectory drift vs. a seed-matched reference, and per-layer CKA between final models vs. baseline seed-to-seed CKA.

### 7.5 Statistical power and seed count (C)
Seed count is **derived, not fixed at 3.** From the pilot's measured primary-endpoint variance, choose the treatment seed count *n* to give **≥80% power** for the TOST, assuming a true effect of 0.25·δ against margin δ. The `~3` figure below is a placeholder; the real *n* comes from this analysis and is likely larger. This directly answers the §3 anti-goal against underpowered equivalence claims.

### 7.6 Run matrix + compute estimate (C)
Axes: **update-rule rung × schedule × staleness s × seed.** Staleness is an explicit swept axis (§4 anti-goal), default sweep s ∈ {0, 1, 2, 4}; the breadth of this sweep is the main budget lever (see open question for Evan).
- Dev model: ~160M (minutes per run), used to debug the full matrix cheaply.
- Real model: ~1B open-weights, full fine-tune, 1 GPU.
- Baseline pilot: ~5 seeds (sets δ and the power analysis).
- Per (rung × schedule × s) cell: *n* seeds from §7.5.
- A fine-tune-scale SFT run on 1B is hours, not days. Total = cells × *n*; sized once budget and sweep breadth are fixed.

## 8. Telemetry logging (Phase 2 prep) (C)
Every run logs, on a common timebase, per GPU: power (NVML, note the averaging window), utilization, memory used, SM clocks, and — on the 8-GPU node — NVLink counters and host network counters. Schema fixed now so Phase 2 needs no re-runs. Sampling at the finest NVML allows, downsampled copies kept for coarser *r*.

## 9. Phase 2/3 note (parked, for context only)
"Information-theoretically identical" is not experimentally provable; the operational claim is **bounded indistinguishability**: the strongest detectors we build (classifier two-sample test + MMD) can't beat chance at resolution *r*, down to a detectable-difference floor ε, with sample size set for that ε. Emulator worked up in three stages (analytic load×clock+lag → SINDy → FNO), stopping when residual is small enough. Most watcher-C channels follow near-deterministically from the schedule; power is the one channel with real dynamics worth a learned emulator.

## 10. Open items for the builder
- Exact base models (dev ~160M, real ~1B) and the SFT dataset.
- Benchmark choices for §7.1.
- Block granularity default: per-layer (C) vs. finer.
- Whether tied embedding/head stays one block.

## 12-P. Pivotal issues to revisit (E flagged; not blocking the stand-up)

Decisions taken now to get moving, but held with low confidence and worth re-pondering before they harden:

- **P1. Frontier map vs. fixed headline target (E, low confidence).** We chose the frontier map (§2 exit test) so the sprint yields a result wherever equivalence breaks. Revisit once we've seen a real curve: if it's sharp and clean, a fixed headline target may tell a stronger story; if it's noisy, the frontier stays the right framing.
- **P2. Cost of the exact last stretch (E, from ideation notes).** Hypothesis that getting the final few % of an update exactly right is disproportionately expensive, which is what motivates a learned predictor doing an "okay" job on the tail. Under the parameter-block split (§5.2), early analysis suggests cost grows roughly linearly with depth rather than exploding — but this is unverified and pivotal to whether rung 3 (learned) is worth it. Measure cost-to-exact vs. fraction-completed directly once the updater runs.

## 11b. Budget and smoke-test gate (E, hard constraint)

**Total project budget: ~$500.** Runway: §7.6 says ~1–2 GPU-weeks, but $500 is the binding ceiling. At spot datacenter-GPU prices this is roughly 250–500 GPU-hours, so the matrix must be sized against dollars, not just time. A live cost ledger (GPU-hours × rate, running total) is part of the harness; a run that would cross the ceiling stops and asks.

**No large run proceeds until smoke tests confirm the signal is observable (E).** "Damn sure before we scale." Gate, in order; each stage must pass before spending on the next:

1. **Pipeline smoke (dev ~160M, minutes, ~$0).** The decomposed updater trains, the staleness ring buffer works, and the whole equivalence pipeline (TOST, counterfactual-cosine, CKA, KL) runs end-to-end on toy data.
2. **Signal-resolution smoke (dev ~160M).** Deliberately drive the updater to *both* extremes — schedule-all/s=0 (should read equivalent) and an aggressive skip/high-s setting known to damage the model (should read non-equivalent). The measurements **must separate these two**. If the pilot δ is so wide that even a visibly broken model passes TOST, the test has no resolution and the design is revised before any 1B spend.
3. **Pilot δ + power (dev, then a minimal 1B pilot).** Set δ and the per-cell seed count (§7.5). Project the full 1B matrix cost. If it exceeds budget, cut sweep breadth (fewer s values / fewer rungs) before cutting seeds — never trade away statistical power (§3 anti-goal).
4. **Only then: the 1B matrix,** cheapest-information-first, stopping at the budget ceiling.

This gate is why the dev model is first-class, not a convenience: it is where we earn the right to spend.

## 11. What's left to the builder
Choice of HF model + dataset within §10; conformal-band implementation details; synthetic-gradient module architecture; exact pf weighting of its two terms (to be tuned, not fixed here); logging/plot tooling.
