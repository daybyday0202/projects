# Experiment Rubric v0

This file is blind-safe. It may be read by `experiment-score-blind`.

Keep this file generic. Do not put concrete experiment names, actual outcomes, advisor feedback, reviewer feedback, or post-hoc failure evidence here. Put those in `.experiment-calibration/experiment_memo.md`.

## Scoring scale

Each dimension is scored 0-5.

- 0: absent or actively harmful
- 1: very weak
- 2: weak but present
- 3: adequate
- 4: strong
- 5: unusually strong

## v0 dimensions

### scientific_value

Does this experiment test a question that matters for the research direction?

High score:

- tests a real uncertainty
- result would change future work
- not just a cosmetic metric improvement

### falsifiability

Can the hypothesis clearly be wrong?

High score:

- has a concrete expected outcome
- has a clear failure threshold
- avoids unfalsifiable explanations

### measurability

Can the result be observed cleanly?

High score:

- measurement is defined before running
- signal is separable from noise
- success and failure are distinguishable

### feasibility

Can this be executed with available resources?

High score:

- method is practical
- dependencies are known
- time/cost is acceptable

### mechanistic_clarity

Is there a plausible mechanism explaining why the result should happen?

High score:

- causal pathway is explicit
- alternatives are considered
- the hypothesis is more than correlation hunting

### expected_signal_strength

If the hypothesis is true, how visible should the signal be?

High score:

- expected effect is large enough to observe
- noise sources are bounded
- weak negative results would still be interpretable

### execution_cost

Does the learning justify the cost?

High score means low cost relative to learning value.

### decision_value

Will the result change what you do next?

High score:

- clear follow-up if success
- clear stop/pivot if failure
- decision rule is actionable

## Composite

Default v0 composite is the unweighted average of all dimensions.

If a later rubric changes weights, keep the formula generic and put the evidence for the change in `.experiment-calibration/experiment_memo.md`.
