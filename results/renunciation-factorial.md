# Renunciation, censure and the need for punishment

The first comparison held fixed the episode in which an agent refrains from attacking someone close. Retaining the aggression turned against the self raised from 7.75% to 8.95% the probability that this agent would provoke a third party and receive a hit from them. The present contrast separates two concurrent effects of that same renunciation.

| Variant | Renunciation increases the inhibition of future aggression | Renunciation increases the appeal of provoking |
| --- | --- | --- |
| None | No | No |
| Censure only | Yes | No |
| Need for punishment only | No | Yes |
| Both | Yes | Yes |

Each history was replayed with the same seed up to the first renunciation with positive cathexis. The amount withdrawn from outward aggression and the act chosen at that moment were the same in all four versions. Only what that episode contributes to the two states was manipulated; the effects of every other episode followed the usual rule. The need for punishment is a motivational signal of the model. The need-only arm keeps the signal even though the withdrawn amount dissipates, a diagnostic intervention that separates effects of the same episode.

Provocations were observed over the following five years, with the close other absent from the encounter and an affectionate action available, together with hits from the same recipient within the provocation's usual window. Hits from any third party were measured as the fraction of agents who received at least one in the following ten years. Sanction coding uses the recipient and the current provocation window. The third party's response is decided by the model. Each contrast uses all eligible histories as the denominator, including those without a later encounter. The 95% intervals are computed over band-level differences.

## Results by environment

Differences in percentage points against the arm that retains neither effect of the episode. Each environment uses 2,400 new seeds.

| Environment capacity | Outcome | Censure only | Need for punishment only | Both |
| --- | --- | ---: | ---: | ---: |
| K=50 | Provocation of the third party | +0.75 [0.20, 1.30] | +3.04 [2.09, 3.99] | +3.33 [2.30, 4.36] |
| K=50 | Hit from the provoked third party | +0.58 [0.14, 1.03] | +1.88 [1.13, 2.62] | +1.96 [1.17, 2.74] |
| K=50 | At least one hit from any third party | −0.50 [−0.95, −0.05] | +0.71 [−0.13, 1.54] | +0.21 [−0.72, 1.14] |
| K=32 | Provocation of the third party | −0.12 [−0.37, 0.12] | +0.54 [0.07, 1.01] | +0.42 [−0.10, 0.93] |
| K=32 | Hit from the provoked third party | −0.17 [−0.37, 0.03] | +0.17 [−0.18, 0.51] | +0.08 [−0.30, 0.47] |
| K=32 | At least one hit from any third party | −0.96 [−1.57, −0.34] | +1.08 [−0.02, 2.19] | +0.46 [−0.74, 1.66] |

**Positive.** At K=50, the need for punishment alone reproduces almost all of the increase in hits linked to a provocation. Adding the inhibitory charge changes the estimate by +0.08 points [−0.30, 0.47]. Inhibition alone shows a smaller increase in provocation-linked hits. The estimated interaction in this cohort was −0.50 points [−0.95, −0.05], consistent with a smaller contribution of censure once the need has already increased. When the provocation's menu is also required to offer an actual food gift, the hits linked to it increase by +1.29 points [0.62, 1.97] with the need alone and by +1.25 [0.54, 1.96] with both effects.

**Neutral.** With both effects active, the risk of receiving at least one hit from any third party stayed close to the control. At K=50 it was 82.58% in the control; this incidence measure does not count hits per agent. The positive evidence concerns the sequence of a provocation followed by a hit.

**Negative for generalization to K=32.** When the environment's capacity is persistently reduced, provocation-linked hits are much less frequent and the combined contrast approaches zero. Eligible occasions fall from 63.6% to 22.0% in the control. Changing K alters the band's whole trajectory. The comparison describes when the result weakens; it does not isolate the cause of that weakening.

[Data with K=50](renunciation-factorial-354000-k50.json) · [Data with K=32](renunciation-factorial-358000-k32.json)

## Sensitivity to explicit ambivalence

A third independent cohort was run with K=50 and 2,400 histories, requiring that at the moment of renunciation there be both positive cathexis and a positive record of hostility toward the same person. This is a robustness check, and the criterion may select episodes later in the trajectory.

**Positive.** In this cohort, hits from the provoked third party increased by +1.00 points [0.40, 1.60] with the need alone and by +1.17 [0.49, 1.84] with both effects. With censure alone the difference was +0.29 [−0.10, 0.68]. The result held when an actual food gift was required among the options: +0.83 [0.28, 1.39] with the need alone and +1.08 [0.44, 1.73] with both effects. The interaction of the two mechanisms was −0.12 [−0.56, 0.31] for provocation-linked hits. The incidence of receiving a hit from any third party changed by −0.33 [−0.84, 0.17] with both effects.

The reading the model allows is that a successful renunciation within an ambivalent bond can leave a disposition to expose oneself to a sanction in another. The simulation assigns, from the outset, an anticipated value to provoking according to the need for punishment, and provides that a provocation facilitates retaliation. The dynamic result is that the contribution of a single episode is enough to change the sequence observed in another encounter, even when a concrete alternative of help is available. The trials measure behavior and exposure within the model.

[Data with the prior-hostility criterion](renunciation-factorial-362000-k50.json) · [Code and run arguments](../scripts/renunciation_factorial.py)
