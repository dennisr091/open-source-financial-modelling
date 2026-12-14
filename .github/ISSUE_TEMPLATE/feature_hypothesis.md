---
name: Feature hypothesis
about: Propose a new predictive feature or model with an economic rationale
title: "[hypothesis] "
labels: ["hypothesis"]
---

> Research only. Do not post live P&L or investment recommendations.

## Hypothesis

<!-- One or two sentences: what predicts what, and why? -->

## Economic / behavioural rationale

<!-- Why should this persist out of sample? Risk premium, friction, behavioural bias...? -->

## Definition

- Inputs (columns from the standard schema): <!-- e.g. close, volume -->
- Max lookback (trading days):
- Formula / pseudo-code:

```python
# trailing-only; no negative shifts, no full-sample statistics
```

## Point-in-time check

- [ ] Uses only data with `known_at <= date`
- [ ] No negative `.shift()`, no centred rolling windows, no full-sample normalisation
- [ ] Expected to pass the future-perturbation canary test

## Expected behaviour

<!-- Sign of IC, expected decay, regimes where it should fail, expected turnover. -->

## Related literature / prior art

<!-- Links, if any. -->
