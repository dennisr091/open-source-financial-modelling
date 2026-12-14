---
name: Bug report
about: Something is broken or produces wrong results
title: "[bug] "
labels: ["bug"]
---

> **Sandbox escape or validator bypass?** Do NOT file it here. Use private vulnerability
> reporting instead (see SECURITY.md).

## What happened

## What you expected

## Reproduction

```bash
# minimal commands, ideally on synthetic data (configs/universe.yaml source.kind: synthetic)
```

## Does it affect evaluation integrity?

- [ ] Possible look-ahead / leakage
- [ ] Wrong metrics or costs
- [ ] Gate passes something it should reject (or vice versa)
- [ ] None of the above

## Environment

- quant-loop version / commit:
- OS:
- Python:
- `uv --version`:
- Sandbox engine (podman/docker + version):

## Logs / traceback

```text
```
