# Base-3 final validation report

**Date:** 2026-11-01  
**Machine-readable record:** `artifacts/stage1/base3_final_validation.json`  
**Overall:** **PASS** for the canonical tensor/format validation. Accuracy and
streaming results are separate completed-job records.

## 1. Frozen hashes

| object | expected | observed | result |
|---|---|---|---|
| source checkpoint | `0728fe2e…b1e345` | `0728fe2e…b1e345` | PASS |
| canonical artifact | `f212ee4b…c85cce4bb` | `f212ee4b…c85cce4bb` | PASS |
| pre-canonical artifact | `6e4e1c2f…f1d1ef5` | `6e4e1c2f…f1d1ef5` | PASS |

The source checkpoint and the pre-canonical artifact were not modified.

## 2. Canonical code and weight parity

| check | result |
|---|---|
| canonical vs packed codes | 0 / 1,409,286,144 |
| B vs C effective weights | 0 differences |
| max effective-weight error | 0.0 |
| ternary layers | 196 / 196 |
| non-ternary tensors | 512 / 512 |
| ternary code mismatch layers | 0 |
| max non-ternary error | 0.0 |
| tied aliases | 1 pair preserved |
| exact ±0.5 ties | 34, explicit ties-to-even |

## 3. Problematic index

`thinker.model.layers.2.self_attn.q_proj[656,300]`:

| field | value |
|---|---|
| weight | `-0.011211405508220196` |
| log_scale | `-3.7976765632629395` |
| canonical gamma | `0.022422809153795242` |
| canonical FP64 ratio | `-0.5000000415346074` |
| canonical code | **-1** |
| canonical effective weight | `-0.022422809153795242` |

## 4. Loader

| component | seconds |
|---|---:|
| manifest open/validate | 0.011 |
| ternary decode | 5.26 |
| non-ternary decode | 3.03 |
| total one-time | 8.30 |

The table decoder is byte-exact; packing tests pass.

## 5. Tests and lint

```
pytest -q: 484 passed, 2 skipped
ruff check .: clean
git diff --check: clean
```

The two skips are environment-dependent; one is the CUDA canonical test, which
runs on the GPU node.

## 6. Accuracy and inference

Tensor parity is complete. WER/CER, runtime, memory, and streaming rows are
reported only after their GPU jobs complete in
`docs/base3_accuracy_analysis.md` and `docs/base3_inference_performance.md`.
No WER is claimed by this validation report.

## 7. Reproduce

```bash
PYTHONPATH=src python scripts/build_base3_final_validation.py
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python -m ruff check .
```
