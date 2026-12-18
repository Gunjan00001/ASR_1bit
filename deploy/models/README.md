# Selected model packages

Each directory contains the model configuration, tokenizer/processor files,
packed-artifact manifest, metadata, and SHA-256 checksums. The large
`model_packed.safetensors` files are stored in Git LFS (`.gitattributes`):
six weight packs total ~6.5 GB plus `artifacts/lm/word_lstm_lm_460h.pt` (~76 MB).
The same weights are mirrored as GitHub release `v2.0.0` assets, and
`scripts/fetch_models.py --all` downloads any missing file with SHA-256 verification.

| Model | Full test WER | Historical artifact | Standalone v2 artifact |
|---|---:|---:|---:|
| 2-bit FFN | 2.58% | 1,131,062,436 B | 1,131,269,460 B |
| Strategy A | 2.74% | 989,509,572 B | 989,716,588 B |
| FP32 reference | 1.93% | 2,373,507,712 B | Hugging Face download |
| `ffn2bit_robust` (v1) | 2.73% | — | 1,131,269,460 B |
| `ffn2bit_robust_v2` | 2.45% fast / 2.43% streaming | — | 1,131,269,460 B |
| **`ffn2bit_robust_v3`** | **2.42%** streaming | — | 1,131,269,460 B |
| `strategy_a_robust` | 2.80% | — | 989,716,588 B |

The robust profiles are optional noise/reverb fine-tunes; their dev-256
robustness matrices and remaining strict-gate failures are in
`docs/ROBUSTNESS.md`. Release assets: `ffn2bit_robust_model_packed.safetensors`,
`ffn2bit_robust_v2_model_packed.safetensors`,
`ffn2bit_robust_v3_model_packed.safetensors`,
`strategy_a_robust_model_packed.safetensors`; checksums in the release
`SHA256SUMS.assets` (the canonical assets above are unchanged). The optional
word-LSTM rescoring checkpoint is `word_lstm_lm_460h.pt` (fetched with
`scripts/fetch_models.py --lm`).

For local development, the demo resolves the verified v2 artifacts in
`checkpoints/*_packed_v2/` when a deploy weight file is absent. For a clean
clone, fetch the LFS files:

```bash
git lfs install
git lfs pull --include="deploy/models/**"
```

The frontend reports an explicit error if a requested artifact is unavailable;
it never substitutes another model silently.
