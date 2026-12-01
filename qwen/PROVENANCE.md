# Provenance

This subtree is the Qwen3-ASR Base-3 streaming research project, migrated from
`github.com/Gunjan00001/ASR-1-bit-qwen-R2T2-approach` at commit
`c0cbc33` (branch `quant-methods`), 2026-12-01.

- It is self-contained: `qwen/src`, `qwen/scripts`, `qwen/tests`, `qwen/docs`,
  `qwen/artifacts` are the Qwen project's own tree.
- Large evidence (3.33 GB of `*.a3p`, hook tensors, raw traces) is intentionally
  not in git; SHA-256 hashes are in
  `qwen/artifacts/stage1/EXCLUDED_LARGE_FILES.json`.
- The wav2vec2 one-bit project at the repository root is unaffected.
