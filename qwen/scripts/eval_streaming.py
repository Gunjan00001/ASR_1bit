"""Streaming (320 ms) evaluation of a quantized checkpoint — Stage 1 primary metric.

Loads a QAT checkpoint, runs the portable ``ChunkedStreamer`` at a given chunk
size on a fixed LibriSpeech sample, and reports WER + RTF for the fp16 readout
(alpha=0) and the quantized readout (alpha=1). The fp16 streaming numbers are
measured on the *same* utterances so the ``+X`` comparison is exact.

Note: Qwen3-ASR streaming is vLLM-only for the official backend, and vLLM cannot
serve BitLinear models; the portable transformers streamer re-feeds accumulated
audio per chunk (O(n^2) re-feed), so this evaluation is deliberately subsampled
(per the Stage 0 feasibility policy).

Run on a CUDA host:  python scripts/eval_streaming.py --checkpoint <ckpt> ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from run_stage1_qat import load_checkpoint, patch_outer_forward

from asr1bit.bitlinear import materialize_effective_weights
from asr1bit.data.load import iter_librispeech
from asr1bit.eval.wer import corpus_cer, corpus_wer
from asr1bit.packed.qwen_model import load_packed_model
from asr1bit.ptq.inference import load_ptq_plan, replace_ptq_layers
from asr1bit.qwen import backends
from asr1bit.qwen.stream import LSPState
from asr1bit.replace import apply_layer_policy, apply_mixed_precision
from asr1bit.train.qat import set_activation_quant, set_qat_alpha


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _latency_summary(values: list[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
        return ordered[index]

    return {
        "chunks": len(ordered),
        "first_sec": values[0],
        "mean_sec": sum(ordered) / len(ordered),
        "p50_sec": percentile(0.50),
        "p95_sec": percentile(0.95),
        "max_sec": ordered[-1],
        "total_sec": sum(ordered),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-ASR-0.6B")
    p.add_argument("--checkpoint", default=None,
                   help="QAT checkpoint to restore; omit to evaluate the pretrained model.")
    p.add_argument(
        "--packed-checkpoint", default=None,
        help="Base-3 packed checkpoint; loads fixed codes/scales and non-ternary state. "
             "Cannot be combined with --checkpoint, --fp16-layers-file, or --ptq-plan.",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--materialize-effective", type=int, default=0,
        help="Diagnostic B path: replace the original BitLinear shadow W with "
             "effective Q in memory before evaluation. Not a default behavior.",
    )
    p.add_argument("--policy", default="decoder_attn_ffn")
    p.add_argument(
        "--activation-quant", type=int, default=0,
        help="1 = enable per-token absmax INT8 activation quantization on every "
             "BitLinear layer (must match the checkpoint's training config).",
    )
    p.add_argument(
        "--fp16-layers-file", default=None,
        help="JSON list (or one-per-line text) of decoder projections kept at "
             "full precision; all other decoder projections are quantized. "
             "Must match the checkpoint's training configuration.",
    )
    p.add_argument("--bit-width", type=float, default=1.58)
    p.add_argument("--group-size", type=int, default=0,
                   help="0 = per-tensor; must match the checkpoint's training layout.")
    p.add_argument(
        "--ptq-plan", default=None,
        help="Fixed-code PTQ allocation_plans.json. This path replaces decoder "
             "linears with PTQLinear and uses stored codes/scales; it does not "
             "load a QAT checkpoint or re-quantize per forward.",
    )
    p.add_argument("--ptq-target-bits", type=float, default=2.5,
                   help="Target average bits from the PTQ plan.")
    p.add_argument(
        "--ptq-granularity", choices=("per_tensor", "per_channel", "per_group"),
        default="per_channel",
    )
    p.add_argument("--ptq-group-size", type=int, default=0,
                   help="0 = not grouped; required for --ptq-granularity per_group.")
    p.add_argument("--chunk-ms", type=int, default=320)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--config", default="clean", choices=["clean", "other"],
                   help="LibriSpeech config: clean (default) or other (WP3 clean/other pair).")
    p.add_argument("--split", default="test",
                   help="LibriSpeech split: test (default) or validation (dev-only tuning).")
    p.add_argument("--sample-seed", type=int, default=0,
                   help="Deterministic sample seed for the fixed subset.")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--conditions", default="fp16,quantized",
                   help="Comma-separated subset of {fp16,quantized}.")
    p.add_argument("--unfixed-token-num", type=int, default=5,
                   help="Tokens rolled back for the prefix continuation. Large values (e.g. "
                        "9999) disable the prefix — required for QAT models, which were never "
                        "trained to continue partial text (see docs/ACTIVITY_LOG.md).")
    p.add_argument("--repetition-penalty", type=float, default=None,
                   help="generate() repetition penalty (breaks streaming repetition loops).")
    p.add_argument("--no-repeat-ngram", type=int, default=None,
                   help="generate() no_repeat_ngram_size (breaks streaming repetition loops).")
    p.add_argument("--lsp-margin-words", type=int, default=None,
                   help="Enable Longest-Stable-Prefix emission holding back this many words "
                        "(Stage 4 / T4.4). The final text is unchanged; the report adds the "
                        "append-only commit latency and revision count.")
    p.add_argument("--lsp-truncate-loops", type=int, default=0,
                   help="1 = LSP stop policy: cut a trailing repetition loop at emission "
                        "(measured: corpus WER 278 -> 144 on the 2026-10-12 checkpoints). "
                        "Implies the LSP state; pass --lsp-margin-words for a margin too.")
    p.add_argument("--lsp-diverse-loop", action="store_true",
                   help="Enable the diversity-based noisy-loop emission guard. "
                        "Independent of the exact-period LSP truncation; does not "
                        "change model weights or decoding.")
    p.add_argument("--decode-guard", default="none",
                   choices=("none", "approx", "eos", "state", "combined"),
                   help="Optional decode-chunk guard; truncates pathological "
                        "continuations without changing logits or weights.")
    p.add_argument("--exclude-manifest", type=Path, default=None,
                   help="JSON manifest of utterance IDs to exclude from the "
                        "sample (used to keep held-out sets disjoint).")
    p.add_argument("--out", default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    fp16_layers = None
    ptq_plan = None
    packed_manifest = None
    packed_load_report = None
    if args.packed_checkpoint:
        if args.checkpoint or args.fp16_layers_file or args.ptq_plan:
            raise ValueError(
                "--packed-checkpoint cannot be combined with --checkpoint, "
                "--fp16-layers-file, or --ptq-plan"
            )
        if args.materialize_effective:
            raise ValueError("--materialize-effective is for the original/checkpoint path only")
        wrapper, packed_load_report, packed_manifest = load_packed_model(
            args.packed_checkpoint,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )
        model = wrapper.model
        patch_outer_forward(model)
        policy = "packed"
        step = None
        print(
            f"packed model loaded: {packed_load_report.quantized_layers} ternary layers, "
            f"{packed_load_report.nonternary_entries} non-ternary entries",
            flush=True,
        )
    else:
        wrapper = backends.load_model(
            args.model, backend="transformers", dtype=torch.float32, device=args.device,
            max_new_tokens=args.max_new_tokens,
        )
        model = wrapper.model
        patch_outer_forward(model)
        if args.materialize_effective and (args.ptq_plan or args.fp16_layers_file):
            raise ValueError(
                "--materialize-effective is a baseline/checkpoint diagnostic; "
                "do not combine it with PTQ or fp16-layer paths"
            )
        if args.ptq_plan:
            if args.checkpoint or args.fp16_layers_file:
                raise ValueError("--ptq-plan cannot be combined with a QAT checkpoint or fp16 layer list")
            plan = load_ptq_plan(args.ptq_plan, args.ptq_target_bits)
            replaced = replace_ptq_layers(
                model,
                plan,
                granularity=args.ptq_granularity,
                group_size=args.ptq_group_size or None,
            )
            print(f"PTQ: replaced {replaced} decoder projections with fixed-code PTQLinear", flush=True)
            ptq_plan = args.ptq_plan
            policy = "ptq"
            step = None
        else:
            if args.fp16_layers_file:
                path = Path(args.fp16_layers_file)
                if path.suffix == ".json":
                    fp16_layers = json.loads(path.read_text(encoding="utf-8"))
                else:
                    fp16_layers = [
                        line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                if not fp16_layers:
                    raise ValueError(f"empty fp16 layer list: {path}")
                apply_mixed_precision(
                    model, set(fp16_layers), bit_width=args.bit_width,
                    group_size=args.group_size or None, learnable_scale=True,
                )
            else:
                apply_layer_policy(model, args.policy, bit_width=args.bit_width,
                                   group_size=args.group_size or None, learnable_scale=True)
            policy = "mixed" if fp16_layers else args.policy
            if args.checkpoint:
                step = load_checkpoint(args.checkpoint, model)
                print(f"restored checkpoint step {step}", flush=True)
            else:
                step = None
                print("no checkpoint: evaluating the pretrained model", flush=True)
            if args.materialize_effective:
                materialized = materialize_effective_weights(model)
                print(
                    f"diagnostic B: materialized effective Q in {materialized} BitLinear modules",
                    flush=True,
                )
    model.to(args.device)
    if args.activation_quant:
        if args.ptq_plan:
            raise ValueError("--activation-quant applies to BitLinear checkpoints, not PTQ")
        quantized = set_activation_quant(model, True)
        print(f"activation quantization ON for {quantized} BitLinear layers", flush=True)

    exclude_ids: set[str] = set()
    if args.exclude_manifest is not None:
        excluded = json.loads(args.exclude_manifest.read_text(encoding="utf-8"))
        for config in excluded.get("configs", {}).values():
            exclude_ids.update(str(item) for item in config.get("ids", []))
        print(f"excluding {len(exclude_ids)} manifest IDs", flush=True)
    load_n = args.n + len(exclude_ids) + 64 if exclude_ids else args.n
    utterances = list(
        iter_librispeech(
            args.config, args.split, sample_n=load_n, sample_seed=args.sample_seed
        )
    )
    if exclude_ids:
        utterances = [utt for utt in utterances if utt.id not in exclude_ids][: args.n]
    if len(utterances) != args.n:
        raise SystemExit(f"wanted {args.n} utterances after exclusion, got {len(utterances)}")
    model.eval()
    packed_model_meta = (packed_manifest or {}).get("model", {})
    packed_source = (packed_manifest or {}).get("source", {})
    cuda_eval = str(args.device).startswith("cuda") and torch.cuda.is_available()
    results = {
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "checkpoint_file_bytes": (
            Path(args.checkpoint).stat().st_size if args.checkpoint else None
        ),
        "checkpoint_sha256": _sha256_file(args.checkpoint) if args.checkpoint else None,
        "packed_file_sha256": (
            _sha256_file(args.packed_checkpoint) if args.packed_checkpoint else None
        ),
        "step": step,
        "chunk_ms": args.chunk_ms,
        "config": args.config,
        "split": args.split,
        "sample_seed": args.sample_seed,
        "n": len(utterances),
        "unfixed_token_num": args.unfixed_token_num,
        "device": args.device,
        "policy": policy,
        "activation_quant": bool(args.activation_quant),
        "max_new_tokens": args.max_new_tokens,
        "materialize_effective": bool(args.materialize_effective),
        "streaming_backend": "transformers/portable ChunkedStreamer",
        "evaluation_scope": (
            f"fixed {len(utterances)}-utterance {args.split} subset; "
            "not full LibriSpeech"
        ),
        "utterance_ids": [utt.id for utt in utterances],
        "utterance_durations": [utt.duration for utt in utterances],
        "bit_width": (
            packed_model_meta.get("bit_width")
            if packed_manifest
            else args.ptq_target_bits
            if ptq_plan
            else args.bit_width
        ),
        "group_size": (
            packed_model_meta.get("group_size")
            if packed_manifest
            else (args.ptq_group_size or None)
            if ptq_plan
            else (args.group_size or None)
        ),
        "fp16_layers": fp16_layers,
        "ptq_plan": ptq_plan,
        "ptq_target_bits": args.ptq_target_bits if ptq_plan else None,
        "ptq_granularity": args.ptq_granularity if ptq_plan else None,
        "packed_checkpoint": str(args.packed_checkpoint) if args.packed_checkpoint else None,
        "packed_file_bytes": (
            Path(args.packed_checkpoint).stat().st_size if args.packed_checkpoint else None
        ),
        "packed_source_checkpoint": packed_source.get("checkpoint"),
        "packed_source_checkpoint_sha256": packed_source.get("checkpoint_sha256"),
        "packed_load_report": (
            packed_load_report.as_dict() if packed_load_report is not None else None
        ),
        "packed_manifest": (
            {
                "format": packed_manifest.get("format"),
                "model": packed_model_meta,
                "source": packed_source,
                "totals": packed_manifest.get("totals"),
            }
            if packed_manifest
            else None
        ),
        "conditions": {},
    }
    wanted = (
        {"quantized"}
        if (ptq_plan or args.packed_checkpoint)
        else {name.strip() for name in args.conditions.split(",") if name.strip()}
    )
    generate_kwargs: dict = {}
    if args.repetition_penalty:
        generate_kwargs["repetition_penalty"] = args.repetition_penalty
    if args.no_repeat_ngram:
        generate_kwargs["no_repeat_ngram_size"] = args.no_repeat_ngram
    results["generate_kwargs"] = generate_kwargs
    with torch.no_grad():
        for alpha, name in ((0.0, "fp16"), (1.0, "quantized")):
            if name not in wanted:
                continue
            set_qat_alpha(model, alpha)
            if cuda_eval:
                torch.cuda.reset_peak_memory_stats()
            refs, hyps = [], []
            raw_hyps: list[str] = []
            total_decode = 0.0
            total_audio = 0.0
            started = time.perf_counter()
            chunk_decode_sec: list[float] = []
            all_guard_events: list[dict[str, Any]] = []
            lsp_revisions = 0
            lsp_truncations = 0
            lsp_diverse_truncations = 0
            lsp_progress: dict[float, list[float]] = {}
            lsp_enabled = (
                args.lsp_margin_words is not None
                or bool(args.lsp_truncate_loops)
                or bool(args.lsp_diverse_loop)
            )
            for utt in utterances:
                lsp_state = (
                    LSPState(
                        margin_words=args.lsp_margin_words or 0,
                        truncate_loops=bool(args.lsp_truncate_loops),
                        diverse_loop_guard=bool(args.lsp_diverse_loop),
                    )
                    if lsp_enabled
                    else None
                )
                guard_events: list[dict[str, Any]] = []
                trace = backends.stream_transcribe_portable(
                    wrapper, utt.audio,
                    chunk_size_sec=args.chunk_ms / 1000.0,
                    step_sec=args.chunk_ms / 1000.0,
                    unfixed_token_num=args.unfixed_token_num,
                    generate_kwargs=generate_kwargs or None,
                    lsp=lsp_state,
                    guard=None if args.decode_guard == "none" else args.decode_guard,
                    guard_events=guard_events,
                )
                refs.append(utt.text)
                hyps.append(trace.text)
                total_decode += trace.total_decode_sec
                total_audio += trace.audio_sec
                chunk_decode_sec.extend(trace.decode_sec)
                all_guard_events.extend(guard_events)
                if lsp_state is not None:
                    lsp_revisions += trace.revisions
                    lsp_truncations += lsp_state.loop_truncations
                    lsp_diverse_truncations += lsp_state.diverse_loop_truncations
                    raw_hyps.append(trace.chunks[-1] if trace.chunks else trace.text)
                    for fraction in (0.5, 0.8):
                        cutoff = fraction * trace.audio_sec
                        committed = 0
                        for audio_sec, committed_len in trace.commits:
                            if audio_sec <= cutoff:
                                committed = committed_len
                        denominator = max(1, len(trace.text))
                        lsp_progress.setdefault(fraction, []).append(committed / denominator)
            wer = corpus_wer(refs, hyps)
            cer = corpus_cer(refs, hyps)
            wall = time.perf_counter() - started
            results["conditions"][name] = {
                "alpha": alpha,
                "wer": wer,
                "cer": cer,
                "rtf_decode": total_decode / total_audio if total_audio else None,
                "wall_sec": wall,
                "hypotheses": hyps,
                "references": refs,
                "peak_cuda_allocated_bytes": (
                    torch.cuda.max_memory_allocated() if cuda_eval else None
                ),
                "peak_cuda_reserved_bytes": (
                    torch.cuda.max_memory_reserved() if cuda_eval else None
                ),
                "chunk_latency": _latency_summary(chunk_decode_sec),
                "decode_guard": args.decode_guard,
                "guard": {
                    "events": len(all_guard_events),
                    "cut_tokens": sum(int(event.get("cut_tokens", 0)) for event in all_guard_events),
                    "reasons": {
                        reason: sum(1 for event in all_guard_events if event.get("reason") == reason)
                        for reason in sorted({event.get("reason") for event in all_guard_events})
                    },
                },
            }
            if lsp_enabled:
                results["conditions"][name]["lsp"] = {
                    "margin_words": args.lsp_margin_words,
                    "truncate_loops": bool(args.lsp_truncate_loops),
                    "diverse_loop_guard": bool(args.lsp_diverse_loop),
                    "revisions": lsp_revisions,
                    "loop_truncations": lsp_truncations,
                    "diverse_loop_truncations": lsp_diverse_truncations,
                    "wer_raw": corpus_wer(refs, raw_hyps) if raw_hyps else None,
                    "committed_frac": {
                        str(fraction): sum(values) / len(values)
                        for fraction, values in sorted(lsp_progress.items())
                    },
                }
            print(
                f"--- {name} (alpha={alpha}) chunk {args.chunk_ms} ms: "
                f"WER {wer:.2f} | CER {cer:.2f} | RTF {total_decode / total_audio:.3f} | "
                f"wall {wall:.0f}s",
                flush=True,
            )
            if lsp_enabled:
                lsp_report = results["conditions"][name]["lsp"]
                raw = lsp_report["wer_raw"]
                print(
                    f"    LSP(margin={args.lsp_margin_words}, truncate_loops={lsp_report['truncate_loops']}): "
                    f"revisions {lsp_report['revisions']} | loop truncations {lsp_report['loop_truncations']} | "
                    + (f"raw WER {raw:.2f} -> policy {wer:.2f} | " if raw is not None else "")
                    + " | ".join(
                        f"committed@{fraction}: {value * 100:.1f}%"
                        for fraction, value in lsp_report["committed_frac"].items()
                    ),
                    flush=True,
                )
            for ref, hyp in list(zip(refs, hyps))[:3]:
                print(f"  ref: {ref[:70]}", flush=True)
                print(f"  hyp: {hyp[:70]}", flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
