"""Deterministic offline-vs-streaming diagnostic harness.

The harness runs the actual StatefulStreamingSession and captures the model's
feature extractor, positional convolution, every Conformer layer, attention,
convolution module, encoder output, and CTC logits. It also runs two controls:

* globally normalized streaming: same bounded windows, but the offline
  whole-utterance normalization is applied before windowing;
* globally extracted features: exact offline feature frames are fed to the
  bounded Conformer encoder.

This separates audio preprocessing from missing context. It is dev-only.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import platform
import statistics
import time
from pathlib import Path

import jiwer
import numpy as np
import torch

from onebit_asr.data.dataset import load_dev_subset
from onebit_asr.data.text import normalize_text
from onebit_asr.serving.incremental_ctc import IncrementalCTCDecoder
from onebit_asr.serving.manager import ModelManager
from onebit_asr.serving.metrics import compute_reference_metrics
from onebit_asr.serving.persistent_features import PersistentFeatureStreamingSession
from onebit_asr.serving.stateful_streaming import StatefulStreamingSession

ROOT = Path(__file__).resolve().parent.parent


def _time_axis(name: str) -> int:
    if name == "feature_extractor":
        return 2
    if name in {"embed_positions"}:
        return 1
    if name == "input_values" or name == "raw":
        return 0
    return 1


def _unwrap(value):
    if isinstance(value, tuple):
        value = value[0]
    if hasattr(value, "last_hidden_state"):
        value = value.last_hidden_state
    return value


class StageTap:
    """Forward hooks for one model call at a time."""

    def __init__(self, model) -> None:
        self.model = model
        self.active = False
        self.current: dict[str, torch.Tensor] = {}
        self.handles = []
        base = model.wav2vec2_conformer
        self._add("feature_extractor", base.feature_extractor)
        self._add("feature_projection", base.feature_projection)
        self._add("embed_positions", base.encoder.embed_positions)
        self._add("pos_conv_embed", base.encoder.pos_conv_embed)
        self._add("encoder", base.encoder)
        self._add("lm_head", model.lm_head)
        for index, layer in enumerate(base.encoder.layers):
            self._add(f"layer_{index}", layer)
            self._add(f"attn_{index}", layer.self_attn)
            self._add(f"conv_{index}", layer.conv_module)

    def _add(self, name: str, module) -> None:
        def hook(_module, _inputs, output):
            if not self.active:
                return
            value = _unwrap(output)
            if torch.is_tensor(value):
                self.current[name] = value.detach().float().cpu()

        self.handles.append(module.register_forward_hook(hook))

    def begin(self) -> None:
        self.current = {}
        self.active = True

    def end(self) -> dict[str, torch.Tensor]:
        self.active = False
        return self.current

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


def _compare(first, second, name: str) -> dict:
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    axis = _time_axis(name)
    if a.ndim != b.ndim:
        return {"name": name, "shape_a": list(a.shape), "shape_b": list(b.shape),
                "error": "rank mismatch"}
    common = [min(x, y) for x, y in zip(a.shape, b.shape)]
    a = a[tuple(slice(0, n) for n in common)]
    b = b[tuple(slice(0, n) for n in common)]
    diff = np.abs(a - b)
    max_diff = float(diff.max()) if diff.size else 0.0
    mean_diff = float(diff.mean()) if diff.size else 0.0
    denom = float(np.abs(a).mean()) if a.size else 0.0
    relative = float(mean_diff / denom) if denom > 0 else None
    flat_a = a.reshape(-1)
    flat_b = b.reshape(-1)
    norm_a = float(np.linalg.norm(flat_a))
    norm_b = float(np.linalg.norm(flat_b))
    cosine = (
        float(np.dot(flat_a, flat_b) / (norm_a * norm_b))
        if norm_a and norm_b else None
    )
    first_frame = None
    if diff.ndim >= 2 and axis < diff.ndim:
        frame_max = diff.max(axis=tuple(i for i in range(diff.ndim) if i != axis))
        changed = np.flatnonzero(frame_max > 1e-6)
        if changed.size:
            first_frame = int(changed[0])
    return {
        "name": name,
        "shape_offline": list(np.asarray(first).shape),
        "shape_streaming": list(np.asarray(second).shape),
        "common_shape": common,
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "relative_mean_error": relative,
        "cosine_similarity": cosine,
        "first_differing_frame": first_frame,
    }


def _model_values(manager, values: np.ndarray, position_offset: int, tap=None):
    input_values = torch.as_tensor(
        values, dtype=torch.float32, device=manager.device
    ).unsqueeze(0)
    if tap is not None:
        tap.begin()
    try:
        with torch.no_grad(), manager._rotary_position_offset(position_offset):
            logits = manager._model(input_values).logits
    finally:
        captured = tap.end() if tap is not None else {}
    return logits[0].detach().float().cpu().numpy(), captured


def _decode_logits(logits: np.ndarray, tokenizer) -> str:
    decoder = IncrementalCTCDecoder(tokenizer)
    decoder.feed_logits(logits)
    return normalize_text(decoder.finalize()["text"])


def _run_session(session, audio: np.ndarray, chunk_samples: int) -> tuple[list[dict], dict]:
    events = []
    for sequence, start in enumerate(range(0, len(audio), chunk_samples)):
        events.extend(session.append_pcm(
            np.asarray(audio[start:start + chunk_samples], dtype="<f4").tobytes(),
            sequence=sequence,
        ))
    final = session.finalize("")
    return events, final


class OracleNormalizedSession(StatefulStreamingSession):
    def __init__(self, manager, model_id, tokenizer, normalized_audio, **kwargs):
        super().__init__(manager, model_id, tokenizer, **kwargs)
        self.normalized_audio = np.asarray(normalized_audio, dtype=np.float32)

    def _window_logits(self, window, window_start, window_end, frame_offset):
        values = self.normalized_audio[window_start:window_end]
        t0 = time.perf_counter()
        logits, _ = _model_values(self.manager, values, frame_offset)
        return {
            "logits": logits,
            "latency_s": time.perf_counter() - t0,
            "audio_duration_s": len(values) / 16000,
            "device": str(self.manager.device),
        }


class OracleFeatureSession(StatefulStreamingSession):
    def __init__(self, manager, model_id, tokenizer, features, **kwargs):
        super().__init__(manager, model_id, tokenizer, **kwargs)
        self.features = np.asarray(features, dtype=np.float32)

    def _window_logits(self, window, window_start, window_end, frame_offset):
        end = self.manager.feature_frame_index(window_end)
        selected = self.features[frame_offset:end]
        return self.manager.logits_from_features(
            selected, self.model_id, position_offset=frame_offset
        )


def _session_rows(session, reference: str, events: list[dict], final: dict,
                  chunk_samples: int, audio_samples: int) -> dict:
    partials = [event for event in events if event.get("type") == "partial"]
    last = partials[-1] if partials else {}
    intervals = [
        b - a for a, b in zip(session.update_times, session.update_times[1:])
    ]
    start = session.first_audio_time or 0.0
    return {
        "final": normalize_text(final["text"]),
        "final_metrics": compute_reference_metrics(reference, final["text"]),
        "partial": normalize_text(last.get("text", "")),
        "partial_metrics": compute_reference_metrics(reference, last.get("text", "")),
        "stable": normalize_text(last.get("final_text", "")),
        "stable_metrics": compute_reference_metrics(reference, last.get("final_text", "")),
        "partials": [
            {"text": event.get("text"), "final_text": event.get("final_text"),
             "partial_text": event.get("partial_text"),
             "seg_start_s": event.get("seg_start_s"),
             "seg_end_s": event.get("seg_end_s"),
             "latency_s": event.get("latency_s"),
             "metrics": compute_reference_metrics(
                 reference, event.get("text", "")
             )}
            for event in partials
        ],
        "best_partial_wer": min(
            (item["metrics"]["wer"] for item in [
                {"metrics": compute_reference_metrics(reference, event.get("text", ""))}
                for event in partials
            ] if item["metrics"] is not None),
            default=None,
        ),
        "last_partial_is_final": (
            normalize_text(last.get("text", "")) == normalize_text(final["text"])
        ),
        "chunk_samples": chunk_samples,
        "chunks": int(math.ceil(audio_samples / chunk_samples)),
        "chunk_boundaries": [
            {"sequence": sequence, "start_sample": start,
             "end_sample": min(start + chunk_samples, audio_samples)}
            for sequence, start in enumerate(range(0, audio_samples, chunk_samples))
        ],
        "update_intervals_s": intervals,
        "update_offsets_s": [t - start for t in session.update_times],
        "first_partial_latency_s": final.get("first_partial_latency_s"),
        "first_partial_audio_s": final.get("first_partial_audio_s"),
        "first_partial_processing_s": final.get("first_partial_processing_s"),
        "first_partial_end_to_end_estimate_s": final.get("first_partial_end_to_end_estimate_s"),
        "average_update_interval_s": final.get("average_update_interval_s"),
        "p95_update_interval_s": final.get("p95_update_interval_s"),
        "finalization_latency_s": final.get("finalization_latency_s"),
        "processing_s": final.get("processing_s"),
        "rtf": final.get("rtf"),
        "encoder_calls": final.get("encoder_calls"),
        "encoder_audio_s": final.get("encoder_audio_s"),
        "decoded_audio_s": final.get("decoded_audio_s"),
        "encoder_recompute_ratio": final.get("encoder_recompute_ratio"),
        "dropped_chunks": final.get("dropped_chunks"),
        "sequence_errors": final.get("sequence_errors"),
        "decoder_frames": final.get("committed_words"),
    }


def _aggregate(rows: list[dict], key: str) -> dict:
    values = [row[key] for row in rows]
    return {
        "mean": statistics.fmean(values) if values else None,
        "p95": float(np.percentile(values, 95)) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ffn2bit")
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-ms", type=int, default=320)
    parser.add_argument("--current-s", type=float, default=1.0)
    parser.add_argument("--left-s", type=float, default=0.8)
    parser.add_argument("--right-s", type=float, default=0.32)
    parser.add_argument("--detail", action="store_true",
                        help="capture layer-by-layer tensors for the first utterance")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="results/streaming_diagnostic_cpu.json")
    args = parser.parse_args()

    manager = ModelManager(device=args.device)
    load = manager.load(args.model)
    samples = load_dev_subset(subset_size=args.n, seed=args.seed)
    tap = StageTap(manager._model) if args.detail else None
    chunk_samples = int(16000 * args.chunk_ms / 1000)
    rows = []
    detail = None
    variants = {}

    for sample_index, sample in enumerate(samples):
        audio = np.asarray(sample["audio"], dtype=np.float32)
        reference = normalize_text(sample["text"])
        inputs = manager._processor(
            audio, sampling_rate=16000, return_tensors="pt", padding=True
        )
        normalized = inputs.input_values[0].detach().cpu().numpy()
        with torch.no_grad():
            full_features = manager._model.wav2vec2_conformer.feature_extractor(
                torch.as_tensor(normalized, dtype=torch.float32,
                                device=manager.device).unsqueeze(0)
            ).transpose(1, 2).squeeze(0).detach().cpu().numpy()
        offline_logits, offline_tap = _model_values(manager, normalized, 0, tap)
        offline_text = _decode_logits(offline_logits, manager.tokenizer())
        offline_processor_text = normalize_text(
            manager._processor.batch_decode(
                torch.from_numpy(offline_logits).argmax(dim=-1)[None]
            )[0]
        )

        actual = StatefulStreamingSession(
            manager, args.model, manager.tokenizer(),
            chunk_ms=args.chunk_ms, current_s=args.current_s,
            left_s=args.left_s, right_s=args.right_s,
            capture_logits=True,
        )
        actual_calls = []

        if tap is not None:
            original_logits_array = manager.logits_array

            def wrapped(audio_arg, model_id, sample_rate=16000, position_offset=0):
                window_norm = manager._processor(
                    audio_arg, sampling_rate=16000, return_tensors="pt", padding=True
                ).input_values[0].detach().cpu().numpy()
                tap.begin()
                try:
                    result = original_logits_array(
                        audio_arg, model_id, sample_rate=sample_rate,
                        position_offset=position_offset,
                    )
                finally:
                    captured = tap.end()
                actual_calls.append({
                    "audio": np.asarray(audio_arg, dtype=np.float32).copy(),
                    "normalized": window_norm,
                    "position_offset": position_offset,
                    "tap": captured,
                    "logits": np.array(result["logits"], copy=True),
                })
                return result

            manager.logits_array = wrapped
        try:
            actual_events, actual_final = _run_session(actual, audio, chunk_samples)
        finally:
            if tap is not None:
                manager.logits_array = original_logits_array
        actual_row = _session_rows(
            actual, reference, actual_events, actual_final, chunk_samples, len(audio)
        )
        actual_row["id"] = sample["id"]
        actual_row["reference"] = reference
        actual_row["offline"] = offline_text
        actual_row["offline_processor"] = offline_processor_text
        actual_row["offline_metrics"] = compute_reference_metrics(reference, offline_text)
        actual_row["offline_frames"] = int(offline_logits.shape[0])
        actual_row["feature_frames"] = int(offline_tap.get(
            "feature_extractor", torch.empty((1, 0, 0))
        ).shape[-1]) if offline_tap else int(manager.feat_frames(len(audio)))
        actual_row["audio_duration_s"] = len(audio) / 16000
        actual_row["stream_logit_frames"] = int(sum(
            chunk.shape[0] for chunk in actual.logits_chunks
        ))
        actual_row["stream_logit_frame_ranges"] = list(actual.logit_frame_ranges)
        actual_row["wer_delta_vs_offline"] = (
            actual_row["final_metrics"]["wer"] - actual_row["offline_metrics"]["wer"]
            if actual_row["final_metrics"] and actual_row["offline_metrics"] else None
        )

        if tap is not None and actual_calls and sample_index == 0:
            call = actual_calls[0]
            window_len = len(call["audio"])
            frame_count = int(call["tap"]["feature_extractor"].shape[-1])
            comparisons = []
            comparisons.append(_compare(
                normalized[:window_len], call["normalized"], "input_values"
            ))
            stream_tap = call["tap"]
            for name in [
                "feature_extractor", "feature_projection", "embed_positions",
                "pos_conv_embed",
            ]:
                if name in stream_tap and name in offline_tap:
                    comparisons.append(_compare(
                        offline_tap[name], stream_tap[name], name
                    ))
            for index in range(24):
                for prefix in ("layer", "attn", "conv"):
                    name = f"{prefix}_{index}"
                    if name in offline_tap and name in stream_tap:
                        comparisons.append(_compare(
                            offline_tap[name], stream_tap[name], name
                        ))
            for name in ("encoder", "lm_head"):
                if name in offline_tap and name in stream_tap:
                    comparisons.append(_compare(
                        offline_tap[name], stream_tap[name], name
                    ))
            off_ids = np.argmax(offline_logits, axis=-1)
            stream_ids = np.argmax(call["logits"], axis=-1)
            common_frames = min(len(off_ids), len(stream_ids))
            token_diffs = np.flatnonzero(
                off_ids[:common_frames] != stream_ids[:common_frames]
            )
            global_norm_logits, global_norm_tap = _model_values(
                manager, normalized[:window_len], 0, tap
            )
            global_norm_comparisons = [
                _compare(offline_tap[name], global_norm_tap[name], name)
                for name in [
                    "feature_extractor", "feature_projection", "embed_positions",
                    "pos_conv_embed",
                ] if name in offline_tap and name in global_norm_tap
            ]
            for index in range(24):
                for prefix in ("layer", "attn", "conv"):
                    name = f"{prefix}_{index}"
                    if name in offline_tap and name in global_norm_tap:
                        global_norm_comparisons.append(
                            _compare(offline_tap[name], global_norm_tap[name], name)
                        )
            global_features = full_features[:frame_count]
            tap.begin()
            try:
                _ = manager.logits_from_features(
                    global_features, args.model, position_offset=0
                )
            finally:
                global_features_tap = tap.end()
            global_features_comparisons = [
                _compare(offline_tap[name], global_features_tap[name], name)
                for name in ["feature_projection", "embed_positions",
                             "pos_conv_embed"]
                if name in offline_tap and name in global_features_tap
            ]
            for index in range(24):
                for prefix in ("layer", "attn", "conv"):
                    name = f"{prefix}_{index}"
                    if name in offline_tap and name in global_features_tap:
                        global_features_comparisons.append(
                            _compare(offline_tap[name], global_features_tap[name], name)
                        )
            detail = {
                "utterance": sample["id"],
                "window_samples": window_len,
                "window_seconds": window_len / 16000,
                "window_start_sample": 0,
                "window_end_sample": window_len,
                "position_offset": int(call["position_offset"]),
                "offline_feature_frames": int(offline_tap["feature_extractor"].shape[-1]),
                "streaming_feature_frames": frame_count,
                "offline_logit_frames": int(offline_logits.shape[0]),
                "streaming_window_logit_frames": int(call["logits"].shape[0]),
                "stage_comparisons": comparisons,
                "first_stage_with_max_abs_diff": next(
                    (item["name"] for item in comparisons
                     if item.get("max_abs_diff", 0) > 1e-6), None
                ),
                "first_stage_with_mean_abs_diff": next(
                    (item["name"] for item in comparisons
                     if item.get("mean_abs_diff", 0) > 1e-6), None
                ),
                "control_global_normalized": {
                    "first_stage_with_max_abs_diff": next(
                        (item["name"] for item in global_norm_comparisons
                         if item.get("max_abs_diff", 0) > 1e-6), None
                    ),
                    "stage_comparisons": global_norm_comparisons,
                },
                "control_global_features": {
                    "first_stage_with_max_abs_diff": next(
                        (item["name"] for item in global_features_comparisons
                         if item.get("max_abs_diff", 0) > 1e-6), None
                    ),
                    "stage_comparisons": global_features_comparisons,
                },
                "token_comparison": {
                    "common_frames": int(common_frames),
                    "first_differing_frame": int(token_diffs[0]) if token_diffs.size else None,
                    "frame_argmax_agreement": float(
                        np.mean(off_ids[:common_frames] == stream_ids[:common_frames])
                    ) if common_frames else None,
                    "offline_tokens": [int(x) for x in off_ids[:min(80, len(off_ids))]],
                    "streaming_tokens": [int(x) for x in stream_ids[:min(80, len(stream_ids))]],
                },
            }

        oracle_norm = OracleNormalizedSession(
            manager, args.model, manager.tokenizer(), normalized,
            chunk_ms=args.chunk_ms, current_s=args.current_s,
            left_s=args.left_s, right_s=args.right_s,
        )
        norm_events, norm_final = _run_session(oracle_norm, audio, chunk_samples)
        norm_row = _session_rows(
            oracle_norm, reference, norm_events, norm_final, chunk_samples, len(audio)
        )
        norm_row["id"] = sample["id"]
        norm_row["final_wer"] = norm_row["final_metrics"]["wer"]

        oracle_features = OracleFeatureSession(
            manager, args.model, manager.tokenizer(), full_features,
            chunk_ms=args.chunk_ms, current_s=args.current_s,
            left_s=args.left_s, right_s=args.right_s,
        )
        feat_events, feat_final = _run_session(oracle_features, audio, chunk_samples)
        feat_row = _session_rows(
            oracle_features, reference, feat_events, feat_final,
            chunk_samples, len(audio)
        )
        feat_row["id"] = sample["id"]
        feat_row["final_wer"] = feat_row["final_metrics"]["wer"]

        persistent = PersistentFeatureStreamingSession(
            manager, args.model, manager.tokenizer(),
            normalize=False,
            chunk_ms=args.chunk_ms, current_s=args.current_s,
            left_s=args.left_s, right_s=args.right_s,
        )
        p_events, p_final = _run_session(persistent, normalized, chunk_samples)
        p_row = _session_rows(
            persistent, reference, p_events, p_final, chunk_samples, len(normalized)
        )
        p_row["id"] = sample["id"]
        p_row["final_wer"] = p_row["final_metrics"]["wer"]

        actual_row["variants"] = {
            "oracle_normalized": {"final": norm_row["final"],
                                  "wer": norm_row["final_metrics"]["wer"],
                                  "rtf": norm_row["rtf"]},
            "oracle_features": {"final": feat_row["final"],
                                "wer": feat_row["final_metrics"]["wer"],
                                "rtf": feat_row["rtf"]},
            "persistent_global_norm": {"final": p_row["final"],
                                       "wer": p_row["final_metrics"]["wer"],
                                       "rtf": p_row["rtf"]},
        }
        rows.append(actual_row)
        if "oracle_normalized" not in variants:
            variants = {"oracle_normalized": [], "oracle_features": [],
                        "persistent_global_norm": []}
        variants["oracle_normalized"].append(norm_row)
        variants["oracle_features"].append(feat_row)
        variants["persistent_global_norm"].append(p_row)
        print(sample["id"], "offline", offline_text, "stream", actual_row["final"],
              "oracle_norm", norm_row["final"], "oracle_feat", feat_row["final"],
              flush=True)

    if tap is not None:
        tap.close()

    result = {
        "phase": "deterministic offline-vs-streaming diagnostic (dev-clean)",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "device": str(manager.device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model": args.model,
        "load": load,
        "config": {
            "n": len(samples), "seed": args.seed, "chunk_ms": args.chunk_ms,
            "current_s": args.current_s, "left_s": args.left_s,
            "right_s": args.right_s, "test_used": False,
        },
        "rows": rows,
        "detail": detail,
        "aggregate": {},
        "variants": {},
    }

    refs = [row["reference"] for row in rows]
    result["aggregate"] = {
        "offline_wer": float(jiwer.wer(refs, [row["offline"] for row in rows])),
        "offline_cer": float(jiwer.cer(refs, [row["offline"] for row in rows])),
        "final_wer": float(jiwer.wer(refs, [row["final"] for row in rows])),
        "final_cer": float(jiwer.cer(refs, [row["final"] for row in rows])),
        "partial_wer": float(jiwer.wer(refs, [row["partial"] for row in rows])),
        "partial_cer": float(jiwer.cer(refs, [row["partial"] for row in rows])),
        "stable_prefix_wer": float(jiwer.wer(refs, [row["stable"] for row in rows])),
        "stable_prefix_cer": float(jiwer.cer(refs, [row["stable"] for row in rows])),
        "mean_wer_delta_vs_offline": statistics.fmean(
            row["wer_delta_vs_offline"] for row in rows
            if row["wer_delta_vs_offline"] is not None
        ),
        "first_partial_latency_s": _aggregate(rows, "first_partial_latency_s"),
        "average_update_interval_s": _aggregate(rows, "average_update_interval_s"),
        "p95_update_interval_s": _aggregate(rows, "p95_update_interval_s"),
        "finalization_latency_s": _aggregate(rows, "finalization_latency_s"),
        "rtf": _aggregate(rows, "rtf"),
        "encoder_recompute_ratio": _aggregate(rows, "encoder_recompute_ratio"),
        "best_partial_wer_mean": statistics.fmean(
            row["best_partial_wer"] for row in rows
            if row["best_partial_wer"] is not None
        ) if any(row["best_partial_wer"] is not None for row in rows) else None,
        "last_partial_equals_final_fraction": statistics.fmean(
            1.0 if row["last_partial_is_final"] else 0.0 for row in rows
        ),
    }
    for name, variant_rows in variants.items():
        result["variants"][name] = {
            "final_wer": float(jiwer.wer(refs, [row["final"] for row in variant_rows])),
            "final_cer": float(jiwer.cer(refs, [row["final"] for row in variant_rows])),
            "partial_wer": float(jiwer.wer(refs, [row["partial"] for row in variant_rows])),
            "stable_prefix_wer": float(jiwer.wer(refs, [row["stable"] for row in variant_rows])),
            "rtf": statistics.fmean(row["rtf"] for row in variant_rows),
            "rows": [
                {"id": row["id"], "final": row["final"],
                 "wer": row["final_metrics"]["wer"], "rtf": row["rtf"]}
                for row in variant_rows
            ],
        }
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({
        "aggregate": result["aggregate"],
        "variants": {k: {x: v[x] for x in ("final_wer", "partial_wer",
                                            "stable_prefix_wer", "rtf")}
                     for k, v in result["variants"].items()},
        "detail": {
            "first_stage_max": detail["first_stage_with_max_abs_diff"],
            "first_stage_mean": detail["first_stage_with_mean_abs_diff"],
            "token": detail["token_comparison"],
        } if detail else None,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
