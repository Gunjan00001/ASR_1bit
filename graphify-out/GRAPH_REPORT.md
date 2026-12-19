# Graph Report - ASR_1bit  (2026-12-19)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 2875 nodes · 5970 edges · 164 communities (136 shown, 28 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 426 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `d2ea9706`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- argparse
- kernel.py
- replace_linears
- Final Research Report
- pathlib
- PackedBitLinear
- qat.py
- training
- packed.py
- load_config
- BitLinear
- torch
- IncrementalFeatureEncoder
- app.js
- WordFourgramLM
- numpy
- test_stateful_streaming.py
- training
- training
- training
- training
- training
- training
- test_fetch_models.py
- model_size.py
- json
- main
- training
- training
- training
- evaluate.py
- training
- BitLinear Layer
- create_app
- robustness_eval.py
- DevWERCallback
- test_vad.py
- Attn 2-bit on 2-bit FFN Strategy A
- kaggle/kernel.py script kernel
- ModelManager
- test_qat.py
- Final Comparison Dev (n=256)
- QAT Config (Phase 11)
- training
- serving/audio.py
- jiwer
- pytest
- apply_condition
- hardening.py
- load_dev_subset
- test_distillation.py
- training
- test_resume.py
- analyze_ctc_decoding.py
- IncrementalCTCDecoder
- StatefulStreamingSession
- NeuralWordLM
- test_serving.py
- analyze_quantization_error.py
- make_figures.py
- PartialModelProxy
- merge_hypotheses
- load_test.py
- layers
- layers
- layers
- layers
- layers
- steps
- StreamingSession
- test_latency.py
- binary_quantize
- plan_short_oversample.py
- asr
- main
- test_load_test.py
- layers
- layers
- layers
- layers
- Measured Frontier (accuracy vs storage trade-off)
- One-Bit ASR Live UI
- test_cluster_resources.py
- prefix_beam_search
- Quantization-Aware Training
- test_hardening.py
- load_qat_checkpoint
- _AiohttpConnection
- summarize_results.py
- chunkwise.py
- pack_model
- MicroBatcher
- test_evaluate.py
- normalize_text
- run_session
- enable_chunkwise_causal
- pilot
- test_batching.py
- screen_layer_sensitivity.py
- build_ctc_train_dataset_from_plan
- Benchmark RTF & Latency Figure
- DataCollatorCTCWithPadding
- test_frontend_packaging.py
- Strategy A (36 attention + 79 FFN 2-bit)
- eval
- distillation
- distillation
- Deploy Artifact Size Breakdown
- Distillation Training Loss (CTC + KD)
- Full test-clean WER by arm
- _send_stream
- StageTap
- run_streaming_app.py
- StreamingSession (2.0 s windows / 0.5 s overlap)
- PTQ vs QAT WER Bar Chart (dev-clean)
- aggregate_sessions
- main
- _default_model_id
- quantization
- Where the 593.4M Parameters Live — FFN is 68%
- Streaming HTTP/WebSocket API
- main
- Symmetric 2-bit Weight Quantizer (four signed levels)
- PBS 8x A100-80GB Cluster Execution Layer
- Pinned Evaluation Protocol (greedy CTC, fixed 256-utterance dev subset)
- quantization
- conftest.py
- qat_ffn_mixed_full Arm
- Chunked Streaming vs Full Decode Bar Chart
- test_robustness_gates.py
- _compare
- build_training_arguments
- qat_ffn_mixed_2bit.yaml
- _Out
- attn_2bit_A_per_channel.yaml
- distill_attn_ffn_kd01.yaml
- MicCaptureProcessor
- wait_for_attention_pilots.sh
- wait_for_attn_2bit_A_full.sh
- wait_for_attn_2bit_pilots.sh
- wait_for_ffn_2bit_full.sh
- Deep Dive Teaching Guide
- pick_gpu.sh
- Infrastructure Failure Log
- install_local.sh
- run_local.sh
- start.sh script
- onebit-asr

## God Nodes (most connected - your core abstractions)
1. `BitLinear` - 66 edges
2. `ModelManager` - 47 edges
3. `StatefulStreamingSession` - 41 edges
4. `load_config()` - 41 edges
5. `normalize_text()` - 38 edges
6. `create_app()` - 34 edges
7. `main()` - 34 edges
8. `main()` - 29 edges
9. `main()` - 28 edges
10. `replace_linears()` - 27 edges

## Surprising Connections (you probably didn't know these)
- `checkpoints/qat_attn_packed/model_packed.safetensors` --semantically_similar_to--> `2-bit FFN (accuracy winner)`  [INFERRED] [semantically similar]
  kaggle/README.md → deploy/models/ffn2bit/README.md
- `Deployed 2-bit FFN Model` --conceptually_related_to--> `2-bit Symmetric FFN Codebook Experiment`  [INFERRED]
  deploy/models/README.md → configs/qat_ffn_mixed_2bit.yaml
- `main()` --uses--> `BitLinear`  [INFERRED]
  kaggle/verify_replacement.py → src/onebit_asr/quantization/bitlinear.py
- `main()` --uses--> `BitLinear`  [INFERRED]
  scripts/screen_layer_sensitivity.py → src/onebit_asr/quantization/bitlinear.py
- `test_exclude_layer_keeps_selected_layer_fp32()` --uses--> `BitLinear`  [INFERRED]
  tests/test_layer_replacement.py → src/onebit_asr/quantization/bitlinear.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Pinned CUDA 13 torch dependency stack** — requirements_main_pins, kaggle_requirements_kaggle_deps, kaggle_constraints_kaggle_torch_pins [EXTRACTED 0.90]
- **FP32 Teacher to 1-bit Student Distillation Pipeline** — configs_distill_attn_ffn_config, configs_qat_attn_ffn_config, configs_baseline_wav2vec2_conformer_rope_large_960h, configs_distill_attn_ffn_knowledge_distillation, configs_distill_attn_ffn_ctc_kd_loss, configs_distill_attn_ffn_teacher_logits_cache [EXTRACTED 0.95]
- **Kaggle attention-only QAT run flow** — kaggle_kernel_py, kaggle_verify_replacement, kaggle_vram_headroom_gate, kaggle_train_qat_probe, kaggle_qat_attn_repro, kaggle_qat_attn_packed [EXTRACTED 0.95]
- **Packed-storage deploy models served by ModelManager** — ffn2bit_2bit_ffn, fp32_fp32_reference, strategy_a_strategy_a, ffn2bit_model_manager [EXTRACTED 0.95]
- **BitLinear QAT Pipeline** — plan_bitlinear, plan_binary_quantization, plan_scaling, plan_ste, plan_qat [EXTRACTED 1.00]
- **Browser Streaming Pipeline** — docs_streaming_audioworklet, docs_streaming_websocket, docs_streaming_modelmanager, docs_streaming_streamingsession, docs_streaming_word_overlap_merge [EXTRACTED 1.00]
- **Cluster Execution Stack** — cluster_readme_cluster, cluster_readme_pick_gpu, cluster_readme_jobs, cluster_readme_check_resources [EXTRACTED 1.00]
- **Model Deployment and Artifact Hosting** — deploy_readme_streaming_demo, deploy_models_readme_selected_packages, deploy_readme_lfs_hosting, deploy_models_readme_v2_fallback [EXTRACTED 1.00]
- **Honest Measurement and Reproducibility Protocol** — deepdive_wer_cer, deepdive_artifact_size_accounting, deepdive_inference_benchmark, experiment_log_ptq_collapse_diagnostic, planning_compute_profiles [EXTRACTED 1.00]
- **Mixed-Precision Compression Trade-off Study** — deepdive_layer_sensitivity_screen, deepdive_mixed_precision_ffn, experiment_log_2bit_quantizer, experiment_log_attention_mixed_pilots, experiment_log_strategy_a [EXTRACTED 1.00]
- **1-bit QAT Pipeline** — deepdive_bitlinear, deepdive_straight_through_estimator, deepdive_per_tensor_mean_abs_scaling, deepdive_qat, deepdive_ptq [EXTRACTED 1.00]
- **param_map_ffn_composition** — docs_figures_param_map_ffn_in, docs_figures_param_map_ffn_out, docs_figures_param_map_ffn_share [EXTRACTED 1.00]
- **ptq_vs_qat_dev_ptq_qat_comparison** — docs_figures_ptq_vs_qat_dev_figure, docs_figures_ptq_vs_qat_dev_ptq, docs_figures_ptq_vs_qat_dev_qat, docs_figures_ptq_vs_qat_dev_wer [EXTRACTED 1.00]
- **ptq_vs_qat_dev_quant_scope_sweep** — docs_figures_ptq_vs_qat_dev_attention_only, docs_figures_ptq_vs_qat_dev_ffn_only, docs_figures_ptq_vs_qat_dev_attention_ffn, docs_figures_ptq_vs_qat_dev_figure [EXTRACTED 1.00]
- **QAT Layer-Sensitivity Experiment Matrix** — configs_qat_config, configs_qat_attn_attention_only_arm, configs_qat_attn_ffn_attention_ffn_arm, configs_qat_ffn_ffn_only_arm [EXTRACTED 1.00]
- **PTQ Collapse → QAT Recovery Pipeline** — readme_ptq_collapse, readme_qat, readme_bitlinear, readme_ste, readme_fp32_baseline [EXTRACTED 1.00]
- **size_breakdown_qat_variants** — docs_figures_size_breakdown_qat_attention_only, docs_figures_size_breakdown_qat_ffn_only, docs_figures_size_breakdown_qat_attention_ffn_kd [EXTRACTED 1.00]
- **Accuracy comparison of chunked streaming vs full-utterance decoding on a 4.45 s sample** — docs_figures_streaming_demo, docs_figures_streaming_demo_chunked_streaming, docs_figures_streaming_demo_full_utterance, docs_figures_streaming_demo_wer, docs_figures_streaming_demo_cer [EXTRACTED 1.00]
- **0.423 GB compression experiment set** — docs_figures_wer_vs_size_full_test_qat_0423, docs_figures_wer_vs_size_full_test_kd_lambda_05, docs_figures_wer_vs_size_full_test_kd_lambda_01 [EXTRACTED 1.00]
- **Attention Layer Sensitivity Sweep (category vs sensitive24)** — configs_attention_v1_cpu16_category_config, configs_attention_v1_cpu16_sensitive24_config, configs_attention_v1_cpu16_category_per_tensor_mean_abs_scaling, configs_attention_v1_cpu16_category_sensitive_layer_exclusion_list [INFERRED 0.80]
- **2-bit Attention Refinement Pilots (per-channel, short oversampling)** — attn_2bit_a_final_n256_attn_2bit_on_2bitffn_a_full, per_channel_confirm_dev256_attn_2bit_a_per_channel_pilot, per_channel_confirm_dev256_attn_2bit_on_2bitffn_a_pilot, short_oversample_pilot_dev256_attn_2bit_a_short_oversample_pilot [INFERRED 0.80]
- **frontend_streaming_test_workflow** — docs_frontend_streaming_how_to_test, docs_frontend_streaming_model_device_selector, docs_frontend_streaming_file_check, docs_frontend_streaming_human_feedback [INFERRED 0.80]
- **Quantization arm comparison on full test-clean** — docs_figures_wer_by_arm_full_test_qat_attention, docs_figures_wer_by_arm_full_test_qat_attention_ffn, docs_figures_wer_by_arm_full_test_qat_kd_05, docs_figures_wer_by_arm_full_test_qat_kd_01, docs_figures_wer_by_arm_full_test_fp32 [INFERRED 0.80]
- **2-bit Attention QAT Strategy Sweep** — configs_attn_2bit_c_config, configs_attn_2bit_on_2bitffn_a_config, configs_attn_2bit_on_2bitffn_b_config, configs_attn_2bit_a_per_channel_config, configs_attn_2bit_a_short_oversample_config, configs_attn_2bit_c_qat_ffn_mixed_2bit_full_checkpoint [INFERRED 0.85]
- **Binarized model variants all slower than FP32** — docs_figures_benchmark_rtf_latency_qat_attention, docs_figures_benchmark_rtf_latency_mixed_ffn_test_256, docs_figures_benchmark_rtf_latency_full_ffn_test_256, docs_figures_benchmark_rtf_latency_qat_attention_ffn, docs_figures_benchmark_rtf_latency_qat_kd_0_1 [INFERRED 0.85]
- **frontend_streaming_model_evaluation** — docs_frontend_streaming_two_bit_ffn_model, docs_frontend_streaming_model_info_panel, docs_frontend_streaming_wer, docs_frontend_streaming_reference_transcript [INFERRED 0.85]
- **Mixed-Precision Layer Selection Chain** — readme_ffn_layer_sensitivity, readme_seventeen_layer_exclusion, readme_mixed_precision_ffn, readme_two_bit_ffn, readme_strategy_a [INFERRED 0.85]
- **ASR Quantization Arm Benchmark Suite** — results_final_benchmark_report, results_final_comparison_dev_n256_report, results_final_comparison_test_n256_report, results_final_comparison_test_n2620_report, attn_2bit_a_final_n256_attn_2bit_on_2bitffn_a_full [INFERRED 0.85]
- **frontend_streaming_streaming_pipeline** — docs_frontend_streaming_live_microphone, docs_frontend_streaming_chunked_overlap_streaming, docs_frontend_streaming_transcript_panel, docs_frontend_streaming_streaming_metrics [INFERRED 0.90]
- **Packed Artifact Deployment Path** — readme_packed_artifact, readme_packed_inference, readme_size_accounting, results_v2_artifacts, results_final_benchmark [INFERRED 0.90]
- **Sensitivity-Guided Mixed-Precision FFN Pipeline** — configs_qat_ffn_mixed_mixed_precision_ffn, configs_qat_ffn_mixed_layer_sensitivity_screen, configs_qat_ffn_mixed_fp32_exclusion_list, configs_qat_ffn_mixed_2bit_codebook [INFERRED 0.90]

## Communities (164 total, 28 thin omitted)

### Community 0 - "argparse"
Cohesion: 0.07
Nodes (9): main(), metrics(), main(), _aggregate(), _stats(), normalize_pair(), compute_reference_metrics(), greedy_full_utterance() (+1 more)

### Community 1 - "kernel.py"
Cohesion: 0.09
Nodes (32): cleanup_trainer_checkpoints(), clone_repo(), collect_outputs(), configure_audio_decoder(), gate(), install_dependencies(), log(), log_disk() (+24 more)

### Community 2 - "replace_linears"
Cohesion: 0.07
Nodes (29): encoder_depth(), main(), categorize(), get_parent_module(), iter_linears(), select_by_category(), selected_categories(), _describe() (+21 more)

### Community 3 - "Final Research Report"
Cohesion: 0.07
Nodes (52): Selected Checkpoint SHA-256 Hashes, Final Model Card, A100 PBS Cluster Profile, Attention/FFN Quantization Interaction (Open Question), 1-bit Binarization (Wq = alpha·sign(W)), BitLinear Layer, Deployable Model Packages (Git LFS), Knowledge Distillation (lambda_kd) (+44 more)

### Community 5 - "PackedBitLinear"
Cohesion: 0.07
Nodes (19): kernel_benchmark(), load_packed(), main(), percentile(), sha256(), build_packed_from_artifact(), pack_sign_bits(), PackedBitLinear (+11 more)

### Community 6 - "qat.py"
Cohesion: 0.07
Nodes (22): git_commit(), main(), pkg_version(), resolve_training(), bitlinear_grad_stats(), build_trainer(), extrapolate_training_time(), freeze_feature_extractor() (+14 more)

### Community 7 - "training"
Cohesion: 0.05
Nodes (43): compute_profile, extends, batch_size, eval_every_steps, eval_utterances, gradient_accumulation_steps, logging_steps, max_steps (+35 more)

### Community 8 - "packed.py"
Cohesion: 0.08
Nodes (16): packed_artifact_paths(), compute_scale(), per_output_channel_mean_abs(), per_tensor_mean_abs(), codes_for_weight(), pack_2bit_codes(), quantize_weight_2bit(), _safe_scale() (+8 more)

### Community 9 - "load_config"
Cohesion: 0.07
Nodes (21): main(), build_policy(), _category_rows(), estimate_artifact_bytes(), main(), select_category(), select_sensitive_layers(), main() (+13 more)

### Community 10 - "BitLinear"
Cohesion: 0.10
Nodes (27): compare_logits(), forward_all(), main(), BitLinear, _rand_input(), test_bias_is_preserved_as_fp(), test_binary_forward_weights_are_pm1_before_scaling(), test_extra_repr_exposes_configuration() (+19 more)

### Community 11 - "torch"
Cohesion: 0.10
Nodes (28): weight_reconstruction_error(), binarize(), quantize_weight(), test_binarize_preserves_shape_and_dtype(), test_per_channel_gradient_reaches_master(), test_per_channel_quantized_weight_uses_row_scale(), test_per_channel_zero_row_is_safe(), test_per_tensor_default_is_unchanged() (+20 more)

### Community 12 - "IncrementalFeatureEncoder"
Cohesion: 0.08
Nodes (14): causal_attention_step(), CausalAttentionState, _rotary_for_positions(), IncrementalFeatureEncoder, PersistentFeatureStreamingSession, _modules(), test_causal_cache_reset_is_isolated(), test_causal_kv_cache_matches_causal_reference_across_chunks() (+6 more)

### Community 13 - "app.js"
Cohesion: 0.16
Nodes (39): apiKey, applyTheme(), buildFeedback(), closeSocket(), connectMicrophone(), connectSocket(), copyTranscript(), downloadMetrics() (+31 more)

### Community 14 - "WordFourgramLM"
Cohesion: 0.08
Nodes (5): main(), _normalized(), WordBigramLM, WordFourgramLM, WordTrigramLM

### Community 15 - "numpy"
Cohesion: 0.11
Nodes (18): apply_reverb(), _fit_length(), make_rir(), mix_at_snr(), telephone_roundtrip(), WaveformAugmenter, prepare_ctc_features(), theoretical_payload_bytes() (+10 more)

### Community 16 - "test_stateful_streaming.py"
Cohesion: 0.14
Nodes (22): StreamingProtocolError, FakeBatchRescoreLM, FakeManager, FakeManagerWithModel, FakeRescoreLM, FakeRescoreModel, FakeRescoreProcessor, FakeRescoreTokenizer (+14 more)

### Community 17 - "training"
Cohesion: 0.06
Nodes (33): babble_mix_k, babble_prob, babble_raw, babble_snr_db, babble_snr_values, babble_utterances, clean_prob, reverb_prob (+25 more)

### Community 18 - "training"
Cohesion: 0.06
Nodes (31): babble_mix_k, babble_prob, babble_raw, babble_snr_db, babble_utterances, clean_prob, reverb_prob, reverb_t60 (+23 more)

### Community 19 - "training"
Cohesion: 0.06
Nodes (31): babble_mix_k, babble_prob, babble_raw, babble_snr_db, babble_utterances, clean_prob, reverb_prob, reverb_t60 (+23 more)

### Community 20 - "training"
Cohesion: 0.06
Nodes (31): babble_mix_k, babble_prob, babble_raw, babble_snr_db, babble_utterances, clean_prob, reverb_prob, reverb_t60 (+23 more)

### Community 21 - "training"
Cohesion: 0.06
Nodes (31): babble_mix_k, babble_prob, babble_raw, babble_snr_db, babble_utterances, clean_prob, reverb_prob, reverb_t60 (+23 more)

### Community 22 - "training"
Cohesion: 0.06
Nodes (31): babble_mix_k, babble_prob, babble_raw, babble_snr_db, babble_utterances, clean_prob, reverb_prob, reverb_t60 (+23 more)

### Community 23 - "test_fetch_models.py"
Cohesion: 0.15
Nodes (16): asset_url(), download(), expected_sha256(), fetch_word_lm(), is_valid(), main(), sha256_file(), main() (+8 more)

### Community 24 - "model_size.py"
Cohesion: 0.10
Nodes (14): main(), binary_model_size_report(), build_packed_tensors(), checkpoint_size_bytes(), checkpoint_size_report(), count_parameters(), _is_bitlinear(), naive_binary_bytes() (+6 more)

### Community 25 - "json"
Cohesion: 0.09
Nodes (12): Exactly 96 BitLinear attention-only replacement, main(), main(), dist_version(), main(), try_import(), main(), main() (+4 more)

### Community 26 - "main"
Cohesion: 0.08
Nodes (13): git_commit(), main(), pkg_version(), resolve_training(), build_distillation_trainer(), compute_loss(), __init__(), DistillationDataset (+5 more)

### Community 27 - "training"
Cohesion: 0.07
Nodes (29): babble_mix_k, babble_prob, babble_raw, babble_snr_db, babble_utterances, clean_prob, reverb_prob, reverb_t60 (+21 more)

### Community 28 - "training"
Cohesion: 0.07
Nodes (29): babble_mix_k, babble_prob, babble_raw, babble_snr_db, babble_utterances, clean_prob, reverb_prob, reverb_t60 (+21 more)

### Community 29 - "training"
Cohesion: 0.07
Nodes (29): babble_mix_k, babble_prob, babble_raw, babble_snr_db, babble_utterances, clean_prob, reverb_prob, reverb_t60 (+21 more)

### Community 30 - "evaluate.py"
Cohesion: 0.11
Nodes (12): wer_cer(), main(), benchmark_and_evaluate(), write_report(), evaluate_model(), percentile(), benchmark_model(), _device_of() (+4 more)

### Community 31 - "training"
Cohesion: 0.07
Nodes (28): babble_mix_k, babble_prob, babble_snr_db, babble_utterances, clean_prob, reverb_prob, reverb_t60, telephone_prob (+20 more)

### Community 32 - "BitLinear Layer"
Cohesion: 0.10
Nodes (29): Deploy Artifact Size Accounting, Bit Packing with numpy.packbits, BitLinear Layer, Chunked Pseudo-Streaming, CTC Loss and Greedy Decoding, FFN Quantization Sensitivity, Inference Benchmark (RTF/Latency), Knowledge Distillation with FP32 Teacher (+21 more)

### Community 33 - "create_app"
Cohesion: 0.09
Nodes (11): create_app(), metrics_endpoint(), FakeManager, FakeStatefulManager, Tok, test_api_and_websocket_stream(), test_http_stream_defaults_use_live_robust_config(), test_http_streaming_fallback_start_chunk_stop() (+3 more)

### Community 34 - "robustness_eval.py"
Cohesion: 0.12
Nodes (19): main(), aggregate_corpus(), bootstrap_vs_clean(), count_changed(), _device_name(), evaluate_condition(), format_summary_table(), _git_head() (+11 more)

### Community 35 - "DevWERCallback"
Cohesion: 0.15
Nodes (9): DevWERCallback, _State, test_callback_evaluates_final_state_when_not_on_cadence(), test_callback_evaluates_resumed_checkpoint_state(), test_callback_persists_best_and_history_across_resume(), test_callback_rejects_nonpositive_cadence(), test_callback_selects_and_restores_best_state(), eval_fn() (+1 more)

### Community 36 - "test_vad.py"
Cohesion: 0.12
Nodes (12): build_vad(), EnergyVad, SileroVad, FakeManager, test_build_vad_auto_falls_back_to_energy(), test_energy_vad_threshold(), test_silero_vad_auto_falls_back_to_onnx(), test_silero_vad_onnx_backend_when_available() (+4 more)

### Community 37 - "Attn 2-bit on 2-bit FFN Strategy A"
Cohesion: 0.12
Nodes (27): Cloud-GPU Compute Profile, Attention V1 CPU16 Category Config, Per-Tensor Mean-Abs Weight Scaling, Sensitive-Layer Quantization Exclusion List, Attention V1 CPU16 Sensitive24 Config, Attn 2-bit Strategy A Per-Channel Scales, Per-Output-Channel Mean-Abs Weight Scaling, attn_2bit_on_2bitffn_A_full Checkpoint (+19 more)

### Community 38 - "kaggle/kernel.py script kernel"
Cohesion: 0.09
Nodes (24): 2-bit FFN (accuracy winner), Fixed 17 FP32 FFN exclusions, onebit_asr.serving.ModelManager, qat_ffn_mixed_2bit_full_packed_v2 model_packed.safetensors, FP32 reference model, Kaggle torch/torchvision constraint pins, configs/kaggle_effective_attn.yaml, GitHub as source of truth (pinned commit SHA) (+16 more)

### Community 39 - "ModelManager"
Cohesion: 0.15
Nodes (5): main(), ModelManager, ServingError, test_fp32_marked_unavailable_without_local_weights(), test_model_manager_metadata_and_unknown_model()

### Community 40 - "test_qat.py"
Cohesion: 0.16
Nodes (21): save_qat_checkpoint(), _batch(), _fresh_qat_model(), test_2bit_checkpoint_manifest_and_reload(), test_bitlinear_master_weights_receive_gradients(), test_build_trainer_returns_stock_trainer(), test_checkpoint_layer_mismatch_raises(), test_checkpoint_manifest_records_init_checkpoint() (+13 more)

### Community 41 - "Final Comparison Dev (n=256)"
Cohesion: 0.13
Nodes (26): attn_2bit_on_2bitffn_A_full Arm, attn_2bit_A_per_channel_pilot Arm, attn_2bit_on_2bitffn_A_pilot Arm (per-tensor), attn_2bit_A_final_n256 Test Comparison (n=256), attn_2bit_A_final_n2620 Test Comparison (n=2620), 2-bit FFN Model (1.13 GB), FP32 Reference Model (2.37 GB), Final Benchmark Report (FP32 vs 2-bit FFN vs Strategy A) (+18 more)

### Community 42 - "QAT Config (Phase 11)"
Cohesion: 0.13
Nodes (24): KD-0.1 Distillation Follow-up, Knowledge Distillation Config (Phase 13), CTC + KD Distillation Loss, Precomputed Teacher Logits Cache, FP32 wav2vec2-Conformer RoPE Large Teacher, Attention-Only QAT Arm, Attention+FFN QAT Arm, QAT Config (Phase 11) (+16 more)

### Community 43 - "training"
Cohesion: 0.08
Nodes (23): babble_prob, babble_snr_db, babble_utterances, clean_prob, reverb_prob, reverb_t60, white_prob, white_snr_db (+15 more)

### Community 44 - "serving/audio.py"
Cohesion: 0.18
Nodes (10): AudioValidationError, chunk_rms(), _decode(), _decode_pyav(), _decode_torchcodec(), pcm16_to_float32(), prepare_audio_file(), prepare_pcm_f32() (+2 more)

### Community 45 - "jiwer"
Cohesion: 0.14
Nodes (11): main(), rows_from_baseline(), rows_from_pilot(), slice_stats(), summarize(), corpus_wer(), decode_ids(), main() (+3 more)

### Community 46 - "pytest"
Cohesion: 0.16
Nodes (16): build_babble_bank(), mix_at_snr(), _rms(), select_babble_sources(), test_iter_audio_chunks_includes_final_remainder(), test_babble_bank_excludes_eval_ids_and_selection_is_deterministic(), test_babble_bank_rejects_insufficient_non_eval_train_data(), test_mix_at_snr_hits_target_snr() (+8 more)

### Community 47 - "apply_condition"
Cohesion: 0.15
Nodes (12): decode_batch(), evaluate_condition_fast(), apply_condition(), apply_reverb(), _as_float32(), _fit_length(), stable_seed(), synthesize_babble() (+4 more)

### Community 48 - "hardening.py"
Cohesion: 0.13
Nodes (15): guard(), metrics(), stream(), stream_chunk(), stream_start(), stream_stop(), _purge_http_sessions(), _sync_active_streams() (+7 more)

### Community 49 - "load_dev_subset"
Cohesion: 0.11
Nodes (16): main(), pkg_version(), main(), pkg_version(), git_commit(), main(), main(), main() (+8 more)

### Community 50 - "test_distillation.py"
Cohesion: 0.12
Nodes (13): _probe_distillation_step(), distillation_loss(), _Proc, test_collator_pads_teacher_logits_and_mask(), test_distillation_dataset_requires_alignment(), test_kd_is_positive_when_distributions_differ(), test_kd_is_zero_when_student_equals_teacher(), test_lambda_weights_are_applied_exactly() (+5 more)

### Community 51 - "training"
Cohesion: 0.10
Nodes (20): causal_conv, chunk_conv, chunk_frames, compute_profile, extends, qat, chunkwise, init_checkpoint (+12 more)

### Community 52 - "test_resume.py"
Cohesion: 0.12
Nodes (8): find_latest_checkpoint(), list_checkpoints(), _make_checkpoint(), test_find_latest_checkpoint_missing_root_returns_none(), test_find_latest_checkpoint_uses_numeric_step_and_skips_incomplete(), test_tiny_trainer_resume_continues_from_checkpoint(), _ToyDataset, _ToyModel

### Community 53 - "analyze_ctc_decoding.py"
Cohesion: 0.13
Nodes (7): confusion_counts(), forced_alignment(), main(), quartile_bins(), _session_rows(), main(), load_lm()

### Community 54 - "IncrementalCTCDecoder"
Cohesion: 0.26
Nodes (9): _offline(), _decode_logits(), IncrementalCTCDecoder, FakeTokenizer, onehot(), test_blank_resets_repetition_across_chunks(), test_repeated_token_collapses_across_chunk_boundary(), test_reset_clears_previous_token_and_text() (+1 more)

### Community 55 - "StatefulStreamingSession"
Cohesion: 0.17
Nodes (3): OracleFeatureSession, OracleNormalizedSession, StatefulStreamingSession

### Community 56 - "NeuralWordLM"
Cohesion: 0.15
Nodes (6): NeuralWordLM, WordLSTMLM, _small_lm(), test_checkpoint_roundtrip(), test_score_batch_empty_and_finite(), test_score_batch_padding_does_not_change_scores()

### Community 57 - "test_serving.py"
Cohesion: 0.14
Nodes (12): _encode_media(), test_decode_falls_back_to_torchcodec(), test_pcm_roundtrip_and_resample(), test_prepare_common_upload_formats(), test_prepare_m4a_aac_path_and_upload_bytes(), test_prepare_resamples_and_mono(), test_prepare_wav_and_flac(), test_pyav_used_when_torchcodec_missing() (+4 more)

### Community 58 - "analyze_quantization_error.py"
Cohesion: 0.15
Nodes (7): analyze_weight(), load_state_dict(), main(), summarize(), main(), soup(), test_soup_averages_float_weights_and_copies_non_float()

### Community 59 - "make_figures.py"
Cohesion: 0.35
Nodes (13): fig_benchmark(), fig_loss_curves(), fig_param_map(), fig_ptq_vs_qat(), fig_size_breakdown(), fig_streaming(), fig_wer_by_arm(), fig_wer_vs_size() (+5 more)

### Community 60 - "PartialModelProxy"
Cohesion: 0.15
Nodes (3): PartialModelProxy, _Fake, test_proxy_routes_partials_and_keeps_final_on_primary()

### Community 61 - "merge_hypotheses"
Cohesion: 0.16
Nodes (11): chunk_audio(), merge_hypotheses(), _tokens(), test_chunks_cover_signal_and_overlap(), test_invalid_overlap_rejected(), test_merge_empty_sides(), test_merge_exact_word_overlap(), test_merge_is_case_insensitive_but_preserves_first_text() (+3 more)

### Community 62 - "load_test.py"
Cohesion: 0.20
Nodes (7): collect_provenance(), load_default_utterance(), load_wav_utterance(), main(), parse_args(), _run_all(), _sanitize_tag()

### Community 63 - "layers"
Cohesion: 0.12
Nodes (16): compute_profile, extends, layers, attention_k, attention_output, attention_q, attention_v, ctc_head (+8 more)

### Community 64 - "layers"
Cohesion: 0.12
Nodes (16): compute_profile, extends, layers, attention_k, attention_output, attention_q, attention_v, ctc_head (+8 more)

### Community 65 - "layers"
Cohesion: 0.12
Nodes (16): compute_profile, extends, layers, attention_k, attention_output, attention_q, attention_v, ctc_head (+8 more)

### Community 66 - "layers"
Cohesion: 0.12
Nodes (16): compute_profile, extends, layers, attention_k, attention_output, attention_q, attention_v, ctc_head (+8 more)

### Community 67 - "layers"
Cohesion: 0.12
Nodes (16): compute_profile, extends, layers, attention_k, attention_output, attention_q, attention_v, ctc_head (+8 more)

### Community 68 - "steps"
Cohesion: 0.12
Nodes (16): jobs, test, name, on, pull_request, push, branches, name (+8 more)

### Community 69 - "StreamingSession"
Cohesion: 0.21
Nodes (5): run_config(), common_word_prefix(), StablePrefix, StreamingSession, test_stable_prefix_commits_only_stable_words()

### Community 70 - "test_latency.py"
Cohesion: 0.18
Nodes (8): comparison_table(), _Inputs, _samples(), _StubProcessor, test_benchmark_and_evaluate_and_table(), test_benchmark_model_reports_latency_and_memory(), test_comparison_table_handles_accuracy_only_rows(), _TinyModel

### Community 71 - "binary_quantize"
Cohesion: 0.18
Nodes (8): binary_quantize(), BinaryQuantize, test_backward_is_pure_pass_through(), test_backward_preserves_upstream_values(), test_clip_value_must_be_positive(), test_clipped_ste_zeroes_gradients_outside_clip(), test_forward_is_sign(), test_gradients_flow_to_input_scalar()

### Community 72 - "plan_short_oversample.py"
Cohesion: 0.18
Nodes (8): load_demo(), main(), transcribe(), distribution(), duration(), main(), sha256(), words()

### Community 73 - "asr"
Cohesion: 0.12
Nodes (15): build, deploy, environment, image, ports, restart, volumes, context (+7 more)

### Community 74 - "main"
Cohesion: 0.15
Nodes (6): decode_ids(), record(), main(), QatManagerAdapter, _rotary_offset(), _eval_dev()

### Community 75 - "test_load_test.py"
Cohesion: 0.18
Nodes (10): aggregate_stats(), build_stream_url(), percentile(), tile_or_trim(), test_aggregate_stats_count_p50_p95_max(), test_build_stream_url_includes_protocol_query_params(), test_percentile_linear_interpolation_and_empty(), test_tile_or_trim_exact_and_validation() (+2 more)

### Community 76 - "layers"
Cohesion: 0.13
Nodes (14): extends, layers, attention_k, attention_output, attention_q, attention_v, ctc_head, feature_projection (+6 more)

### Community 77 - "layers"
Cohesion: 0.13
Nodes (14): compute_profile, extends, layers, attention_k, attention_output, attention_q, attention_v, ctc_head (+6 more)

### Community 78 - "layers"
Cohesion: 0.13
Nodes (14): compute_profile, extends, layers, attention_k, attention_output, attention_q, attention_v, ctc_head (+6 more)

### Community 79 - "layers"
Cohesion: 0.13
Nodes (14): compute_profile, extends, layers, attention_k, attention_output, attention_q, attention_v, ctc_head (+6 more)

### Community 80 - "Measured Frontier (accuracy vs storage trade-off)"
Cohesion: 0.18
Nodes (15): Best 5.6× Arm (KD λ=0.1), Accuracy vs Storage — Full LibriSpeech test-clean (2620 utterances), FP32 Baseline (1.93% WER @ 2.374 GB), Full FFN Control (11.32% WER @ 0.813 GB), KD λ=0.1 @ 0.423 GB (19.98% WER), KD λ=0.5 @ 0.423 GB (22.18% WER), LibriSpeech test-clean (2620 utterances), Measured Frontier (accuracy vs storage trade-off) (+7 more)

### Community 81 - "One-Bit ASR Live UI"
Cohesion: 0.25
Nodes (15): Chunked Overlap Streaming Mode, Optional File Check (Upload Recording), How To Test Guide, Optional Human Feedback, Live Microphone Capture Panel, Model and Device Selector, Selected Model Info Panel, One-Bit ASR Live UI (+7 more)

### Community 82 - "test_cluster_resources.py"
Cohesion: 0.16
Nodes (4): _load_start_module(), test_help_does_not_create_venv(), test_port_argument_parsing(), test_usable_models_ignores_missing_and_pointer_files()

### Community 83 - "prefix_beam_search"
Cohesion: 0.21
Nodes (8): ctc_collapse(), greedy_decode(), prefix_beam_search(), test_beam_search_keeps_repeated_label_only_across_blank(), test_beam_search_matches_exhaustive_path_marginals(), test_beam_search_nbest_is_sorted(), test_blank_penalty_changes_greedy_decision(), test_ctc_collapse_removes_repeats_and_blanks()

### Community 84 - "Quantization-Aware Training"
Cohesion: 0.18
Nodes (14): Attention+FFN QAT Arm, Distillation Arm (lambda_kd=0.1), FFN-Only QAT Arm, Attention-Only QAT Arm, Teacher Logits Precomputation Cache, training/resume.py and --resume, BitLinear Layer, Compute Profiles: Local CPU vs Cloud GPU (+6 more)

### Community 85 - "test_hardening.py"
Cohesion: 0.18
Nodes (4): _FakeManager, test_http_auth_and_metrics(), test_user_app_page_served_and_open(), test_ws_rejects_bad_key()

### Community 86 - "load_qat_checkpoint"
Cohesion: 0.14
Nodes (7): main(), _timed_forward(), build_arm(), checkpoint_is_complete(), load_qat_checkpoint(), setup_qat_model(), _sha256()

### Community 87 - "_AiohttpConnection"
Cohesion: 0.14
Nodes (3): _AiohttpConnection, open_connection(), _WebsocketsConnection

### Community 88 - "summarize_results.py"
Cohesion: 0.30
Nodes (10): comparison_section(), eval_of(), full_arm_test_section(), load(), main(), packed_section(), screening_section(), size_table() (+2 more)

### Community 89 - "chunkwise.py"
Cohesion: 0.18
Nodes (6): build_chunkwise_mask(), _causal_conv_forward(), _chunkwise_conv_forward(), _chunkwise_encoder_forward(), test_chunkwise_mask_blocks_padding_keys(), test_chunkwise_mask_pattern()

### Community 90 - "pack_model"
Cohesion: 0.18
Nodes (9): pack_model(), packed_model_size_report(), __init__(), test_pack_model_per_channel_preserves_output(), __init__(), test_pack_model_swaps_only_bitlinear_and_preserves_output(), __init__(), test_packed_model_size_report_counts_storage_not_masters() (+1 more)

### Community 91 - "MicroBatcher"
Cohesion: 0.18
Nodes (5): MicroBatcher, _Request, test_microbatcher_groups_and_maps_results(), batch_fn(), test_microbatcher_propagates_errors_and_keeps_serving()

### Community 93 - "test_evaluate.py"
Cohesion: 0.19
Nodes (5): _Inputs, _StubProcessor, test_evaluate_model_forces_eval_mode_and_restores(), _TinyLogitsModel, _Out

### Community 94 - "normalize_text"
Cohesion: 0.21
Nodes (5): main(), _bootstrap_ci(), main(), _run(), normalize_text()

### Community 95 - "run_session"
Cohesion: 0.23
Nodes (7): _decode_json(), _receive_events(), _round(), run_session(), _timeout_for(), _ServerErrorEvent, _SessionStageError

### Community 96 - "enable_chunkwise_causal"
Cohesion: 0.27
Nodes (9): chunkwise_causal(), disable_chunkwise_causal(), enable_chunkwise_causal(), _encoder_and_convs(), test_chunk_conv_matches_original_within_one_chunk_and_isolates_chunks(), test_chunk_isolation_and_restore(), test_chunkwise_attention_has_no_future_chunk_dependency_even_without_conv(), test_chunkwise_context_manager_toggles_and_gradients_flow() (+1 more)

### Community 97 - "pilot"
Cohesion: 0.17
Nodes (11): extends, eval_every_steps, eval_utterances, max_steps, subset_size, qat, init_checkpoint, pilot (+3 more)

### Community 98 - "test_batching.py"
Cohesion: 0.21
Nodes (3): FakeProcessor, test_batched_forward_matches_single_with_rotary_offsets(), tiny_manager()

### Community 99 - "screen_layer_sensitivity.py"
Cohesion: 0.24
Nodes (5): compare_logits(), decode_all(), forward_all(), main(), wer_cer()

### Community 100 - "build_ctc_train_dataset_from_plan"
Cohesion: 0.20
Nodes (6): _audio_decoder(), build_ctc_train_dataset(), build_ctc_train_dataset_from_plan(), _generator(), _generator(), _decode_audio_soundfile()

### Community 101 - "Benchmark RTF & Latency Figure"
Cohesion: 0.51
Nodes (11): A100 dev-clean Benchmark, Binarization (1-bit), Benchmark RTF & Latency Figure, FP32 Baseline (0.0059 RTF / 0.035 s), Full FFN test-256 (0.0097 RTF / 0.066 s), Median Latency per Utterance (p50, seconds), Mixed FFN test-256 (0.0102 RTF / 0.071 s), QAT Attention (0.0063 RTF / 0.038 s) (+3 more)

### Community 102 - "DataCollatorCTCWithPadding"
Cohesion: 0.20
Nodes (3): collate_attention_mask(), DataCollatorCTCWithPadding, DistillationCollator

### Community 104 - "Strategy A (36 attention + 79 FFN 2-bit)"
Cohesion: 0.20
Nodes (10): 2-bit Attention Screen (policies A/B/C), CTC Error Analysis and Decoder Audit, Final Freeze Results (FP32 1.93% / 2-bit FFN 2.58% / A 2.74%), Short-Utterance Oversampling Pilot, Strategy A (36 attention + 79 FFN 2-bit), AudioWorklet Microphone Capture (320 ms chunks), deploy/models LFS Artifacts, ModelManager (lazy, serialized inference) (+2 more)

### Community 105 - "eval"
Cohesion: 0.20
Nodes (9): compute_profile, eval, config, dataset, decoding, seed, split, subset_size (+1 more)

### Community 106 - "distillation"
Cohesion: 0.20
Nodes (9): compute_profile, distillation, lambda_ctc, lambda_kd, precompute_teacher_logits, teacher, teacher_logits_cache, temperature (+1 more)

### Community 107 - "distillation"
Cohesion: 0.20
Nodes (9): compute_profile, distillation, lambda_ctc, lambda_kd, precompute_teacher_logits, student, teacher, temperature (+1 more)

### Community 108 - "Deploy Artifact Size Breakdown"
Cohesion: 0.36
Nodes (10): Deploy Size (GB), Deploy Artifact Size Breakdown, FP32 Baseline (2.37 GB), FP32 Scales and Biases, Full Mixed FFN, 17 FP32 (1.09 GB), Non-Quantized FP Parameters, Packed 1-bit Weights, QAT Attention+FFN with KD 0.1 (0.42 GB) (+2 more)

### Community 109 - "Distillation Training Loss (CTC + KD)"
Cohesion: 0.31
Nodes (10): QAT Attention Module, CTC Loss, Distillation Training Loss (CTC + KD), QAT FFN Module, Training Loss Curves Figure, Knowledge Distillation Loss (KD), KD Weight (lambda_kd), Quantization-Aware Training (QAT) (+2 more)

### Community 110 - "Full test-clean WER by arm"
Cohesion: 0.47
Nodes (10): Full test-clean WER by arm, FP32 baseline (1.93% WER), Full FFN control (11.32% WER), Mixed FFN, 17 FP32 (5.46% WER), QAT attention (4.49% WER), QAT attention+FFN (20.50% WER), QAT+KD 0.1 (19.98% WER), QAT+KD 0.5 (22.18% WER) (+2 more)

### Community 111 - "_send_stream"
Cohesion: 0.20
Nodes (6): audio_timeline_latency(), iter_audio_chunks(), pacing_offsets(), _send_stream(), test_audio_timeline_latency_fast_feed_and_realtime(), test_pacing_offsets_realtime_and_fast_feed()

### Community 112 - "StageTap"
Cohesion: 0.22
Nodes (3): StageTap, hook(), _unwrap()

### Community 114 - "StreamingSession (2.0 s windows / 0.5 s overlap)"
Cohesion: 0.22
Nodes (9): Live Browser Streaming Research Interface, Streaming Evaluation (results/streaming_eval_cpu.json), Full-Utterance Final Refinement, StreamingSession (2.0 s windows / 0.5 s overlap), Word-Overlap Merge and Stable-Prefix Commit, Streaming Settings Panel (chunk/window/overlap), CTC Loss and Greedy Decoding, Optional Streaming ASR (+1 more)

### Community 115 - "PTQ vs QAT WER Bar Chart (dev-clean)"
Cohesion: 0.58
Nodes (9): attention+FFN quantization scope, attention-only quantization scope, dev-clean (256 utterances), FFN-only quantization scope, PTQ vs QAT WER Bar Chart (dev-clean), FP32 Baseline (2.02% WER), Post-Training Quantization (PTQ, no retraining), Quantization-Aware Training (QAT, 1875 steps) (+1 more)

### Community 116 - "aggregate_sessions"
Cohesion: 0.25
Nodes (5): aggregate_sessions(), build_result(), new_session_row(), test_aggregate_sessions_flattens_update_intervals(), test_new_session_row_and_result_schema()

### Community 118 - "_default_model_id"
Cohesion: 0.22
Nodes (6): transcribe_file(), version(), _default_model_id(), _git_sha(), _package_version(), test_default_model_prefers_robust_v3_when_installed()

### Community 119 - "quantization"
Cohesion: 0.25
Nodes (7): compute_profile, extends, quantization, exclude_layers, scale, ste, ste_clip

### Community 120 - "Where the 593.4M Parameters Live — FFN is 68%"
Cohesion: 0.57
Nodes (8): Attention q/k/v/out (17.0%), Convs / Norms / Other (15.0%), FFN In Layer (34.0%, ~201.7M), FFN Out Layer (33.9%, ~201.2M), FFN Share of Parameters (68%), Where the 593.4M Parameters Live — FFN is 68%, Feature Projection + CTC Head (0.1%), 593.4M Total Parameters

### Community 121 - "Streaming HTTP/WebSocket API"
Cohesion: 0.32
Nodes (8): Streaming HTTP/WebSocket API, CPU Fallback Validation, Live Streaming ASR Demo, Local-Only Human Feedback Form, Offline File Transcription Check, One-Bit ASR Live Research Demo UI, Selected Model Card Sidebar, Reference Transcript WER/CER Panel

### Community 122 - "main"
Cohesion: 0.29
Nodes (3): main(), _model_values(), _run_session()

### Community 123 - "Symmetric 2-bit Weight Quantizer (four signed levels)"
Cohesion: 0.29
Nodes (7): Symmetric 2-bit Weight Quantizer (four signed levels), Layer Sensitivity Screen (one-layer PTQ), per_output_channel_mean_abs Scaling, Binary Weight Packing and Storage Accounting, Binary Weight Quantization (Wb = sign(W)), Post-Training Quantization (1-bit PTQ), Per-Tensor Scale alpha = mean(|W|) (XNOR-Net)

### Community 124 - "PBS 8x A100-80GB Cluster Execution Layer"
Cohesion: 0.29
Nodes (7): Changelog / Version History, Kaggle Execution Pipeline (Tesla T4), check_cluster_resources.py (PBS preflight), PBS 8x A100-80GB Cluster Execution Layer, Cluster Python Environment (torch 2.11.0+cu126), PBS Job Scripts, pick_gpu.sh (GPU selection and reservation)

### Community 125 - "Pinned Evaluation Protocol (greedy CTC, fixed 256-utterance dev subset)"
Cohesion: 0.29
Nodes (7): DevWERCallback (best-checkpoint selection), Mixed-Precision FFN (79 BitLinear + 17 FP32 exclusions), Agent Rules (measure, never fabricate, one change at a time), Pinned Evaluation Protocol (greedy CTC, fixed 256-utterance dev subset), Layer Replacement Mechanism (nn.Linear to BitLinear), LibriSpeech Dataset, Real-Time Factor (RTF)

### Community 126 - "quantization"
Cohesion: 0.29
Nodes (6): compute_profile, extends, quantization, scale, ste, ste_clip

### Community 127 - "conftest.py"
Cohesion: 0.38
Nodes (3): _deterministic(), linear(), weight()

### Community 129 - "qat_ffn_mixed_full Arm"
Cohesion: 0.47
Nodes (6): qat_ffn_mixed_2bit_full Arm, qat_ffn_control_full Arm, qat_ffn_mixed_full Arm, attn_2bit Baseline Dev Comparison (n=128), Full Arms Test Comparison (n=256), Full Arms Test Comparison (n=2620)

### Community 130 - "Chunked Streaming vs Full Decode Bar Chart"
Cohesion: 0.67
Nodes (6): Chunked Streaming vs Full Decode Bar Chart, 4.45 s Audio Sample, Character Error Rate (CER), Chunked Streaming Decode (2 s chunks, 0.5 s overlap), Full Utterance Decode, Word Error Rate (WER)

### Community 131 - "test_robustness_gates.py"
Cohesion: 0.60
Nodes (4): evaluate_gates(), _conds(), test_all_gates_pass_for_ideal_values(), test_gate_failures_and_missing_conditions_fail_closed()

### Community 132 - "_compare"
Cohesion: 0.67
Nodes (5): _compare(), _time_axis(), test_compare_aligns_feature_extractor_channel_time_layout(), test_compare_aligns_hidden_time_axis_and_reports_first_frame(), test_compare_trims_misaligned_common_region_without_claiming_equality()

### Community 133 - "build_training_arguments"
Cohesion: 0.33
Nodes (4): build_training_arguments(), resolve_warmup_steps(), test_gradient_checkpointing_flag_is_respected(), test_training_arguments_save_steps_and_limit()

### Community 134 - "qat_ffn_mixed_2bit.yaml"
Cohesion: 0.40
Nodes (4): compute_profile, extends, quantization, bits

### Community 136 - "attn_2bit_A_per_channel.yaml"
Cohesion: 0.50
Nodes (3): extends, quantization, scale

### Community 137 - "distill_attn_ffn_kd01.yaml"
Cohesion: 0.50
Nodes (3): distillation, lambda_kd, extends

### Community 139 - "wait_for_attention_pilots.sh"
Cohesion: 0.83
Nodes (3): preflight(), run_pilot(), wait_for_attention_pilots.sh script

### Community 140 - "wait_for_attn_2bit_A_full.sh"
Cohesion: 0.83
Nodes (3): ready(), run(), wait_for_attn_2bit_A_full.sh script

### Community 141 - "wait_for_attn_2bit_pilots.sh"
Cohesion: 0.83
Nodes (3): preflight(), run_pilot(), wait_for_attn_2bit_pilots.sh script

### Community 142 - "wait_for_ffn_2bit_full.sh"
Cohesion: 0.83
Nodes (3): preflight(), run_job(), wait_for_ffn_2bit_full.sh script

### Community 143 - "Deep Dive Teaching Guide"
Cohesion: 1.00
Nodes (3): Deep Dive Teaching Guide, Experiment Log, Planning: Living Research History

## Knowledge Gaps
- **88 isolated node(s):** `onebit-asr`, `A100 dev-clean Benchmark`, `AudioWorklet Microphone Capture (320 ms chunks)`, `Microphone Session Controls and Transcript Panel`, `CTC Error Analysis and Decoder Audit` (+83 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1264 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **28 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `kaggle/kernel.py script kernel` connect `kaggle/kernel.py script kernel` to `json`?**
  _High betweenness centrality (0.019) - this node is a cross-community bridge._
- **What connects `onebit-asr`, `A100 dev-clean Benchmark`, `AudioWorklet Microphone Capture (320 ms chunks)` to the rest of the system?**
  _88 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `argparse` be split into smaller, more focused modules?**
  _Cohesion score 0.07247223845704266 - nodes in this community are weakly interconnected._
- **Why does `ModelManager` connect `ModelManager` to `argparse`, `create_app`, `robustness_eval.py`, `test_batching.py`, `jiwer`, `run_streaming_app.py`, `main`, `json`, `main`, `MicroBatcher`, `._forward_single`, `normalize_text`?**
  _High betweenness centrality (0.018) - this node is a cross-community bridge._
- **Should `kernel.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08874912648497554 - nodes in this community are weakly interconnected._
- **Why does `Optional Streaming ASR` connect `StreamingSession (2.0 s windows / 0.5 s overlap)` to `Streaming HTTP/WebSocket API`, `pathlib`?**
  _High betweenness centrality (0.016) - this node is a cross-community bridge._
- **Should `replace_linears` be split into smaller, more focused modules?**
  _Cohesion score 0.06531204644412192 - nodes in this community are weakly interconnected._