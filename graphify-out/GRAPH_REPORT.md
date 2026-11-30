# Graph Report - Asr_1-bit  (2026-11-30)

## Corpus Check
- Large corpus: 388 files · ~3,870,586 words. Semantic extraction will be expensive (many Claude tokens). Consider running on a subfolder.

## Summary
- 1153 nodes · 2444 edges · 86 communities (81 shown, 5 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 198 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Model Packing & Size Accounting
- Streaming API & Entrypoints
- Packed Inference Benchmarking
- Model Card & Research Docs
- Attention Replacement Audit
- Model Inspection & PTQ Checks
- Frontend Live Demo UI
- Quantization Concepts & Deploy
- Attention 2-bit Configs & Sensitivity
- Final 2-bit Model Selection
- QAT Training Orchestration
- Final Evaluation Arms & Benchmarks
- QAT Checkpoint Save & Load
- Distillation & KD Configs
- Distillation Training Script
- Streaming Inference Chunking
- DevWER Callback
- Kaggle Kernel Pipeline
- Research Arms & Changelog
- CTC Decoding Error Analysis
- Checkpoint Resume
- Baseline Eval & Dataset
- Distillation Loss Tests
- Accuracy vs Storage Frontier
- Live UI Panels & Feedback
- Figure Generation
- Latency Benchmark Tests
- Streaming Session & API
- Attention Sensitivity Screening
- PTQ Collapse Diagnosis
- Evaluation Benchmark Module
- Evaluation Test Stubs
- RTF & Latency Benchmarks
- Results Summarization
- Evaluation Protocol & Layer Replacement
- Deploy Size Breakdown
- QAT Modules & Loss Curves
- Full Test WER by Arm
- Cluster Resource Checks
- PTQ vs QAT Dev Comparison
- Data Collators
- Packed Artifact & Serving Stack
- Parameter Distribution Map
- Quantization Math & Packing
- Final Eval Runner
- Layer Sensitivity Screening
- FFN Arm Comparisons
- Streaming Decode Quality
- Quantization Error Analysis
- Short-Utterance Oversampling Comparison
- Research Arm History & Freeze
- Streaming Research Interface
- Demo Inference CLI
- Mic Capture AudioWorklet
- Environment Check
- Model Packaging
- Attention Pilot Watcher
- Attn 2-bit Full Watcher
- Attn 2-bit Pilots Watcher
- FFN 2-bit Watcher
- Research Writing Docs
- Quantization CLI
- VRAM Headroom Tests
- GPU Picker Script
- Infra Failure & Provenance Log
- Package Metadata

## God Nodes (most connected - your core abstractions)
1. `BitLinear` - 57 edges
2. `load_config()` - 35 edges
3. `main()` - 29 edges
4. `main()` - 27 edges
5. `replace_linears()` - 26 edges
6. `quantize_weight()` - 24 edges
7. `init()` - 19 edges
8. `PackedBitLinear` - 19 edges
9. `DevWERCallback` - 19 edges
10. `_fresh_qat_model()` - 19 edges

## Surprising Connections (you probably didn't know these)
- `checkpoints/qat_attn_packed/model_packed.safetensors` --semantically_similar_to--> `2-bit FFN (accuracy winner)`  [INFERRED] [semantically similar]
  kaggle/README.md → deploy/models/ffn2bit/README.md
- `test_distillation_dataset_requires_alignment()` --uses--> `DistillationDataset`  [INFERRED]
  tests/test_distillation.py → src/onebit_asr/training/distillation.py
- `PackedBitLinear` --semantically_similar_to--> `Packed Inference (FP32 Expansion)`  [INFERRED] [semantically similar]
  RESEARCH_REPORT.md → README.md
- `Bit Packing with numpy.packbits` --semantically_similar_to--> `Symmetric Mid-Rise 2-bit Quantizer`  [INFERRED] [semantically similar]
  deepdive.md → EXPERIMENT_LOG.md
- `main()` --uses--> `BitLinear`  [INFERRED]
  kaggle/verify_replacement.py → src/onebit_asr/quantization/bitlinear.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **PTQ Collapse → QAT Recovery Pipeline** — readme_ptq_collapse, readme_qat, readme_bitlinear, readme_ste, readme_fp32_baseline [EXTRACTED 1.00]
- **Mixed-Precision Layer Selection Chain** — readme_ffn_layer_sensitivity, readme_seventeen_layer_exclusion, readme_mixed_precision_ffn, readme_two_bit_ffn, readme_strategy_a [INFERRED 0.85]
- **Packed Artifact Deployment Path** — readme_packed_artifact, readme_packed_inference, readme_size_accounting, results_v2_artifacts, results_final_benchmark [INFERRED 0.90]
- **1-bit QAT Pipeline** — deepdive_bitlinear, deepdive_straight_through_estimator, deepdive_per_tensor_mean_abs_scaling, deepdive_qat, deepdive_ptq [EXTRACTED 1.00]
- **Mixed-Precision Compression Trade-off Study** — deepdive_layer_sensitivity_screen, deepdive_mixed_precision_ffn, experiment_log_2bit_quantizer, experiment_log_attention_mixed_pilots, experiment_log_strategy_a [EXTRACTED 1.00]
- **Honest Measurement and Reproducibility Protocol** — deepdive_wer_cer, deepdive_artifact_size_accounting, deepdive_inference_benchmark, experiment_log_ptq_collapse_diagnostic, planning_compute_profiles [EXTRACTED 1.00]
- **BitLinear QAT Pipeline** — plan_bitlinear, plan_binary_quantization, plan_scaling, plan_ste, plan_qat [EXTRACTED 1.00]
- **Cluster Execution Stack** — cluster_readme_cluster, cluster_readme_pick_gpu, cluster_readme_jobs, cluster_readme_check_resources [EXTRACTED 1.00]
- **Browser Streaming Pipeline** — docs_streaming_audioworklet, docs_streaming_websocket, docs_streaming_modelmanager, docs_streaming_streamingsession, docs_streaming_word_overlap_merge [EXTRACTED 1.00]
- **2-bit Attention QAT Strategy Sweep** — configs_attn_2bit_c_config, configs_attn_2bit_on_2bitffn_a_config, configs_attn_2bit_on_2bitffn_b_config, configs_attn_2bit_a_per_channel_config, configs_attn_2bit_a_short_oversample_config, configs_attn_2bit_c_qat_ffn_mixed_2bit_full_checkpoint [INFERRED 0.85]
- **Attention Layer Sensitivity Sweep (category vs sensitive24)** — configs_attention_v1_cpu16_category_config, configs_attention_v1_cpu16_sensitive24_config, configs_attention_v1_cpu16_category_per_tensor_mean_abs_scaling, configs_attention_v1_cpu16_category_sensitive_layer_exclusion_list [INFERRED 0.80]
- **FP32 Teacher to 1-bit Student Distillation Pipeline** — configs_distill_attn_ffn_config, configs_qat_attn_ffn_config, configs_baseline_wav2vec2_conformer_rope_large_960h, configs_distill_attn_ffn_knowledge_distillation, configs_distill_attn_ffn_ctc_kd_loss, configs_distill_attn_ffn_teacher_logits_cache [EXTRACTED 0.95]
- **QAT Layer-Sensitivity Experiment Matrix** — configs_qat_config, configs_qat_attn_attention_only_arm, configs_qat_attn_ffn_attention_ffn_arm, configs_qat_ffn_ffn_only_arm [EXTRACTED 1.00]
- **Sensitivity-Guided Mixed-Precision FFN Pipeline** — configs_qat_ffn_mixed_mixed_precision_ffn, configs_qat_ffn_mixed_layer_sensitivity_screen, configs_qat_ffn_mixed_fp32_exclusion_list, configs_qat_ffn_mixed_2bit_codebook [INFERRED 0.90]
- **Model Deployment and Artifact Hosting** — deploy_readme_streaming_demo, deploy_models_readme_selected_packages, deploy_readme_lfs_hosting, deploy_models_readme_v2_fallback [EXTRACTED 1.00]
- **Packed-storage deploy models served by ModelManager** — ffn2bit_2bit_ffn, fp32_fp32_reference, strategy_a_strategy_a, ffn2bit_model_manager [EXTRACTED 0.95]
- **Kaggle attention-only QAT run flow** — kaggle_kernel_py, kaggle_verify_replacement, kaggle_vram_headroom_gate, kaggle_train_qat_probe, kaggle_qat_attn_repro, kaggle_qat_attn_packed [EXTRACTED 0.95]
- **Pinned CUDA 13 torch dependency stack** — requirements_main_pins, kaggle_requirements_kaggle_deps, kaggle_constraints_kaggle_torch_pins [EXTRACTED 0.90]
- **ASR Quantization Arm Benchmark Suite** — results_final_benchmark_report, results_final_comparison_dev_n256_report, results_final_comparison_test_n256_report, results_final_comparison_test_n2620_report, attn_2bit_a_final_n256_attn_2bit_on_2bitffn_a_full [INFERRED 0.85]
- **2-bit Attention Refinement Pilots (per-channel, short oversampling)** — attn_2bit_a_final_n256_attn_2bit_on_2bitffn_a_full, per_channel_confirm_dev256_attn_2bit_a_per_channel_pilot, per_channel_confirm_dev256_attn_2bit_on_2bitffn_a_pilot, short_oversample_pilot_dev256_attn_2bit_a_short_oversample_pilot [INFERRED 0.80]
- **Binarized model variants all slower than FP32** — docs_figures_benchmark_rtf_latency_qat_attention, docs_figures_benchmark_rtf_latency_mixed_ffn_test_256, docs_figures_benchmark_rtf_latency_full_ffn_test_256, docs_figures_benchmark_rtf_latency_qat_attention_ffn, docs_figures_benchmark_rtf_latency_qat_kd_0_1 [INFERRED 0.85]
- **param_map_ffn_composition** — docs_figures_param_map_ffn_in, docs_figures_param_map_ffn_out, docs_figures_param_map_ffn_share [EXTRACTED 1.00]
- **ptq_vs_qat_dev_ptq_qat_comparison** — docs_figures_ptq_vs_qat_dev_figure, docs_figures_ptq_vs_qat_dev_ptq, docs_figures_ptq_vs_qat_dev_qat, docs_figures_ptq_vs_qat_dev_wer [EXTRACTED 1.00]
- **ptq_vs_qat_dev_quant_scope_sweep** — docs_figures_ptq_vs_qat_dev_attention_only, docs_figures_ptq_vs_qat_dev_ffn_only, docs_figures_ptq_vs_qat_dev_attention_ffn, docs_figures_ptq_vs_qat_dev_figure [EXTRACTED 1.00]
- **size_breakdown_qat_variants** — docs_figures_size_breakdown_qat_attention_only, docs_figures_size_breakdown_qat_ffn_only, docs_figures_size_breakdown_qat_attention_ffn_kd [EXTRACTED 1.00]
- **Accuracy comparison of chunked streaming vs full-utterance decoding on a 4.45 s sample** — docs_figures_streaming_demo, docs_figures_streaming_demo_chunked_streaming, docs_figures_streaming_demo_full_utterance, docs_figures_streaming_demo_wer, docs_figures_streaming_demo_cer [EXTRACTED 1.00]
- **Quantization arm comparison on full test-clean** — docs_figures_wer_by_arm_full_test_qat_attention, docs_figures_wer_by_arm_full_test_qat_attention_ffn, docs_figures_wer_by_arm_full_test_qat_kd_05, docs_figures_wer_by_arm_full_test_qat_kd_01, docs_figures_wer_by_arm_full_test_fp32 [INFERRED 0.80]
- **0.423 GB compression experiment set** — docs_figures_wer_vs_size_full_test_qat_0423, docs_figures_wer_vs_size_full_test_kd_lambda_05, docs_figures_wer_vs_size_full_test_kd_lambda_01 [EXTRACTED 1.00]
- **frontend_streaming_streaming_pipeline** — docs_frontend_streaming_live_microphone, docs_frontend_streaming_chunked_overlap_streaming, docs_frontend_streaming_transcript_panel, docs_frontend_streaming_streaming_metrics [INFERRED 0.90]
- **frontend_streaming_model_evaluation** — docs_frontend_streaming_two_bit_ffn_model, docs_frontend_streaming_model_info_panel, docs_frontend_streaming_wer, docs_frontend_streaming_reference_transcript [INFERRED 0.85]
- **frontend_streaming_test_workflow** — docs_frontend_streaming_how_to_test, docs_frontend_streaming_model_device_selector, docs_frontend_streaming_file_check, docs_frontend_streaming_human_feedback [INFERRED 0.80]

## Communities (86 total, 5 thin omitted)

### Community 0 - "Model Packing & Size Accounting"
Cohesion: 0.05
Nodes (71): main(), binary_model_size_report(), build_packed_tensors(), checkpoint_size_bytes(), checkpoint_size_report(), _is_bitlinear(), naive_binary_bytes(), pack_binary_weights() (+63 more)

### Community 1 - "Streaming API & Entrypoints"
Cohesion: 0.06
Nodes (37): FastAPI, main(), run_config(), main(), normalize_text(), create_app(), AudioValidationError, chunk_rms() (+29 more)

### Community 2 - "Packed Inference Benchmarking"
Cohesion: 0.06
Nodes (58): kernel_benchmark(), main(), _timed_forward(), load_packed(), main(), percentile(), Module, Path (+50 more)

### Community 3 - "Model Card & Research Docs"
Cohesion: 0.07
Nodes (52): Selected Checkpoint SHA-256 Hashes, Final Model Card, A100 PBS Cluster Profile, Attention/FFN Quantization Interaction (Open Question), 1-bit Binarization (Wq = alpha·sign(W)), BitLinear Layer, Deployable Model Packages (Git LFS), Knowledge Distillation (lambda_kd) (+44 more)

### Community 4 - "Attention Replacement Audit"
Cohesion: 0.07
Nodes (36): Exactly 96 BitLinear attention-only replacement, main(), main(), Path, sha256(), build_policy(), _category_rows(), estimate_artifact_bytes() (+28 more)

### Community 5 - "Model Inspection & PTQ Checks"
Cohesion: 0.09
Nodes (37): encoder_depth(), main(), Module, main(), build_packed_from_artifact(), main(), categorize(), get_parent_module() (+29 more)

### Community 6 - "Frontend Live Demo UI"
Cohesion: 0.19
Nodes (33): applyTheme(), buildFeedback(), closeSocket(), connectMicrophone(), connectSocket(), copyTranscript(), downloadTranscript(), drawLevel() (+25 more)

### Community 7 - "Quantization Concepts & Deploy"
Cohesion: 0.10
Nodes (29): Deploy Artifact Size Accounting, Bit Packing with numpy.packbits, BitLinear Layer, Chunked Pseudo-Streaming, CTC Loss and Greedy Decoding, FFN Quantization Sensitivity, Inference Benchmark (RTF/Latency), Knowledge Distillation with FP32 Teacher (+21 more)

### Community 8 - "Attention 2-bit Configs & Sensitivity"
Cohesion: 0.12
Nodes (27): Cloud-GPU Compute Profile, Attention V1 CPU16 Category Config, Per-Tensor Mean-Abs Weight Scaling, Sensitive-Layer Quantization Exclusion List, Attention V1 CPU16 Sensitive24 Config, Attn 2-bit Strategy A Per-Channel Scales, Per-Output-Channel Mean-Abs Weight Scaling, attn_2bit_on_2bitffn_A_full Checkpoint (+19 more)

### Community 9 - "Final 2-bit Model Selection"
Cohesion: 0.09
Nodes (27): 2-bit FFN (accuracy winner), Fixed 17 FP32 FFN exclusions, onebit_asr.serving.ModelManager, qat_ffn_mixed_2bit_full_packed_v2 model_packed.safetensors, FP32 reference model, Kaggle torch/torchvision constraint pins, configs/kaggle_effective_attn.yaml, GitHub as source of truth (pinned commit SHA) (+19 more)

### Community 10 - "QAT Training Orchestration"
Cohesion: 0.14
Nodes (24): git_commit(), main(), pkg_version(), resolve_training(), bitlinear_grad_stats(), build_trainer(), build_training_arguments(), extrapolate_training_time() (+16 more)

### Community 11 - "Final Evaluation Arms & Benchmarks"
Cohesion: 0.13
Nodes (26): attn_2bit_on_2bitffn_A_full Arm, attn_2bit_A_per_channel_pilot Arm, attn_2bit_on_2bitffn_A_pilot Arm (per-tensor), attn_2bit_A_final_n256 Test Comparison (n=256), attn_2bit_A_final_n2620 Test Comparison (n=2620), 2-bit FFN Model (1.13 GB), FP32 Reference Model (2.37 GB), Final Benchmark Report (FP32 vs 2-bit FFN vs Strategy A) (+18 more)

### Community 12 - "QAT Checkpoint Save & Load"
Cohesion: 0.18
Nodes (25): load_qat_checkpoint(), Path, save_qat_checkpoint(), setup_qat_model(), _sha256(), _batch(), _fresh_qat_model(), fixture (+17 more)

### Community 13 - "Distillation & KD Configs"
Cohesion: 0.13
Nodes (24): KD-0.1 Distillation Follow-up, Knowledge Distillation Config (Phase 13), CTC + KD Distillation Loss, Precomputed Teacher Logits Cache, FP32 wav2vec2-Conformer RoPE Large Teacher, Attention-Only QAT Arm, Attention+FFN QAT Arm, QAT Config (Phase 11) (+16 more)

### Community 14 - "Distillation Training Script"
Cohesion: 0.16
Nodes (18): dtype, inference_mode, git_commit(), main(), pkg_version(), _probe_distillation_step(), resolve_training(), build_distillation_trainer() (+10 more)

### Community 15 - "Streaming Inference Chunking"
Cohesion: 0.16
Nodes (17): main(), chunk_audio(), greedy_full_utterance(), merge_hypotheses(), device, ndarray, no_grad, StreamingTranscriber (+9 more)

### Community 16 - "DevWER Callback"
Cohesion: 0.19
Nodes (10): DevWERCallback, Path, _State, test_callback_evaluates_final_state_when_not_on_cadence(), test_callback_evaluates_resumed_checkpoint_state(), test_callback_persists_best_and_history_across_resume(), test_callback_rejects_nonpositive_cadence(), test_callback_selects_and_restores_best_state() (+2 more)

### Community 17 - "Kaggle Kernel Pipeline"
Cohesion: 0.35
Nodes (19): cleanup_trainer_checkpoints(), clone_repo(), collect_outputs(), configure_audio_decoder(), gate(), install_dependencies(), log(), log_disk() (+11 more)

### Community 18 - "Research Arms & Changelog"
Cohesion: 0.12
Nodes (19): Attention+FFN QAT Arm, Changelog / Version History, Distillation Arm (lambda_kd=0.1), FFN-Only QAT Arm, Kaggle Execution Pipeline (Tesla T4), Attention-Only QAT Arm, Teacher Logits Precomputation Cache, training/resume.py and --resume (+11 more)

### Community 19 - "CTC Decoding Error Analysis"
Cohesion: 0.19
Nodes (15): confusion_counts(), decode_ids(), forced_alignment(), main(), Tensor, quartile_bins(), ctc_collapse(), greedy_decode() (+7 more)

### Community 20 - "Checkpoint Resume"
Cohesion: 0.16
Nodes (11): Dataset, find_latest_checkpoint(), list_checkpoints(), Path, _make_checkpoint(), Path, test_find_latest_checkpoint_missing_root_returns_none(), test_find_latest_checkpoint_uses_numeric_step_and_skips_incomplete() (+3 more)

### Community 21 - "Baseline Eval & Dataset"
Cohesion: 0.18
Nodes (14): main(), pkg_version(), main(), _audio_decoder(), build_ctc_train_dataset(), build_ctc_train_dataset_from_plan(), _decode_audio_soundfile(), load_dev_subset() (+6 more)

### Community 22 - "Distillation Loss Tests"
Cohesion: 0.18
Nodes (13): distillation_loss(), _Proc, test_collator_pads_teacher_logits_and_mask(), test_distillation_dataset_requires_alignment(), test_kd_is_positive_when_distributions_differ(), test_kd_is_zero_when_student_equals_teacher(), test_lambda_weights_are_applied_exactly(), test_teacher_cache_path_is_deterministic_and_distinct() (+5 more)

### Community 23 - "Accuracy vs Storage Frontier"
Cohesion: 0.18
Nodes (15): Best 5.6× Arm (KD λ=0.1), Accuracy vs Storage — Full LibriSpeech test-clean (2620 utterances), FP32 Baseline (1.93% WER @ 2.374 GB), Full FFN Control (11.32% WER @ 0.813 GB), KD λ=0.1 @ 0.423 GB (19.98% WER), KD λ=0.5 @ 0.423 GB (22.18% WER), LibriSpeech test-clean (2620 utterances), Measured Frontier (accuracy vs storage trade-off) (+7 more)

### Community 24 - "Live UI Panels & Feedback"
Cohesion: 0.25
Nodes (15): Chunked Overlap Streaming Mode, Optional File Check (Upload Recording), How To Test Guide, Optional Human Feedback, Live Microphone Capture Panel, Model and Device Selector, Selected Model Info Panel, One-Bit ASR Live UI (+7 more)

### Community 25 - "Figure Generation"
Cohesion: 0.39
Nodes (13): fig_benchmark(), fig_loss_curves(), fig_param_map(), fig_ptq_vs_qat(), fig_size_breakdown(), fig_streaming(), fig_wer_by_arm(), fig_wer_vs_size() (+5 more)

### Community 26 - "Latency Benchmark Tests"
Cohesion: 0.24
Nodes (8): comparison_table(), _Inputs, _samples(), _StubProcessor, test_benchmark_and_evaluate_and_table(), test_benchmark_model_reports_latency_and_memory(), test_comparison_table_handles_accuracy_only_rows(), _TinyModel

### Community 27 - "Streaming Session & API"
Cohesion: 0.19
Nodes (13): Streaming HTTP/WebSocket API, CPU Fallback Validation, Streaming Evaluation (results/streaming_eval_cpu.json), Full-Utterance Final Refinement, Live Streaming ASR Demo, StreamingSession (2.0 s windows / 0.5 s overlap), Word-Overlap Merge and Stable-Prefix Commit, Local-Only Human Feedback Form (+5 more)

### Community 28 - "Attention Sensitivity Screening"
Cohesion: 0.24
Nodes (10): compare_logits(), forward_all(), main(), no_grad, Tensor, weight_reconstruction_error(), test_binary_weight_has_zero_reconstruction_error(), test_error_is_finite_and_bounded_for_random_weights() (+2 more)

### Community 29 - "PTQ Collapse Diagnosis"
Cohesion: 0.36
Nodes (9): main(), wer_cer(), wer_cer(), normalize_pair(), evaluate_model(), compute_cer(), compute_wer(), count_parameters() (+1 more)

### Community 30 - "Evaluation Benchmark Module"
Cohesion: 0.27
Nodes (10): benchmark_and_evaluate(), Path, write_report(), percentile(), print_summary(), benchmark_model(), _device_of(), device (+2 more)

### Community 31 - "Evaluation Test Stubs"
Cohesion: 0.24
Nodes (5): _Inputs, _Out, _StubProcessor, test_evaluate_model_forces_eval_mode_and_restores(), _TinyLogitsModel

### Community 32 - "RTF & Latency Benchmarks"
Cohesion: 0.51
Nodes (11): A100 dev-clean Benchmark, Binarization (1-bit), Benchmark RTF & Latency Figure, FP32 Baseline (0.0059 RTF / 0.035 s), Full FFN test-256 (0.0097 RTF / 0.066 s), Median Latency per Utterance (p50, seconds), Mixed FFN test-256 (0.0102 RTF / 0.071 s), QAT Attention (0.0063 RTF / 0.038 s) (+3 more)

### Community 33 - "Results Summarization"
Cohesion: 0.44
Nodes (10): comparison_section(), eval_of(), full_arm_test_section(), load(), main(), packed_section(), screening_section(), size_table() (+2 more)

### Community 34 - "Evaluation Protocol & Layer Replacement"
Cohesion: 0.20
Nodes (10): DevWERCallback (best-checkpoint selection), Layer Sensitivity Screen (one-layer PTQ), Mixed-Precision FFN (79 BitLinear + 17 FP32 exclusions), run_final_eval.py, Agent Rules (measure, never fabricate, one change at a time), Pinned Evaluation Protocol (greedy CTC, fixed 256-utterance dev subset), Layer Replacement Mechanism (nn.Linear to BitLinear), LibriSpeech Dataset (+2 more)

### Community 35 - "Deploy Size Breakdown"
Cohesion: 0.36
Nodes (10): Deploy Size (GB), Deploy Artifact Size Breakdown, FP32 Baseline (2.37 GB), FP32 Scales and Biases, Full Mixed FFN, 17 FP32 (1.09 GB), Non-Quantized FP Parameters, Packed 1-bit Weights, QAT Attention+FFN with KD 0.1 (0.42 GB) (+2 more)

### Community 36 - "QAT Modules & Loss Curves"
Cohesion: 0.31
Nodes (10): QAT Attention Module, CTC Loss, Distillation Training Loss (CTC + KD), QAT FFN Module, Training Loss Curves Figure, Knowledge Distillation Loss (KD), KD Weight (lambda_kd), Quantization-Aware Training (QAT) (+2 more)

### Community 37 - "Full Test WER by Arm"
Cohesion: 0.47
Nodes (10): Full test-clean WER by arm, FP32 baseline (1.93% WER), Full FFN control (11.32% WER), Mixed FFN, 17 FP32 (5.46% WER), QAT attention (4.49% WER), QAT attention+FFN (20.50% WER), QAT+KD 0.1 (19.98% WER), QAT+KD 0.5 (22.18% WER) (+2 more)

### Community 38 - "Cluster Resource Checks"
Cohesion: 0.39
Nodes (8): CompletedProcess, decide_ready(), main(), parse_nvidia_smi(), parse_pbsnodes(), parse_qstat_jobs(), parse_size(), _run()

### Community 39 - "PTQ vs QAT Dev Comparison"
Cohesion: 0.58
Nodes (9): attention+FFN quantization scope, attention-only quantization scope, dev-clean (256 utterances), FFN-only quantization scope, PTQ vs QAT WER Bar Chart (dev-clean), FP32 Baseline (2.02% WER), Post-Training Quantization (PTQ, no retraining), Quantization-Aware Training (QAT, 1875 steps) (+1 more)

### Community 40 - "Data Collators"
Cohesion: 0.28
Nodes (4): collate_attention_mask(), DataCollatorCTCWithPadding, Tensor, DistillationCollator

### Community 41 - "Packed Artifact & Serving Stack"
Cohesion: 0.25
Nodes (8): Packed Deploy Artifact (safetensors + manifest), verify_packed_artifact.py, benchmark_packed.py, AudioWorklet Microphone Capture (320 ms chunks), deploy/models LFS Artifacts, ModelManager (lazy, serialized inference), WebSocket /ws/stream, Microphone Session Controls and Transcript Panel

### Community 42 - "Parameter Distribution Map"
Cohesion: 0.57
Nodes (8): Attention q/k/v/out (17.0%), Convs / Norms / Other (15.0%), FFN In Layer (34.0%, ~201.7M), FFN Out Layer (33.9%, ~201.2M), FFN Share of Parameters (68%), Where the 593.4M Parameters Live — FFN is 68%, Feature Projection + CTC Head (0.1%), 593.4M Total Parameters

### Community 43 - "Quantization Math & Packing"
Cohesion: 0.33
Nodes (7): Symmetric 2-bit Weight Quantizer (four signed levels), per_output_channel_mean_abs Scaling, Binary Weight Packing and Storage Accounting, Binary Weight Quantization (Wb = sign(W)), BitLinear Layer, Per-Tensor Scale alpha = mean(|W|) (XNOR-Net), Straight-Through Estimator

### Community 44 - "Final Eval Runner"
Cohesion: 0.48
Nodes (6): build_arm(), checkpoint_is_complete(), git_commit(), main(), device, Path

### Community 45 - "Layer Sensitivity Screening"
Cohesion: 0.48
Nodes (6): compare_logits(), decode_all(), forward_all(), main(), no_grad, Tensor

### Community 46 - "FFN Arm Comparisons"
Cohesion: 0.47
Nodes (6): qat_ffn_mixed_2bit_full Arm, qat_ffn_control_full Arm, qat_ffn_mixed_full Arm, attn_2bit Baseline Dev Comparison (n=128), Full Arms Test Comparison (n=256), Full Arms Test Comparison (n=2620)

### Community 47 - "Streaming Decode Quality"
Cohesion: 0.67
Nodes (6): Chunked Streaming vs Full Decode Bar Chart, 4.45 s Audio Sample, Character Error Rate (CER), Chunked Streaming Decode (2 s chunks, 0.5 s overlap), Full Utterance Decode, Word Error Rate (WER)

### Community 48 - "Quantization Error Analysis"
Cohesion: 0.53
Nodes (5): analyze_weight(), load_state_dict(), main(), Tensor, summarize()

### Community 49 - "Short-Utterance Oversampling Comparison"
Cohesion: 0.67
Nodes (5): main(), rows_from_baseline(), rows_from_pilot(), slice_stats(), summarize()

### Community 52 - "Research Arm History & Freeze"
Cohesion: 0.40
Nodes (5): 2-bit Attention Screen (policies A/B/C), CTC Error Analysis and Decoder Audit, Final Freeze Results (FP32 1.93% / 2-bit FFN 2.58% / A 2.74%), Short-Utterance Oversampling Pilot, Strategy A (36 attention + 79 FFN 2-bit)

### Community 53 - "Streaming Research Interface"
Cohesion: 0.40
Nodes (5): Live Browser Streaming Research Interface, stream_infer.py, CTC Loss and Greedy Decoding, Optional Streaming ASR, Wav2Vec2-Conformer CTC Model

### Community 54 - "Demo Inference CLI"
Cohesion: 0.60
Nodes (4): load_demo(), main(), ndarray, transcribe()

### Community 56 - "Environment Check"
Cohesion: 0.83
Nodes (3): dist_version(), main(), try_import()

### Community 57 - "Model Packaging"
Cohesion: 0.83
Nodes (3): main(), Path, sha256()

### Community 58 - "Attention Pilot Watcher"
Cohesion: 0.83
Nodes (3): preflight(), run_pilot(), wait_for_attention_pilots.sh script

### Community 59 - "Attn 2-bit Full Watcher"
Cohesion: 0.83
Nodes (3): ready(), run(), wait_for_attn_2bit_A_full.sh script

### Community 60 - "Attn 2-bit Pilots Watcher"
Cohesion: 0.83
Nodes (3): preflight(), run_pilot(), wait_for_attn_2bit_pilots.sh script

### Community 61 - "FFN 2-bit Watcher"
Cohesion: 0.83
Nodes (3): preflight(), run_job(), wait_for_ffn_2bit_full.sh script

### Community 62 - "Research Writing Docs"
Cohesion: 1.00
Nodes (3): Deep Dive Teaching Guide, Experiment Log, Planning: Living Research History

### Community 64 - "VRAM Headroom Tests"
Cohesion: 0.67
Nodes (3): vram_headroom(), test_vram_headroom_not_applicable_on_cpu(), test_vram_headroom_pass_and_fail()

## Knowledge Gaps
- **97 isolated node(s):** `pick_gpu.sh script`, `state`, `els`, `onebit-asr`, `Attention/FFN Quantization Interaction (Open Question)` (+92 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **5 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `BitLinear` connect `Packed Inference Benchmarking` to `Model Packing & Size Accounting`, `Attention Replacement Audit`, `Model Inspection & PTQ Checks`, `QAT Training Orchestration`, `QAT Checkpoint Save & Load`, `Layer Sensitivity Screening`, `Attention Sensitivity Screening`?**
  _High betweenness centrality (0.054) - this node is a cross-community bridge._
- **Why does `load_config()` connect `Attention Replacement Audit` to `Model Packing & Size Accounting`, `Packed Inference Benchmarking`, `Model Inspection & PTQ Checks`, `QAT Training Orchestration`, `Final Eval Runner`, `Layer Sensitivity Screening`, `Distillation Training Script`, `Streaming Inference Chunking`, `CTC Decoding Error Analysis`, `Baseline Eval & Dataset`, `Attention Sensitivity Screening`, `PTQ Collapse Diagnosis`, `Quantization CLI`?**
  _High betweenness centrality (0.048) - this node is a cross-community bridge._
- **Why does `kaggle/kernel.py script kernel` connect `Final 2-bit Model Selection` to `Attention Replacement Audit`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **Are the 46 inferred relationships involving `BitLinear` (e.g. with `main()` and `main()`) actually correct?**
  _`BitLinear` has 46 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `main()` (e.g. with `DataCollatorCTCWithPadding` and `DevWERCallback`) actually correct?**
  _`main()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `main()` (e.g. with `DistillationCollator` and `DistillationDataset`) actually correct?**
  _`main()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `pick_gpu.sh script`, `state`, `els` to the rest of the system?**
  _97 weakly-connected nodes found - possible documentation gaps or missing edges._