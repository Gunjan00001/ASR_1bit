import json
from pathlib import Path

from transformers import AutoConfig, Wav2Vec2Processor

from onebit_asr.serving.manager import ModelManager, ServingError

ROOT = Path(__file__).resolve().parent.parent


def test_frontend_assets_are_present():
    for name in ("index.html", "styles.css", "app.js", "audio-worklet.js"):
        path = ROOT / "frontend" / name
        assert path.is_file(), name
        assert path.stat().st_size > 100
    html = (ROOT / "frontend/index.html").read_text()
    assert "/static/app.js" in html
    assert "Start recording" in html
    assert "chunked-overlap" in html.lower() or "streaming" in html.lower()


def test_deploy_packages_have_config_and_tokenizer():
    for model_id in ("ffn2bit", "strategy_a", "fp32"):
        path = ROOT / "deploy/models" / model_id
        assert (path / "metadata.json").is_file()
        assert (path / "config.json").is_file()
        assert (path / "vocab.json").is_file()
        config = AutoConfig.from_pretrained(path)
        processor = Wav2Vec2Processor.from_pretrained(path)
        assert config.pad_token_id == 0
        assert processor.tokenizer.pad_token_id == 0
        meta = json.loads((path / "metadata.json").read_text())
        assert meta["id"] == model_id
        assert meta["full_test_wer"] is not None
        assert meta["artifact_bytes"] > 0


def test_sha256_checksums_are_recorded():
    for model_id in ("ffn2bit", "strategy_a", "fp32"):
        lines = (ROOT / "deploy/models" / model_id / "SHA256SUMS").read_text().splitlines()
        assert lines
        assert any(len(line.split()[0]) == 64 for line in lines)


def test_lfs_pattern_is_configured():
    attrs = (ROOT / ".gitattributes").read_text()
    assert "deploy/models/**/*.safetensors" in attrs
    assert "filter=lfs" in attrs


def test_model_manager_metadata_and_unknown_model():
    manager = ModelManager(device="cpu")
    ids = [m["id"] for m in manager.available_models()]
    assert ids[:3] == ["ffn2bit", "strategy_a", "fp32"]
    meta = manager.public_metadata("strategy_a")
    assert meta["artifact_bytes"] == 989716588
    assert meta["full_test_wer"] == 0.027369902617163724
    # availability depends on whether release weights were fetched into this
    # checkout; the fetch/verify path is covered by tests/test_fetch_models.py
    assert isinstance(meta["artifact_available"], bool)
    try:
        manager.public_metadata("not-a-model")
    except ServingError:
        pass
    else:
        raise AssertionError("unknown model should raise")


def test_fp32_marked_unavailable_without_local_weights(tmp_path):
    package = tmp_path / "fp32"
    package.mkdir()
    (package / "metadata.json").write_text(json.dumps({
        "id": "fp32", "kind": "fp32", "model_id": "example/fp32",
        "display_name": "FP32 reference", "artifact_bytes": 123,
    }))
    manager = ModelManager(deploy_root=tmp_path, device="cpu")
    assert manager.public_metadata("fp32")["artifact_available"] is False
    (package / "model.safetensors").write_bytes(b"weights")
    manager = ModelManager(deploy_root=tmp_path, device="cpu")
    assert manager.public_metadata("fp32")["artifact_available"] is True


def test_user_app_http_streaming_and_audio_context_resume():
    html = (ROOT / "frontend/user.html").read_text()
    # HTTP fallback for tunnels/proxies without WebSocket upgrade support.
    assert 'get("transport") === "http"' in html
    assert "connectHttpStream" in html
    assert "/api/stream/chunk" in html
    # AudioContext must be created/resumed before awaiting microphone access,
    # otherwise Chrome may keep it suspended and the AudioWorklet never runs.
    create_at = html.index("new AC({ sampleRate: 16000")
    await_mic_at = html.index("await navigator.mediaDevices.getUserMedia")
    assert create_at < await_mic_at
    assert 'if (ctx.state === "suspended") resumePromise = ctx.resume()' in html
    assert "Microphone is not producing audio" in html


def test_user_app_connects_microphone_source_to_audio_worklet():
    html = (ROOT / "frontend/user.html").read_text()
    # Without source.connect(worklet) the AudioWorklet never receives audio
    # and live sessions send zero chunks.
    assert "source.connect(worklet);" in html
    assert html.index("source.connect(worklet);") < html.index("worklet.connect(sink);")


def test_user_app_live_streaming_defaults_and_bounded_batches():
    html = (ROOT / "frontend/user.html").read_text()
    # Recommended noise-robust profile is the default on /app.
    assert '<option value="ffn2bit_robust_v3">' in html
    # HTTP tunnel fallback caps each POST to a fixed number of worklet chunks
    # and uses the real context sample rate.
    assert "httpQueue.splice(0, maxParts)" in html
    assert "const maxParts = httpStopping ? 10 : 6;" in html
    assert 'sample_rate: String(sampleRate)' in html
    assert 'left_s: "0.4", right_s: "0.16"' in html


def test_user_app_raw_microphone_capture_and_device_selector():
    html = (ROOT / "frontend/user.html").read_text()
    worklet = (ROOT / "frontend/audio-worklet.js").read_text()
    # Browser voice processing can distort live speech; capture raw audio.
    assert "echoCancellation: false" in html
    assert "noiseSuppression: false" in html
    assert "autoGainControl: false" in html
    assert 'id="micDevice"' in html
    assert "refreshMicDevices" in html
    # Downmix all input channels instead of only channel 0.
    assert "for (let c = 0; c < channels; c += 1)" in worklet
    assert "sample /= channels" in worklet


def test_live_capture_and_defaults_are_universal_local_and_remote():
    app_js = (ROOT / "frontend/app.js").read_text()
    index_html = (ROOT / "frontend/index.html").read_text()
    user_html = (ROOT / "frontend/user.html").read_text()
    worklet = (ROOT / "frontend/audio-worklet.js").read_text()
    # Both /app transports use the lighter CPU-friendly live context.
    assert user_html.count('left_s: "0.4", right_s: "0.16"') >= 2
    # Research demo (/): raw capture, microphone selector, robust default.
    assert 'id="micSelect"' in index_html
    assert 'id="windowInput"' in index_html and 'value="1.0"' in index_html
    assert 'id="overlapInput"' in index_html and 'value="0.4"' in index_html
    assert 'id="rightInput"' in index_html and 'value="0.16"' in index_html
    assert "echoCancellation: false" in app_js
    assert "noiseSuppression: false" in app_js
    assert "autoGainControl: false" in app_js
    assert "state.source.connect(state.worklet)" in app_js
    assert "refreshMicDevices" in app_js
    assert 'm.id === "ffn2bit_robust_v3"' in app_js
    assert "state.micDeviceId" in app_js
    # shared worklet downmixes all channels for both local and remote modes.
    assert "sample /= channels" in worklet


def test_research_demo_supports_api_key_and_accurate_live_defaults():
    index_html = (ROOT / "frontend/index.html").read_text()
    app_js = (ROOT / "frontend/app.js").read_text()
    user_html = (ROOT / "frontend/user.html").read_text()
    assert 'id="apiKeyInput"' in index_html
    assert 'const keyedFetch' in app_js
    assert 'keyedFetch("/api/models")' in app_js
    assert 'keyedFetch("/api/transcribe"' in app_js
    assert 'params.set("api_key", apiKey)' in app_js
    assert 'initialParams.get("api_key")' in app_js
    assert 'Pause detected — still listening' in app_js
    assert 'Pause detected — still listening' in user_html
