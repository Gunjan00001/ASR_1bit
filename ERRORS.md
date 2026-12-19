# Errors Log

Runtime details (every request, decode fallback, error with traceback) are written to
`logs/app.log` (gitignored; served log file for `scripts/run_streaming_app.py`).

## 2026-12-19 04:15 — M4A file transcription failed (0 words / 100% WER)

- **File:** `C:\Users\Gunjan\Documents\Sound Recordings\Recording.m4a`
  - 320,928 bytes, MP4/AAC, 48 kHz stereo, 12.63 s.
- **Endpoint:** `POST /api/transcribe` (`model_id=ffn2bit`)
- **Frontend symptom:** `File transcription failed: Transcription failed: Could not decode audio: Error opening <_io.BytesIO object at 0x000001E1D076A110>: Format not recognised.`
- **Result before fix:** HTTP 400, no transcript.
- **Root cause:**
  - `src/onebit_asr/serving/audio.py::_decode` decoded all uploads with
    `soundfile.read` (libsndfile only). libsndfile cannot decode M4A/AAC, so every
    M4A upload failed even though the venv already had FFmpeg shared DLLs and
    `torchcodec` installed and capable of decoding the file.
  - `.m4a` was also missing from `SUPPORTED_SUFFIXES`.
  - `/api/transcribe` returned the exception text to the UI but never logged it,
    so the failure was absent from the server logs.
- **Fix:**
  - `serving/audio.py`: added `.m4a` to `SUPPORTED_SUFFIXES`; kept `soundfile`
    as the fast path and added a `torchcodec.decoders.AudioDecoder` fallback for
    both upload bytes and file paths; log the fallback and log both decoder
    failures with traceback.
  - `serving/api.py`: log transcribe requests (filename, content type, size,
    model), successful transcripts, and failures with full traceback; log
    WebSocket errors with traceback.
  - `scripts/run_streaming_app.py`: configure root logging to `logs/app.log`
    (plus console) and route Uvicorn logs there as well.
- **Verification (2026-12-19 04:27):**
  - `pytest tests/test_serving.py -q` -> 11 passed.
  - Re-uploaded `Recording.m4a` to `/api/transcribe` -> HTTP 200 in 13.6 s
    (CPU, audio 12.61 s):
    `hi i am testing this model who thar transmation comes out fine`
  - `logs/app.log` recorded the request, the soundfile->torchcodec fallback
    warning, and the successful transcript.
- **Deployment note (superseded by the 04:49 entry below):** M4A/AAC decoding
  needed `torchcodec` plus FFmpeg shared DLLs in the venv
  (`scripts/setup_windows_ffmpeg.ps1` on Windows).


## 2026-12-19 04:49 — fresh-install M4A still failed (missing torchcodec/system FFmpeg)

- **Environment:** clean Linux venv installed from `pip install -e ".[serve]"` (no
  `torchcodec`, no system FFmpeg/`ffmpeg` binary). `tests/test_serving.py::test_decode_falls_back_to_torchcodec`
  failed with `ModuleNotFoundError: No module named 'torchcodec'`; a real M4A
  upload still returned HTTP 400 because the fallback introduced in `33fce40`
  imported `torchcodec` unconditionally.
- **Root cause:** `torchcodec` is not in the `serve` extra and requires external
  FFmpeg shared libraries on some platforms. The first fix only worked where
  the user's existing Windows venv already had both.
- **Fix (fresh-clone path):**
  - Added **PyAV** (`av`) as a second FFmpeg fallback in
    `serving/audio.py` after `soundfile` → `torchcodec` → `pyav`. PyAV wheels
    bundle FFmpeg libraries, so M4A/AAC decodes on a clean install without
    `torchcodec` or system FFmpeg.
  - Added `av>=12` to the `serve`/`demo` extras, `requirements-demo.txt`, and
    `requirements.txt`.
  - Expanded accepted suffixes and both upload pickers to WAV, FLAC, OGG/Opus,
    MP3, M4A/M4B/MP4/AAC, 3GP/3GA/AMR, WebM, WMA, AIFF.
  - Every decoder failure is logged; a bad file now returns 400 with the
    soundfile/torchcodec/pyav reason and is recorded in `logs/app.log`.
- **Verification (2026-12-19 04:49, this machine, CPU):**
  - `pytest tests/test_serving.py -q` → 13 passed (incl. real AAC/M4A paths: file
    and upload bytes, 48 kHz stereo → 16 kHz mono; forced torchcodec-missing).
  - Live `/api/transcribe` on a real 48 kHz stereo AAC/M4A of dev utterance
    `1988-24833-0026` → HTTP 200 in 9.2 s:
    `ive decided to enlist in the army` (exact reference); `logs/app.log`:
    `Transcribed request ... Recording.m4a`, `Decoded with pyav fallback after
    soundfile error`, `Transcribe ok ... transcript='ive decided to enlist in the army'`.
  - Corrupt `.m4a` → HTTP 400, logged with soundfile/torchcodec/pyav reasons.
- **Deployment note:** no manual FFmpeg setup is required for M4A/AAC anymore;
  `scripts/setup_windows_ffmpeg.ps1` is only needed if you additionally want
  `torchcodec` (e.g. `datasets` audio streaming without `ONEBIT_AUDIO_DECODER=soundfile`).


## 2026-12-19 05:22 — clean-clone / clean-install verification of the real-world fix

- **Environment:** fresh shallow clone of release tag `v2.1.0` (all six LFS
  weights + word LM present with verified sizes), no pre-existing `.venv`, no
  `torchcodec`, no system `ffmpeg`/`ffprobe` on PATH. Launcher invoked with
  Python 3.13 (`PYTHON=$HOME/miniconda3/bin/python ./start.sh --host 127.0.0.1
  --port 7869 --device cpu`); the login node's default `python3` is 3.8 and was
  correctly rejected with the clear "Python >= 3.11 is required" message.
- **Fresh install:** `start.py` created `.venv`, installed `.[serve]` from the
  clone (`av 19.1.0`, `soundfile 0.14.0`, `torch 2.16.0+cu132`,
  `fastapi 0.168.3`, `onebit-asr 2.1.0`) and started the server. `import
  torchcodec` raised `ModuleNotFoundError` — proving decoding used the bundled
  PyAV fallback, not torchcodec/system FFmpeg.
- **Additional bug found while testing PyAV:** packed/interleaved frames
  (e.g. PCM WAV/FLAC via PyAV) arrive as `[1, samples * channels]` rather than
  `[channels, samples]`; the first implementation could turn stereo into double
  length mono. Fixed by reshaping packed frames using the frame channel count,
  and handling unsigned `u8` PCM centering/scale. Covered by
  `tests/test_serving.py::test_pyav_direct_packed_stereo_and_unsigned`.
- **Live checks (final code, clean install, CPU):**
  - `GET /app` -> HTTP 200 (17,064 bytes); `GET /api/version` -> `2.1.0`.
  - `POST /api/transcribe` on real 48 kHz stereo AAC/M4A (`Recording.m4a`,
    43,088 B, 2.595 s) -> HTTP 200, transcript
    `ive decided to enlist in the army` (exact reference). Same exact
    transcript for the same speech transcoded to WebM/Opus, MP3, and FLAC.
  - Corrupt `.m4a` -> HTTP 400 with combined soundfile/torchcodec/pyav reasons.
  - `logs/app.log` records request metadata, `Decoded with pyav fallback after
    soundfile error: ... Format not recognised`, successful transcript, and
    the failure traceback for corrupt input.
  - `/app` model list shows all six packaged profiles available; the external
    FP32 reference is now reported unavailable unless a local checkpoint is
    present (no accidental 2.37 GB Hugging Face download from the UI).
- **Cross-platform launcher:** `start.py` works on Linux/macOS/Windows and
  repairs missing `serve` imports in an existing `.venv`; `start.ps1` provides
  a PowerShell entry point using the Windows `py -3` launcher. It only fetches
  weights when no usable profile is present, so `--minimal` installs are not
  silently expanded. Tests for port parsing, pointer-file detection, help and
  PowerShell script presence are in `tests/test_launcher.py`.
- **Test suite:** `pytest tests/ -q` -> **275 passed**; new coverage includes
  M4A/AAC upload bytes, packed/unsigned PyAV frames, common upload formats
  (M4A/MP4/ALAC/3GP/WebM/Opus/MP3/FLAC/OGG), launcher helpers, and FP32
  availability gating.


## 2026-12-19 17:21 — live recording started but produced 0 chunks / no live transcript

- **Symptom:** On another PC via `/app?transport=http`, pressing **Start recording**
  showed "Listening" but partials never appeared; after **Stop** the transcript
  was empty. Uploading recorded M4A files worked. Server logs showed
  `POST /api/stream/start` 200 followed by `POST /api/stream/stop` with
  `duration=0.00s` and **no** `/api/stream/chunk` requests at all.
- **Root cause:**
  - `frontend/user.html` created `MediaStreamAudioSourceNode` (`source`) and
    `AudioWorkletNode` (`worklet`) but never called `source.connect(worklet)`;
    the worklet never received microphone audio, so its `process()` returned
    early and never posted PCM chunks (affected both WebSocket and HTTP modes).
  - `AudioContext` was also created after `await getUserMedia()`, which Chrome
    can leave suspended after the permission prompt; it is now created/resumed
    synchronously in the click gesture and checked for `running` state.
  - Added a 3.5 s watchdog warning if the worklet produces no chunks.
- **Fix:** connect `source -> worklet -> gain(0) -> destination`; resume
  `AudioContext` in the gesture; show a clear microphone warning if no audio
  arrives. Regression tests assert the connection, call order, HTTP fallback,
  and resume logic.
- **Verification (headless Chrome 159, fake microphone speech, `?transport=http`,
  2026-12-19 17:33):** chunk POSTs `seq=0..7` arrived; partial transcript
  appeared during recording (`ive decided to enlist` at audio 3.2 s); final
  two-pass transcript `ive decided to enlist in the army ...` (speech repeated
  by the looped fake-mic fixture). 279 tests pass.


## 2026-12-19 17:38 — live recording gave bad partial text / stop stuck (looked like 100% WER)

- **Symptom:** Upload worked, live recording over the HTTP tunnel showed delayed,
  noisy partial text (sometimes no useful words) and after pressing Stop the
  page stayed on "Finishing — draining audio..." until the tab was closed.
- **Evidence:** Server log for the 43.5 s live session showed only 6 chunk POSTs
  (`chunks_received=6`, `partial_updates=87`, `finalization_latency_s=36.3`).
  Response gaps grew 1.9 s -> 4.9 s -> 11.4 s -> 23.9 s -> 48.5 s. The final
  offline text (once manually finalized) was partially coherent, while the
  incremental partial text was noisy. A fake-mic clean-speech test gave exact
  final text, confirming the capture path itself was valid.
- **Root causes:**
  1. The HTTP fallback merged *all* queued audio chunks into one request. On
     CPU + tunnel latency the next batch grew with the previous batch time
     (exponential backlog), so partials lagged badly and the Stop drain never
     finished.
  2. `/app` defaulted to the clean-only `ffn2bit` profile and `current_s=0.5`
     with a 0.8 s left / 0.32 s right context. On a noisy live microphone/CPU
     this was both slow (overlapping encoder windows) and much less robust
     than `ffn2bit_robust_v3`.
  3. The frontend hardcoded `sample_rate=16000` instead of sending the actual
     `AudioContext.sampleRate`.
- **Fix:**
  - HTTP fallback sends at most 6 queued chunks per request (10 while
    draining on Stop) instead of the entire backlog.
  - `/app` defaults to `ffn2bit_robust_v3` (recommended noise/reverb profile,
    also best full test-clean); default segment length 1.0 s.
  - HTTP tunnel mode uses lighter partial context (`left_s=0.4`,
    `right_s=0.16`) so incremental encoding keeps pace on CPU; the final is
    still the full offline two-pass transcript.
  - Start/chunk URLs send the real `AudioContext.sampleRate`.
- **Verification (headless Chrome, fake microphone speech):**
  - Local live: partials updated ~1/s (`to enlist in the arm` -> full
    sentence); Stop finalized in ~5 s; final exact repeated sentence.
  - Public tunnel live (`/app?transport=http`): partial `oa ive decided to
    enlist in the army` appeared during speech; Stop at 10 s finalized at 23 s
    with `ive decided to enlist in the army ive decided to enlist in the army`.
  - 280 tests pass.


## 2026-12-19 18:01 — live microphone transcription much worse than uploaded files

- **Symptom:** Live sessions (19.8 s robust_v3: `'hello hello im testing the bebsihte oat o ta ini oked'`,
  19.2 s ffn2bit: `'bli fumilia brething tl hi am i audybun i am destinc toepsaint'`)
  were far less accurate than the same speaker's uploaded M4A recordings.
- **Investigation:** Server received contiguous audio (`chunks_received`
  sequence 0..N, no drops/sequence errors; `duration=19.84s`). The full
  offline-refined final uses the exact same model/decoder path as upload.
  Headless Chrome tests with real speech as a 48 kHz stereo fake microphone
  produced exact transcripts (`ive decided to enlist in the army`), proving
  the WebAudio capture, resampling, HTTP fallback and offline final path are
  sound for clean audio.
- **Likely causes on real microphones:**
  1. `getUserMedia` requested `echoCancellation/noiseSuppression/autoGainControl:
     true`; on some Windows/Chrome audio devices WebRTC voice processing can
     aggressively suppress/gate or distort near-end speech compared with the
     raw audio captured by a voice recorder.
  2. Only channel 0 of the input was captured; stereo/array microphones can
     carry speech on another channel or with phase differences.
  3. Users had no way to see/choose which input device Chrome selected (wrong
     default device is a common Windows issue).
- **Fix:**
  - Capture **raw microphone audio** (`echoCancellation: false`,
    `noiseSuppression: false`, `autoGainControl: false`, channelCount ideal 1);
    the model's feature extractor already normalizes levels (`do_normalize:
    true`).
  - Downmix **all** input channels in `audio-worklet.js` instead of taking only
    channel 0.
  - Added a **Microphone** selector in Options (persists in localStorage, falls
    back to system default if the chosen device disappears) and show the active
    microphone name in the `Listening (...)` status.
  - The UI already defaults to `ffn2bit_robust_v3`; keep that recommendation.
- **Verification (headless Chrome, 48 kHz stereo fake mic, raw constraints):**
  - Track settings confirmed `echoCancellation=false`,
    `noiseSuppression=false`, `autoGainControl=false`, `channelCount=2`;
    worklet downmixed stereo -> mono.
  - Live final transcript: `ive decided to enlist in the army` (exact).
  - 281 tests pass.


## 2026-12-19 18:28 — live capture/settings applied universally (local + tunnel)

- **User test after raw-capture fix:** 22.4 s live session with
  `ffn2bit_robust_v3` produced
  `open the link and wat for ready under options mycrophone pik the correct mike if needed press start recording wat for listening c pw speak then`
  — a close transcript of the read-aloud instructions (mostly pronunciation/
  spelling variants, e.g. `wait`->`wat`, `pick`->`pik`, `CPU`->`c pw`), far
  better than earlier gibberish; an earlier robust_v2 session gave
  `hello hallo im testing the modal hope thoult put is right`.
- **Request:** apply the same live-capture and live-streaming fixes universally
  when users run the model locally, not only on the HTTP tunnel page.
- **Changes:**
  - **Research demo `/` (`frontend/index.html`, `frontend/app.js`):** raw
    microphone constraints (`echoCancellation/noiseSuppression/autoGainControl:
    false`), AudioContext created/resumed synchronously in the click gesture,
    microphone selector with persistence, active microphone shown while
    listening, `source.connect(worklet)` verified, `ffn2bit_robust_v3` default
    when installed, and live defaults `current_s=1.0`, `left_s=0.4`,
    `right_s=0.16`.
  - **`/app` WebSocket local mode:** uses the same lighter live context
    `left_s=0.4/right_s=0.16` as HTTP tunnel mode (raw capture, channel downmix
    and microphone selector were already shared by both transports).
  - **Backend API:** `/api/transcribe`, `/ws/stream` and `/api/stream/start` now
    default to `ffn2bit_robust_v3` when installed (fallback `ffn2bit`) and to
    live defaults `current_s=1.0`, `left_s=0.4`, `right_s=0.16`;
    `/api/version` reports `default_model`, `left_s_default`, `right_s_default`.
  - Shared `audio-worklet.js` channel downmix now serves local WebSocket and
    remote HTTP alike; docs updated for the new universal defaults.
  - **Research demo API key / EOU UX:** `/` now accepts `?api_key=` (stored in
    sessionStorage, stripped from the URL), adds an optional API-key field,
    sends the key on `/api/models`, `/api/metrics`, `/api/transcribe` and the
    WebSocket, and no longer reports "finalizing" on a pause when auto-stop is
    off (also fixed in `/app`). Verified `/` and `/app` local WebSocket live
    flows with raw stereo capture and `ffn2bit_robust_v3`.
- **Verification:** 285 tests pass locally (new tests cover API default-model
  resolution, default live stream config, raw capture/mic selector/connect
  wiring in both frontends, research-demo API-key support and shared downmix).
