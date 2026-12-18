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
