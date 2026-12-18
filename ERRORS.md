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
- **Deployment note:** M4A/AAC decoding needs `torchcodec` plus FFmpeg shared
  DLLs in the venv (`scripts/setup_windows_ffmpeg.ps1` on Windows).
