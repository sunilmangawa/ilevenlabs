# ilevenlabs

A local-first AI voice studio web application inspired by [debpalash/VoiceStudio](https://github.com/debpalash/VoiceStudio) and modern creator studios like ElevenLabs.

## Architecture

- **Frontend (`frontend/`)**: **Astro 5** static-first multi-page application with inlined CSS, frosted glassmorphism theme (dark obsidian & light glass toggle), GPU-composited parallax motion, glassy SVG icons, and WCAG AA/AAA accessibility.
- **Audio DSP & ASR WASM (`rust-dsp/` + `tinyasr.wasm`)**:
  - `ilevenlabs_dsp.wasm` (`30 KB`): Zero-dependency **Rust** (`wasm32-unknown-unknown`) DSP engine performing waveform peak extraction, vocal mastering, reverb, and RMS dBFS metering.
  - `tinyasr.wasm` (`866 KB`, Apache 2.0 by [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)): On-device **INT4 Zipformer ASR + TinyLID + Silero VAD + TinyPar punctuation** across **75 languages** running 100% client-side in a dedicated Web Worker (auto-transcribes Voice Cloning samples for NeuTTS Mini 1, Dubbing clips, Live Mic, and Audio/Video files without uploading audio).
- **Backend (`backend/`)**: Hardened **Django 6 + Django REST Framework** API with a **scalable multi-tier TTS orchestrator** serving:
  - **NeuTTS Mini 1 Integration** ([neuphonic/neutts](https://github.com/neuphonic/neutts) & [neuphonic/neutts-mini-1](https://huggingface.co/spaces/neuphonic/neutts-mini-1)): Supports on-device `NeuTTSMini` Python runtime (when installed on Linux/macOS/Windows) or direct Space HTTP/SSE API with 24 kHz WAV output, 9 languages, 22 stock voices, and 3–20s zero-shot voice cloning (`sample_file` + `ref_transcript`)
  - **39+ Neural Human Voices** (`edge-tts` across Male, Female, and Kids voices) with exact word-level timestamps (`word_timings`)
  - **Scalable Synthesis Pipeline**: Thread-safe bounded SHA-256 audio cache (`SYNTHESIS_CACHE`), automatic sentence splitting & concurrent chunk synthesis, SSE streaming (`POST /api/generations/stream/`), and async worker pool (`async_mode=true` via `ThreadPoolExecutor`)
  - **OpenAI & VoiceStudio-compatible** `POST /api/v1/audio/speech`
  - **AI Dubbing**, **Live Dictation & Transcription**, **Audiobook Composer**, and **Sound Effects Generator**
  - Optional bridge to a remote `debpalash/VoiceStudio` FastAPI GPU server with automatic fallback

## Quick Start

```bash
chmod +x run_dev.sh
./run_dev.sh
```

Then open **http://127.0.0.1:8000/** (Home), **http://127.0.0.1:8000/studio/** (Full Workbench), or **http://127.0.0.1:8000/api-docs/** (API & Engine Config).

## Security Highlights

- Custom `SecurityHeadersMiddleware` enforcing `Content-Security-Policy` (allowing `'wasm-unsafe-eval'`), `Cross-Origin-Opener-Policy`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`, and `Permissions-Policy`.
- Strict CORS origin allowlist, DRF anonymous rate throttling (`240/min`), 25 MB upload caps, HttpOnly/SameSite cookies, and path-traversal guards on static serving.
- No hardcoded API keys — optional external endpoints/keys are read from environment variables (`VOICESTUDIO_REMOTE_URL`, `ELEVENLABS_API_KEY`, `DJANGO_SECRET_KEY`).

## Build Rust WASM Manually

```bash
rustc --edition=2021 --target wasm32-unknown-unknown --crate-type=cdylib \
  -C opt-level=z -C lto=yes -C panic=abort -C strip=symbols \
  rust-dsp/src/lib.rs -o frontend/public/wasm/ilevenlabs_dsp.wasm
```
