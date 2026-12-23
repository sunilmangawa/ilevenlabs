# ilevenlabs

A local-first AI voice studio web application inspired by [debpalash/VoiceStudio](https://github.com/debpalash/VoiceStudio) and modern creator studios like ElevenLabs.

## Architecture

- **Frontend (`frontend/`)**: **Astro 5** static-first multi-page application with inlined CSS, frosted glassmorphism theme (dark obsidian & light glass toggle), GPU-composited parallax motion, glassy SVG icons, and WCAG AA/AAA accessibility.
- **Audio DSP Engine (`rust-dsp/`)**: Zero-dependency **Rust** library compiled to `wasm32-unknown-unknown` (`29 KB` `.wasm`) performing waveform peak extraction, vocal mastering (EQ, soft-clip limiter, loudness normalization), feedback comb reverb, RMS dBFS metering, live formant vocal preview synthesis, and PCM16 WAV encoding right in the browser.
- **Backend (`backend/`)**: Hardened **Django 6 + Django REST Framework** API serving:
  - Voice library, **Instant Voice Cloning (IVC)** with consent check, and **Voice Design**
  - Text-to-Speech generation with real 24 kHz PCM16 WAV synthesis & waveform peaks
  - **OpenAI & VoiceStudio-compatible** `POST /api/v1/audio/speech`
  - **AI Dubbing** multilingual timeline projects
  - **Live Dictation & Transcription** archiving
  - **Audiobook Composer** with runtime estimation
  - **Sound Effects Generator** (procedural WAV foley & ambience)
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
