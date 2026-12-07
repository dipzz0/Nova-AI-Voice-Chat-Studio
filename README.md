<div align="center">

# ✨ Nova Studio — Real-Time AI Voice & Chat Assistant

**An open-source, low-latency, dual-mode (Voice Orb + Full Chat) AI Assistant powered entirely by open-weights models on Google Colab (T4 GPU), featuring persistent Google Drive storage and a 1-Click Quick-Solve Control Panel.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dipzz0/Nova-AI-Voice-Chat-Studio/blob/main/Nova_AI_Voice_Chat_Studio.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20WebSocket-009688?logo=fastapi&logoColor=white)
![Whisper](https://img.shields.io/badge/STT-Whisper%20large--v3--turbo-10a37f)
![LLM](https://img.shields.io/badge/LLM-Qwen3.5--4B%20GGUF-6366f1)
![TTS](https://img.shields.io/badge/TTS-Kokoro--82M%20ONNX-38bdf8)
![License](https://img.shields.io/badge/License-MIT-22c55e)

</div>

---

## 📑 Table of Contents

| # | Section | Summary |
| :-: | :--- | :--- |
| 1 | [Overview](#-overview) | Project vision, design philosophy, privacy model, and core use cases |
| 2 | [Key Features](#-key-features) | Dual-mode UI, streaming voice pipeline, speaker lock, and multi-session tools |
| 3 | [System Architecture](#-system-architecture) | High-level end-to-end data flow from browser mic to Colab T4 GPU and Drive |
| 4 | [Complete Tech Stack](#-complete-tech-stack) | Full breakdown of frontend, backend, AI models, runtime libraries, and storage |
| 5 | [Telemetry & Execution Pipeline](#-telemetry--execution-pipeline) | Tracked latency fields and single-GPU concurrency architecture |
| 6 | [Quick-Solve Control Panel](#-quick-solve-control-panel) | One-click Colab launcher, diagnostics, link refresh, and safe server reset |
| 7 | [Quick Start Guide](#-quick-start-guide) | Step-by-step instructions to run Nova Studio on Google Colab |
| 8 | [Studio Controls, Voices & Personas](#-studio-controls-voices--personas) | Available AI personalities, Kokoro English voices, orb themes, and shortcuts |
| 9 | [Google Drive Storage & Guardrails](#-google-drive-storage--guardrails) | Persistent Drive layout, input/output filters, and XSS hygiene |
| 10 | [Troubleshooting & FAQ](#-troubleshooting--faq) | Common Colab runtime, tunnel, and browser mic solutions |
| 11 | [License](#-license) | Open-source MIT license and upstream model weight attribution |

---

## 🌟 Overview

**Nova Studio** is a full-stack conversational AI studio designed to bring a responsive, natural, **voice-first and text-synchronized assistant** to anyone with a free **Google Colab T4 GPU** — without relying on paid LLM, STT, or TTS APIs.

### Why Nova Studio?

- **Zero External AI API Costs:** Every stage of the intelligence pipeline — Speech-to-Text (`Whisper large-v3-turbo`), reasoning (`Qwen3.5-4B`), Voice Synthesis (`Kokoro-82M`), and Speaker Verification (`3D-Speaker CAM++`) — runs locally inside your dedicated Colab GPU session.
- **Voice & Chat Unified in One Workspace:** Start a hands-free conversation in **Voice Orb Mode**, switch seamlessly to **Chat Mode** to read or type detailed messages, and trigger **🔊 Listen** on any reply without losing context.
- **Built for Ephemeral Cloud Runtimes:** Google Colab sessions reset after idle periods, which normally breaks setup workflows. Nova Studio caches all models, wheels, chat sessions, voiceprints, and logs in **Google Drive**, while a **Quick-Solve Control Panel** restores dependencies and tunnels in seconds.
- **Privacy & Control First:** Your voiceprint (`voiceprint.npy`), conversations (`sessions.json`), and JSONL telemetry (`traces.jsonl`) stay inside your private Google Drive folder (`MyDrive/AI_Voice_Assistant`) and can be exported or wiped anytime with one click.

> [!TIP]
> **Ideal For:** Developers building local voice agents, learners practicing English conversation or technical interviews with **Coach** / **Tutor** personas, and researchers experimenting with streaming STT → LLM → TTS pipelines on a single 15 GB T4 GPU.

---

## ✨ Key Features

| Category | Feature | Description |
| :--- | :--- | :--- |
| **Dual Interface** | **Voice Orb + Chat Modes** | Switch instantly between an animated reactive Voice Orb and a ChatGPT-style feed with shared history. |
| **Streaming Audio** | **Sentence-Level Kokoro TTS** | Streams tokens from `Qwen3.5-4B` and synthesizes each sentence immediately for low time-to-first-audio. |
| **Natural Barge-In** | **Instant Interrupt (`Esc` / Voice)** | Speaking while Nova talks—or pressing `Esc`—halts Web Audio playback and cancels the active backend turn. |
| **Speaker Security** | **3D-Speaker CAM++ Voice-Lock** | Enrolls a 3-second voiceprint and checks cosine similarity before transcribing speech. |
| **Client-Side VAD** | **Silero Neural VAD** | Detects speech boundaries and filters background silence directly in the browser before uploading 16 kHz WAV audio. |
| **Session Management** | **Multi-Session Sidebar** | Create, switch, rename, delete, export (`.txt`), clear current chat, or wipe all Drive user data. |
| **Observability** | **Live Telemetry + JSONL Logs** | Measures `stt_ms`, `llm_ttft_ms`, `tok_per_sec`, `tts_first_ms`, `total_ms`, and `guardrail` states per turn. |
| **Colab Automation** | **Quick-Solve Control Panel** | Clean Form-view dashboard (`cellView: "form"`) with automated diagnostics, setup repair, and tunnel retries. |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Browser["Browser Client (HTTPS / WSS)"]
        UI["Dual-Mode UI (Voice Orb + Chat)"]
        VAD["Silero Neural VAD (@ricky0123/vad-web)"]
        WAV["16 kHz WAV Encoder + Web Audio API"]
        UI <--> VAD
        VAD --> WAV
    end

    Tunnel["Cloudflare Quick Tunnel (cloudflared)"]

    subgraph Colab["Google Colab T4 GPU Runtime"]
        API["FastAPI + Uvicorn (127.0.0.1:8000)"]
        WS["WebSocket Handler (/ws/voice)"]
        SPK["Speaker Voice-Lock (3D-Speaker CAM++)"]
        STT["Whisper large-v3-turbo (CUDA int8)"]
        GUARD["Input Guardrails + Injection Filter"]
        LLM["Qwen3.5-4B Q4_K_M (llama-cpp-python CUDA)"]
        CLEAN["Output Cleaner + Repetition Guard"]
        TTS["Kokoro-82M v1.0 (onnxruntime-gpu)"]

        API --> WS
        WS -->|Voice Lock ON| SPK
        SPK -->|Similarity >= Threshold| STT
        WS -->|Voice Lock OFF| STT
        STT --> GUARD
        WS -->|Text Turn| GUARD
        GUARD --> LLM
        LLM -->|Token Stream| CLEAN
        CLEAN -->|Sentence Chunks| TTS
        TTS -->|Base64 WAV| WS
        CLEAN -->|Text Delta| WS
    end

    subgraph Drive["Google Drive (MyDrive/AI_Voice_Assistant)"]
        MOD["models/ (Cached Weights)"]
        SESS["history/sessions.json"]
        VP["voiceprint.npy"]
        LOGS["logs/traces.jsonl"]
    end

    Browser <==>|"WSS / HTTPS"| Tunnel
    Tunnel <==>|"127.0.0.1:8000"| API
    Colab <--> Drive
```

---

## 🧱 Complete Tech Stack

| Layer | Technology / Model | Configuration / Runtime | Approx. Footprint | Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| **Frontend UI** | Single-File HTML5 + CSS3 + Vanilla JS | Responsive Glassmorphism + HTML5 Canvas (`#orbCanvas`) | Embedded | Renders Voice Orb themes, Chat feed, Sidebar sessions, and Settings drawer. |
| **Browser Audio & VAD** | `@ricky0123/vad-web@0.0.31` + `onnxruntime-web@1.22.0` + Web Audio API | Client-side WASM + 16 kHz PCM WAV encoder | CDN | Detects speech activity, handles mic mute/barge-in, and decodes TTS audio chunks. |
| **Public Tunnel** | `cloudflared` (`cloudflared-linux-amd64`) | Ephemeral Quick Tunnel (`trycloudflare.com`) + stdout drain thread | Cached in Drive `bin/` | Exposes Colab localhost `127.0.0.1:8000` securely over HTTPS/WSS. |
| **Backend Server** | `FastAPI` + `Uvicorn` (`ThreadedServer`) + `websockets` | Async WebSocket (`/ws/voice`) + 3 `ThreadPoolExecutor`s | Python pkg | Serves web UI, routes binary/JSON frames, manages turns and session storage. |
| **Speech-to-Text (STT)** | `mobiuslabsgmbh/faster-whisper-large-v3-turbo` | CTranslate2 (`device="cuda"`, `compute_type="int8"`) | ~1.51 GB | Transcribes 16 kHz English audio with RMS silence and phantom-phrase filtering. |
| **Language Model (LLM)** | `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`) | `llama-cpp-python` (`n_ctx=8192`, `n_gpu_layers=-1`, CUDA 13.0 wheel) | ~2.55 GB | Non-thinking streaming response generation (`max_tokens=200`, `temp=0.55`). |
| **Text-to-Speech (TTS)** | `Kokoro-82M v1.0` (`kokoro-onnx`) | `onnxruntime-gpu` (`CUDAExecutionProvider`) + `espeak-ng` | Model + Voice Pack | Synthesizes natural US/UK English WAV audio per completed sentence. |
| **Speaker Verification** | `3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx` | `sherpa-onnx` (`provider="cpu"`, 2 threads) | ~28 MB | Generates normalized speaker embeddings for cosine-similarity Voice-Lock. |
| **CUDA System Libs** | `nvidia-cublas-cu12` + `ffmpeg` + `espeak-ng` | `/etc/ld.so.conf.d/cu12_whisper.conf` + `ldconfig` | Auto-configured | Provides CUDA shared libraries and audio synthesis tooling on Colab VMs. |
| **Colab Control Panel** | `ipywidgets` + Colab Form View (`cellView: "form"`) | Hidden-code notebook interface | Built-in | Provides Health Check, Auto-Fix & Launch, Link Refresh, and Reset Server buttons. |
| **Persistence & Logs** | Google Drive (`/content/drive/MyDrive/AI_Voice_Assistant`) | JSON (`sessions.json`), NumPy (`.npy`), JSONL (`traces.jsonl`) | Drive storage | Retains models, cached wheels, multi-session chats, voiceprint, and traces. |

---

## 📊 Telemetry & Execution Pipeline

Every completed or filtered turn logs structured timing and guardrail metadata to `logs/traces.jsonl` and displays live stats in **Studio Settings → Live Telemetry**.

### Tracked Telemetry Fields

| Field | Type / Unit | Description |
| :--- | :--- | :--- |
| `stt_ms` | `ms` | Whisper `large-v3-turbo` inference latency (`0` in Chat text turns). |
| `llm_ttft_ms` | `ms` | Time-To-First-Token from `Qwen3.5-4B`. |
| `llm_ms` | `ms` | Total streaming LLM generation duration. |
| `tokens_out` / `tok_per_sec` | `int` / `tok/s` | Generated output tokens and streaming throughput. |
| `tts_first_ms` | `ms` | Latency to synthesize the first playable Kokoro audio chunk. |
| `total_ms` | `ms` | End-to-end turn processing latency. |
| `voice_lock_sim` | `float` (`0.0–1.0`) | Cosine similarity score against enrolled `voiceprint.npy`. |
| `guardrail` / `status` | `string` | Turn outcome (`ok`, `too_long`, `prompt_injection`, `repetition_cut`, `ignored_speaker`, or `filtered_empty_stt`). |

### Single-GPU Concurrency Model

```mermaid
flowchart LR
    WS["Asyncio WebSocket Loop"] --> E1["gpu_executor (1 worker): Whisper STT + Qwen LLM"]
    WS --> E2["tts_executor (1 worker): Kokoro ONNX GPU"]
    WS --> E3["spk_executor (1 worker): CAM++ CPU"]
    E1 -->|Sentence Queue| E2
```

Dedicating single-worker `ThreadPoolExecutor` queues keeps CUDA VRAM allocation predictable on a **15 GB T4 GPU** while allowing **LLM token streaming** and **Kokoro sentence synthesis** to overlap cleanly.

---

## Quick-Solve Control Panel

Step 2 uses Colab Form View (`cellView: "form"`) to keep notebook code hidden behind a clean, 4-button operational dashboard:

| Button | Action | When to Use |
| :--- | :--- | :--- |
| **🩺 Health Check** | Inspects T4 GPU (`nvidia-smi`), Google Drive mount, `cloudflared`, `libcublas.so.12`, GPU RAM model state, Port `8000`, Python packages, and all 5 cached model files. | Verify environment readiness or diagnose what needs repair after a VM reset. |
| **🚀 Auto-Fix & Launch** | Mounts Drive, downloads any missing models, installs missing packages / CUDA `ldconfig` / `llama-cpp-python` wheel, loads & warms up models, starts Uvicorn, and launches `cloudflared` (with **3x automatic retry**). | Primary launcher (runs automatically when Step 2 is executed). |
| **🔗 Refresh Link** | Kills stale `cloudflared` processes and creates a fresh `trycloudflare.com` link in ~2–3 seconds **without reloading GPU models**. | Use if the tunnel link drops or fails to open while the runtime is active. |
| **🧹 Reset Server** | Cleanly stops `_voice_server` (`should_exit` + `force_exit`), kills tunnels, and waits for Port `8000` to close without crashing the Colab kernel. | Use if Port `8000` needs a clean restart. |

---

## 🚀 Quick Start Guide

1. **Open the Notebook:** Click the **Open In Colab** badge at the top (or upload `Nova_AI_Voice_Chat_Studio.ipynb` to Google Colab).
2. **Select GPU Runtime:** Navigate to `Runtime → Change runtime type → Hardware accelerator → T4 GPU`.
3. **Run Step 1 *(First Time Only)*:** Click ▶ on **Step 1** to mount Google Drive and cache all models under `MyDrive/AI_Voice_Assistant/models/`. *(Skipped automatically in future sessions once cached.)*
4. **Run Step 2 (Quick-Solve & Launch):** Click ▶ on **Step 2**. It automatically:
   - Mounts Google Drive (`/content/drive`)
   - Installs dependencies and configures CUDA libraries (~30s on a fresh VM)
   - Loads & warms up Whisper, Qwen3.5-4B, Kokoro, and CAM++
   - Displays the **🚀 Open Nova Studio** card and live URL.
5. **Start Talking or Chatting:** Open the link, grant microphone permission, and tap **Start Call** (or switch to **💬 Chat**).

> [!NOTE]
> Google Colab free VMs disconnect after extended inactivity and assign a fresh VM on return. When reopening the notebook later, simply click ▶ on **Step 2** once — your Drive models, sessions, and voiceprint stay preserved.

---

## 🎙️ Studio Controls, Voices & Personas

### AI Personas

| Persona | Behavior Style |
| :--- | :--- |
| **✨ Companion** *(Default)* | Warm, upbeat, natural conversational friend. |
| **🎯 Coach** | Friendly English speaking & interview coach offering smoother phrasing tips and follow-up questions. |
| **💻 Tutor** | Sharp, encouraging coding and study buddy explaining concepts with clear intuition and spoken examples. |

### Kokoro English Voices & Themes

| Voice ID | Profile | Accent |
| :--- | :--- | :--- |
| `af_heart` *(Default)* | Female — Heart (Warm & Friendly) | US English (`en-us`) |
| `af_bella` | Female — Bella (Expressive) | US English (`en-us`) |
| `af_nova` | Female — Nova (Bright) | US English (`en-us`) |
| `bf_emma` | Female — Emma | British English (`en-gb`) |
| `am_michael` | Male — Michael (Warm) | US English (`en-us`) |
| `am_adam` | Male — Adam | US English (`en-us`) |
| `bm_george` | Male — George | British English (`en-gb`) |

- **Orb Themes:** `🌊 Ocean Cyan` · `🌌 Aurora Violet` · `🌿 Emerald Pulse` · `🌅 Sunset Amber`
- **Voice Speed:** `0.85x` – `1.25x` (`0.05` step)
- **Voice-Lock Strictness:** `0.20` – `0.65` (Default `0.38`)

### Keyboard Shortcuts

| Shortcut | Context | Action |
| :--- | :--- | :--- |
| `Space` | Active Voice Call | Mute / Unmute microphone |
| `Esc` | AI Speaking | Immediately interrupt AI audio & turn |
| `Enter` | Chat Input Focused | Send text message |

---

## 🔒 Google Drive Storage & Guardrails

### Persistent Drive Layout

```text
MyDrive/AI_Voice_Assistant/
├── bin/
│   └── cloudflared                  # Cached tunnel binary
├── wheels/
│   └── llama_cpp_python*.whl        # Cached CUDA wheel
├── models/
│   ├── llm/Qwen3.5-4B-Q4_K_M.gguf
│   ├── tts/{kokoro-v1.0.onnx, voices-v1.0.bin}
│   ├── whisper_turbo/               # Faster-Whisper CTranslate2 files
│   └── speaker_id/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx
├── history/
│   └── sessions.json                # Multi-session chat history
├── logs/
│   └── traces.jsonl                 # Turn-by-turn latency & guardrail logs
└── voiceprint.npy                   # Enrolled user speaker embedding
```

> [!IMPORTANT]
> Never commit your Google Drive `history/`, `logs/`, or `voiceprint.npy` files to a public repository. Keep only `Nova_AI_Voice_Chat_Studio.ipynb` in version control.

### Built-In Safety & Privacy Layers

| Layer | Protection Mechanism |
| :--- | :--- |
| **Input Guardrails** | Rejects voice clips over `20.0s` (`too_long`) and filters prompt-injection attempts (`prompt_injection`). |
| **STT Hallucination Filter** | Drops low-energy silence (`rms < 0.008`, `peak < 0.035`), high `no_speech_prob` (`> 0.65`), low `avg_logprob` (`< -1.15`), and common Whisper phantom phrases. |
| **Output Hygiene** | Strips URLs, markdown characters, and non-ASCII noise; redacts accidental `sk_`/`hf_`/`ghp_` key patterns; cuts repetition loops (`repetition_cut`). |
| **XSS Protection** | Chat bubbles, live captions, and session titles render strictly via `.innerText`. |

---

## 🛠️ Troubleshooting & FAQ

| Issue | Root Cause | Resolution |
| :--- | :--- | :--- |
| **Drive asks to mount again after returning later** | Colab resets idle free VMs and allocates a fresh runtime. | Click ▶ on **Step 2** once; cached models and chat history remain safe in Drive. |
| **Cloudflare link did not appear** | Temporary Cloudflare quick-tunnel hiccup or stale tunnel process. | Click **🔗 Refresh Link** in the Control Panel (auto-retries 3x without reloading models). |
| **`Mic or VAD error` in browser** | Microphone permission blocked, CDN failed to load, or WebSocket disconnected. | Allow mic access in browser settings, run **🩺 Health Check**, or click **🔗 Refresh Link** and refresh the page. |
| **GPU not detected** | Colab runtime set to CPU. | Switch via `Runtime → Change runtime type → T4 GPU`, then run **Step 2**. |
| **Port 8000 stuck after manual interrupt** | Previous server thread still bound. | Click **🧹 Reset Server**, then **🚀 Auto-Fix & Launch**. |

---

## 📄 License

Licensed under the [MIT License](LICENSE).  
Upstream model weights remain governed by their respective licenses (`Qwen`, `Whisper`, `Kokoro`, and `3D-Speaker`).
