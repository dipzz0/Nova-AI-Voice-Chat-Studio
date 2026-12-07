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

| No. | Section | What You'll Learn | Quick Jump |
| :-: | :--- | :--- | :-: |
| 1 | **Project Overview** | Vision, zero-API architecture, Drive persistence, and ideal use cases | [Jump →](#-project-overview) |
| 2 | **Key Features** | Dual-mode UI, streaming voice pipeline, speaker lock, and multi-session sync | [Jump →](#-key-features) |
| 3 | **System Architecture** | End-to-end flow from browser mic/VAD to Colab T4 GPU and Google Drive | [Jump →](#-system-architecture) |
| 4 | **Complete Tech Stack** | Compact breakdown of frontend, backend, AI models, CUDA libs, and storage | [Jump →](#-complete-tech-stack) |
| 5 | **Telemetry & Execution Pipeline** | Tracked latency fields and single-GPU concurrency model | [Jump →](#-telemetry--execution-pipeline) |
| 6 | **Quick-Solve Control Panel** | Colab launcher buttons: Health Check, Auto-Fix, Link Refresh, and Reset | [Jump →](#-quick-solve-control-panel) |
| 7 | **Quick Start Guide** | Step-by-step setup to launch Nova Studio on Google Colab T4 GPU | [Jump →](#-quick-start-guide) |
| 8 | **Studio Panel Buttons & Settings** | Complete guide to every UI button, drawer setting, voice, persona, and shortcut | [Jump →](#-studio-panel-buttons--settings) |
| 9 | **Google Drive Storage & Guardrails** | Drive directory layout, input/output filters, and frontend XSS safety | [Jump →](#-google-drive-storage--guardrails) |
| 10 | **Troubleshooting & FAQ** | Solutions for Colab disconnects, tunnel drops, mic errors, and port locks | [Jump →](#-troubleshooting--faq) |
| 11 | **License** | MIT License and upstream model weights notice | [Jump →](#-license) |

---

## 🌟 Project Overview

**Nova Studio** is a full-stack conversational AI studio designed to deliver a responsive, natural, **voice-first and text-synchronized AI assistant** on a free **Google Colab T4 GPU** — without paid LLM, STT, or TTS API keys.

### Why Nova Studio?

- **Zero External AI API Costs:** Speech-to-Text (`Whisper large-v3-turbo`), reasoning (`Qwen3.5-4B`), Voice Synthesis (`Kokoro-82M`), and Speaker Verification (`3D-Speaker CAM++`) all run inside your dedicated Colab GPU session.
- **Voice & Chat Unified in One Workspace:** Start a hands-free conversation in **Voice Orb Mode**, switch seamlessly to **Chat Mode** to type or read longer replies, and click **🔊 Listen** on any message without losing conversation context.
- **Built for Ephemeral Cloud Runtimes:** Google Colab sessions reset after idle periods. Nova Studio caches all models, CUDA wheels, chat sessions, voiceprints, and logs in **Google Drive**, while the **Quick-Solve Control Panel** restores dependencies and tunnels in seconds.
- **Privacy & Control First:** Your voiceprint (`voiceprint.npy`), conversations (`sessions.json`), and telemetry logs (`traces.jsonl`) stay inside your private Google Drive folder (`MyDrive/AI_Voice_Assistant`) and can be exported or wiped anytime with one click.

> [!TIP]
> **Ideal For:** Developers building open-weight voice agents, learners practicing English speaking or technical interviews using **Coach** / **Tutor** personas, and builders experimenting with streaming STT → LLM → TTS pipelines on a single 15 GB T4 GPU.

---

## ✨ Key Features

| Category | Feature | Description |
| :--- | :--- | :--- |
| **Dual Interface** | **Voice Orb + Chat Modes** | Switch seamlessly between an animated reactive Voice Orb and a ChatGPT-style feed with shared history. |
| **Streaming Audio** | **Sentence-Level Kokoro TTS** | Streams tokens from `Qwen3.5-4B` and synthesizes each sentence immediately for low time-to-first-audio. |
| **Natural Barge-In** | **Instant Interrupt (`Esc` / Voice)** | Speaking while Nova talks—or pressing `Esc`—stops Web Audio playback and cancels the active backend turn. |
| **Speaker Security** | **3D-Speaker CAM++ Voice-Lock** | Enrolls a 3-second voiceprint and checks cosine similarity before transcribing audio. |
| **Client-Side VAD** | **Silero Neural VAD** | Detects speech boundaries and filters silence in the browser before sending 16 kHz WAV audio. |
| **Session Management** | **Multi-Session Sidebar** | Create, switch, rename, delete, export (`.txt`), clear current chat, or wipe all Drive data. |
| **Observability** | **Live Telemetry + JSONL Logs** | Tracks `stt_ms`, `llm_ttft_ms`, `tok_per_sec`, `tts_first_ms`, `total_ms`, and `guardrail` events per turn. |
| **Colab Automation** | **Quick-Solve Control Panel** | Hidden-code Form view (`cellView: "form"`) with one-click diagnostics, auto-setup, and tunnel retries. |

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

| Layer | Technology / Model | Runtime / Config | Role |
| :--- | :--- | :--- | :--- |
| **Frontend UI** | HTML5 + CSS3 + Vanilla JS | Embedded single-file + Canvas Orb | Voice Orb, Chat feed, Sidebar & Settings |
| **Browser Audio & VAD** | `vad-web@0.0.31` + `ort-web@1.22.0` | Client WASM + Web Audio API | Speech detection, mute/barge-in, WAV playback |
| **Public Tunnel** | `cloudflared` (`linux-amd64`) | Quick Tunnel + stdout drain thread | Exposes `127.0.0.1:8000` via HTTPS / WSS |
| **Backend Server** | `FastAPI` + `Uvicorn` + `websockets` | Async `/ws/voice` + 3 executors | UI serving, WebSocket frames & session API |
| **Speech-to-Text (STT)** | `faster-whisper-large-v3-turbo` | CTranslate2 (`cuda`, `int8`, ~1.51 GB) | 16 kHz English STT + silence/phantom filter |
| **Language Model (LLM)** | `Qwen3.5-4B-GGUF` (`Q4_K_M`) | `llama-cpp-python` (CUDA, ~2.55 GB) | Streaming reply generation (`n_ctx=8192`) |
| **Text-to-Speech (TTS)** | `Kokoro-82M v1.0` (`kokoro-onnx`) | `onnxruntime-gpu` (`CUDA`) + `espeak-ng` | Real-time US/UK English sentence synthesis |
| **Speaker Verification** | `3D-Speaker CAM++` (`voxceleb_16k`) | `sherpa-onnx` (`cpu`, ~28 MB) | Cosine-similarity Voice-Lock verification |
| **CUDA System Libs** | `nvidia-cublas-cu12` + `ffmpeg` | `/etc/ld.so.conf.d/` + `ldconfig` | CUDA shared library & audio support |
| **Colab Control Panel** | `ipywidgets` + Colab Form View | `cellView: "form"` | Hidden-code 4-button diagnostics & launcher |
| **Drive Persistence** | Google Drive (`AI_Voice_Assistant`) | JSON + `.npy` + `.jsonl` | Stores models, wheels, chats & voiceprint |

---

## 📊 Telemetry & Execution Pipeline

Every turn logs timing and guardrail metadata to `logs/traces.jsonl` and updates **Studio Settings → Live Telemetry**.

### Tracked Telemetry Fields

| Field | Unit | Description |
| :--- | :---: | :--- |
| `stt_ms` | `ms` | Whisper `large-v3-turbo` transcription latency (`0` in Chat mode). |
| `llm_ttft_ms` | `ms` | Time-To-First-Token from `Qwen3.5-4B`. |
| `llm_ms` | `ms` | Total streaming LLM generation duration. |
| `tokens_out` / `tok_per_sec` | `int` / `tok/s` | Output token count and generation throughput. |
| `tts_first_ms` | `ms` | Time to synthesize the first playable Kokoro audio chunk. |
| `total_ms` | `ms` | End-to-end turn completion latency. |
| `voice_lock_sim` | `0.0–1.0` | Cosine similarity score against enrolled `voiceprint.npy`. |
| `guardrail` / `status` | `string` | `ok`, `too_long`, `prompt_injection`, `repetition_cut`, `ignored_speaker`, or `filtered_empty_stt`. |

### Single-GPU Concurrency Model

```mermaid
flowchart LR
    WS["Asyncio WebSocket Loop"] --> E1["gpu_executor (1 worker): Whisper STT + Qwen LLM"]
    WS --> E2["tts_executor (1 worker): Kokoro ONNX GPU"]
    WS --> E3["spk_executor (1 worker): CAM++ CPU"]
    E1 -->|Sentence Queue| E2
```

Dedicated single-worker `ThreadPoolExecutor` queues keep CUDA memory predictable on a **15 GB T4 GPU** while overlapping **LLM token streaming** and **Kokoro TTS synthesis**.

---

## Quick-Solve Control Panel

Step 2 uses Colab Form View (`cellView: "form"`) to hide notebook code behind a 4-button operational dashboard:

| Button | Action | When to Use |
| :--- | :--- | :--- |
| **🩺 Health Check** | Checks T4 GPU (`nvidia-smi`), Drive mount, `cloudflared`, `libcublas.so.12`, GPU RAM models, Port `8000`, packages, and all 5 cached models. | Verify readiness or inspect missing items after a VM reset. |
| **🚀 Auto-Fix & Launch** | Mounts Drive, downloads missing models, installs packages / CUDA `ldconfig` / wheels, warms up models, starts Uvicorn, and launches `cloudflared` (3x retry). | Primary launch button (runs automatically on Step 2 play). |
| **🔗 Refresh Link** | Kills stale `cloudflared` processes and generates a new `trycloudflare.com` URL in ~2–3 seconds **without reloading GPU models**. | Use if the link expires or fails to open while runtime is active. |
| **🧹 Reset Server** | Cleanly stops `_voice_server` (`should_exit` + `force_exit`), kills tunnels, and waits for Port `8000` release without crashing Colab. | Use if Port `8000` needs a clean restart. |

---

## 🚀 Quick Start Guide

1. **Open the Notebook:** Click **Open In Colab** above (or upload `Nova_AI_Voice_Chat_Studio.ipynb`).
2. **Select GPU Runtime:** Go to `Runtime → Change runtime type → Hardware accelerator → T4 GPU`.
3. **Run Step 1 *(First Time Only)*:** Click ▶ on **Step 1** to mount Drive and cache models under `MyDrive/AI_Voice_Assistant/models/`. *(Skipped automatically later.)*
4. **Run Step 2:** Click ▶ on **Step 2** to mount Drive, configure the VM (~30s on a fresh VM), warm up models, and generate the **🚀 Open Nova Studio** link.
5. **Open Studio:** Open the link, allow microphone access, and click **Start Call** (or switch to **💬 Chat**).

> [!NOTE]
> Google Colab free VMs disconnect after extended inactivity and assign a fresh VM when you return. Simply click ▶ on **Step 2** once — your Drive models, chat history, and voiceprint stay safe.

---

## 🎙️ Studio Panel Buttons & Settings

### 1. Top Bar & Workspace Buttons

| Button / Control | Location | Function |
| :--- | :--- | :--- |
| **`☰` / `✕`** | Top Left / Sidebar | Toggle the multi-session conversation sidebar open or collapsed. |
| **Status Chip (`● Voice Lock`)** | Top Left | Green dot indicates live WebSocket connection; label shows `Voice Lock: ON` or `OFF`. |
| **`🎙️ Voice` / `💬 Chat`** | Top Center | Switch between Voice Orb Mode and ChatGPT-style Text Mode (pauses active call on Chat switch). |
| **Persona Dropdown (`#personaSelect`)** | Top Right | Switch AI personality (`✨ Companion`, `🎯 Coach`, or `💻 Tutor`). |
| **`CC`** | Top Right | Toggle live user & AI captions below the Voice Orb ON/OFF. |
| **`🔊` / `🔇`** | Top Right | Toggle spoken Kokoro TTS replies ON/OFF in Voice Mode (turning OFF stops playback). |
| **`⚙️`** | Top Right | Slide open or close the **Studio Settings & Telemetry** drawer. |

### 2. Voice Orb, Chat & Sidebar Buttons

| Button / Control | Mode / Location | Function |
| :--- | :--- | :--- |
| **`Start Call` / `End Call`** | Voice Mode | Initializes browser Silero VAD + WebSocket and starts/stops hands-free voice chat. |
| **`🎙️` / `🔇` (Mute)** | Voice Mode | Mutes/unmutes your mic during an active call (`Space` shortcut). |
| **`✋` (Interrupt)** | Voice Mode | Stops AI audio playback immediately and cancels the active backend reply (`Esc` shortcut). |
| **`Send` / `Enter`** | Chat Mode | Sends typed text over WebSocket silently (unless you click **🔊 Listen**). |
| **`🔊 Listen`** | Chat Assistant Bubble | Synthesizes and plays that specific assistant reply using the selected Kokoro voice & speed. |
| **`＋ New Conversation`** | Left Sidebar | Creates a fresh conversation session and switches to it. |
| **`⋮` (`Rename` / `Delete`)** | Sidebar Session Item | Context menu to rename (`✏️ Rename`) or delete (`🗑️ Delete`) any chat session. |
| **`⬇️ Export Transcript (.txt)`** | Sidebar Footer | Downloads the active chat session as `nova_chat_<id>.txt`. |
| **`🧹 Clear Current Chat`** | Sidebar Footer | Clears messages in the currently active session while keeping other sessions intact. |
| **`🔥 Wipe All Drive Data`** | Sidebar Footer | Permanently deletes all sessions, `voiceprint.npy`, and `traces.jsonl` from Google Drive. |

### 3. Studio Settings Drawer (`⚙️`)

| Setting | Range / Options | Default | Purpose |
| :--- | :--- | :--- | :--- |
| **Orb Visual Theme** | `🌊 Ocean Cyan`, `🌌 Aurora Violet`, `🌿 Emerald Pulse`, `🌅 Sunset Amber` | `🌊 Ocean Cyan` | Changes the animated canvas orb color palette across idle/listen/speak states. |
| **Nova Voice** | `af_heart`, `af_bella`, `af_nova`, `bf_emma`, `am_michael`, `am_adam`, `bm_george` | `af_heart` | Selects US (`en-us`) or British (`en-gb`) Kokoro TTS voice profile. |
| **Voice Speed** | `0.85x` – `1.25x` (`0.05` step) | `1.0x` | Controls Kokoro speech playback speed. |
| **🎙️ Lock Voice (3s)** | 3-second mic capture (`startVoiceEnroll`) | Unenrolled | Records 3s of your speech to save `voiceprint.npy` in Drive; changes to `🔄 Re-Lock (3s)`. |
| **🔓 OFF / 🔒 ON** | Toggle (`toggleVoiceLock`) | `🔓 OFF` | Enables/disables speaker verification before Whisper STT runs. |
| **Strictness** | `0.20` – `0.65` (`0.05` step) | `0.38` | Cosine-similarity threshold; higher values require a closer voice match. |
| **📊 Live Telemetry** | Auto-updated read-only box | Waiting | Displays `STT`, `LLM 1st tok`, `tok/s`, `TTS`, `Total`, `Guard`, and `Mode` per turn. |

### 4. AI Personas, Kokoro Voices & Keyboard Shortcuts

| Persona | Behavior Style |
| :--- | :--- |
| **✨ Companion** *(Default)* | Warm, upbeat, conversational friend with concise natural replies. |
| **🎯 Coach** | English speaking & interview coach offering smoother phrasing tips and follow-ups. |
| **💻 Tutor** | Technical & study buddy explaining concepts with intuition and crisp spoken examples. |

| Voice ID | Profile | Accent |
| :--- | :--- | :--- |
| `af_heart` *(Default)* | Female — Heart (Warm & Friendly) | US English (`en-us`) |
| `af_bella` | Female — Bella (Expressive) | US English (`en-us`) |
| `af_nova` | Female — Nova (Bright) | US English (`en-us`) |
| `bf_emma` | Female — Emma | British English (`en-gb`) |
| `am_michael` | Male — Michael (Warm) | US English (`en-us`) |
| `am_adam` | Male — Adam | US English (`en-us`) |
| `bm_george` | Male — George | British English (`en-gb`) |

| Shortcut | Context | Action |
| :--- | :--- | :--- |
| `Space` | Active Voice Call | Mute / Unmute microphone |
| `Esc` | AI Speaking | Interrupt AI audio & cancel active turn |
| `Enter` | Chat Input Focused | Send chat message |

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

### Safety & Privacy Guardrails

| Layer | Protection Mechanism |
| :--- | :--- |
| **Input Guardrails** | Rejects audio clips longer than `20.0s` (`too_long`) and filters prompt-injection attempts (`prompt_injection`). |
| **STT Hallucination Filter** | Drops silence (`rms < 0.008`, `peak < 0.035`), high `no_speech_prob` (`> 0.65`), low `avg_logprob` (`< -1.15`), and phantom YouTube phrases. |
| **Output Hygiene** | Strips URLs, markdown characters, and non-ASCII noise; redacts `sk_`/`hf_`/`ghp_` key patterns; cuts repetition loops (`repetition_cut`). |
| **XSS Protection** | Chat bubbles, captions, and session titles render strictly via `.innerText`. |

---

## 🛠️ Troubleshooting & FAQ

| Issue | Root Cause | Resolution |
| :--- | :--- | :--- |
| **Drive asks to mount again after returning later** | Colab disconnects idle free VMs and assigns a fresh runtime. | Click ▶ on **Step 2** once; cached models and history remain intact in Drive. |
| **Cloudflare link did not appear** | Temporary Cloudflare quick-tunnel hiccup or stale tunnel process. | Click **🔗 Refresh Link** in the Control Panel (auto-retries 3x without reloading models). |
| **`Mic or VAD error` in browser** | Mic permission blocked, CDN failed to load, or WebSocket disconnected. | Allow mic access in browser site settings, run **🩺 Health Check**, or click **🔗 Refresh Link** and reload the page. |
| **GPU not detected** | Colab runtime set to CPU. | Go to `Runtime → Change runtime type → T4 GPU`, then run **Step 2**. |
| **Port 8000 stuck after manual interrupt** | Previous server thread still closing. | Click **🧹 Reset Server**, then **🚀 Auto-Fix & Launch**. |

---

## 📄 License

Licensed under the [MIT License](LICENSE).  
Upstream model weights remain governed by their respective licenses (`Qwen`, `Whisper`, `Kokoro`, and `3D-Speaker`).
