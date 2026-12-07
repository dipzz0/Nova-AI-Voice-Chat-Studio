<div align="center">

# ✨ Nova Studio — Real-Time AI Voice & Chat Assistant

**An open-source, low-latency, dual-mode (Voice Orb + Full Chat) AI Assistant powered by open-weights models on Google Colab (T4 GPU) with persistent Google Drive storage and a 1-Click Quick-Solve Control Panel.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dipzz0/Nova-AI-Voice-Chat-Studio/blob/main/Nova_AI_Voice_Chat_Studio.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20WebSocket-009688?logo=fastapi&logoColor=white)
![Whisper](https://img.shields.io/badge/STT-Whisper%20large--v3--turbo-10a37f)
![LLM](https://img.shields.io/badge/LLM-Qwen3.5--4B%20GGUF-6366f1)
![TTS](https://img.shields.io/badge/TTS-Kokoro--82M%20ONNX-38bdf8)
![License](https://img.shields.io/badge/License-MIT-22c55e)

</div>

---

## 📖 Table of Contents

1. [Overview](#-overview)
2. [Key Features](#-key-features)
3. [System Architecture & Flow Diagrams](#-system-architecture--flow-diagrams)
4. [Tech Stack & Model Specifications](#-tech-stack--model-specifications)
5. [Real-Time Turn Sequence & Telemetry](#-real-time-turn-sequence--telemetry)
6. [Quick-Solve Control Panel](#-quick-solve-control-panel)
7. [Quick Start Guide](#-quick-start-guide)
8. [Studio Controls, Voices & Personas](#-studio-controls-voices--personas)
9. [Google Drive Storage & Security Guardrails](#-google-drive-storage--security-guardrails)
10. [Troubleshooting & FAQ](#-troubleshooting--faq)
11. [License](#-license)

---

## 🌟 Overview

**Nova Studio** brings a ChatGPT-Voice-style conversational experience to a free **Google Colab T4 GPU** using 100% open-weights models — with **zero external LLM/TTS API keys required**.

Everything runs inside your own Colab GPU runtime and persists across sessions via **Google Drive**:
- **Voice Orb Mode:** Hands-free natural conversation with browser-side neural VAD, real-time animated orb themes, live captions, and instant barge-in interruption.
- **Full Chat Mode:** Clean multi-session text interface synchronized with Voice Mode, including on-demand **🔊 Listen** playback on assistant messages.
- **1-Click Quick-Solve Launcher:** Hidden-code Colab Form UI (`cellView: "form"`) with automated Drive mounting, dependency repair, GPU model caching, and 3x-retry Cloudflare tunneling.

---

## ✨ Key Features

| Category | Capability | Details |
| :--- | :--- | :--- |
| **Dual Workspace** | **Voice Orb + Chat Modes** | Switch seamlessly mid-conversation; messages sync automatically across both modes. |
| **Low-Latency Voice** | **Streaming LLM + Sentence TTS** | Streams tokens from `Qwen3.5-4B` and dispatches sentence-level chunks to `Kokoro-82M` for early audio playback. |
| **Smart Barge-In** | **Instant Interrupt (`Esc` / Speech)** | Speaking during AI playback immediately stops browser audio buffers and cancels the active server turn. |
| **Voice Security** | **3D-Speaker CAM++ Voice-Lock** | 3-second voice enrollment verifies speaker cosine similarity before transcribing audio. |
| **Browser VAD** | **Silero Neural VAD (`@ricky0123/vad-web`)** | Filters non-speech noise client-side before sending 16 kHz WAV audio over WebSocket. |
| **Multi-Session** | **Sidebar History + Context Menu** | Create, switch, rename, delete, export (`.txt`), clear chat, or wipe all Drive user data. |
| **Observability** | **Live Telemetry + JSONL Traces** | Logs `stt_ms`, `llm_ttft_ms`, `tok_per_sec`, `tts_first_ms`, `total_ms`, and `guardrail` events to Drive. |
| **Colab UX** | **Quick-Solve Control Panel** | Interactive buttons for Diagnostics, Auto-Fix & Launch, 2s Link Refresh, and Safe Server Reset. |

---

## 🏗️ System Architecture & Flow Diagrams

### High-Level Architecture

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
        MOD["models/ (~4.1 GB cached)"]
        SESS["history/sessions.json"]
        VP["voiceprint.npy"]
        LOGS["logs/traces.jsonl"]
    end

    Browser <==>|"WSS / HTTPS"| Tunnel
    Tunnel <==>|"127.0.0.1:8000"| API
    Colab <--> Drive
```

### Real-Time Voice & Text Turn Sequence

```mermaid
sequenceDiagram
    actor User
    participant Browser as Browser (Silero VAD + AudioCtx)
    participant WS as FastAPI WebSocket (/ws/voice)
    participant Pipe as STT -> Guardrails -> LLM -> TTS
    participant Drive as Google Drive

    User->>Browser: Speaks naturally into microphone
    Browser->>Browser: Silero VAD detects speech start/end
    alt AI is currently speaking
        Browser->>WS: Send {"type": "interrupt"}
        Browser->>Browser: Stop active AudioBufferSourceNodes
    end
    Browser->>WS: Send utterance_meta JSON + 16 kHz WAV bytes
    WS->>Pipe: Optional CAM++ Speaker Embedding check
    alt Unknown speaker (sim < threshold)
        Pipe-->>WS: status: "ignored_speaker"
        WS-->>Browser: Return to "Listening..."
    else Verified speaker / Lock OFF
        Pipe->>Pipe: Whisper STT -> Input Guardrails -> Qwen3.5-4B stream
        loop Every token & completed sentence
            Pipe-->>WS: ai_text_delta (live text)
            Pipe->>Pipe: Kokoro TTS synthesizes sentence WAV
            Pipe-->>WS: audio_chunk (Base64 WAV)
            WS-->>Browser: Queue & play seamless Web Audio chunk
        end
        Pipe->>Drive: Save session history + JSONL trace
        WS-->>Browser: ai_text_done + live latency telemetry
    end
```

---

## 🧠 Tech Stack & Model Specifications

| Component | Model / Package | Runtime / Quantization | Approx. Size | Role in Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| **Speech-to-Text (STT)** | `mobiuslabsgmbh/faster-whisper-large-v3-turbo` | CTranslate2 (`int8`, CUDA) | ~1.51 GB | Transcribes 16 kHz English speech with phantom-phrase filtering. |
| **Language Model (LLM)** | `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`) | `llama-cpp-python` (CUDA, `n_ctx=8192`) | ~2.55 GB | Non-thinking streaming conversational generation (`max_tokens=200`). |
| **Text-to-Speech (TTS)** | `Kokoro-82M v1.0` (`kokoro-v1.0.onnx` + `voices-v1.0.bin`) | `onnxruntime-gpu` (`CUDAExecutionProvider`) | Model + Voice Pack | Synthesizes natural US/UK English speech per sentence chunk. |
| **Voice Verification** | `3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx` | `sherpa-onnx` (CPU, 2 threads) | ~28 MB | Computes normalized speaker embeddings for cosine-similarity Voice-Lock. |
| **Client VAD** | `@ricky0123/vad-web@0.0.31` + `onnxruntime-web@1.22.0` | Browser WASM + Web Audio API | CDN | Client-side speech boundary detection & silence suppression. |
| **Backend & Tunnel** | `FastAPI` + `Uvicorn` + `cloudflared` | Async WebSocket + ThreadPoolExecutors | Lightweight | Serves UI, handles binary/JSON frames, and exposes HTTPS/WSS tunnel. |

```mermaid
xychart-beta
    title "Primary Model Storage Footprint in Google Drive (MB)"
    x-axis ["Qwen3.5-4B Q4_K_M", "Whisper large-v3-turbo", "3D-Speaker CAM++"]
    y-axis "Approx Size (MB)" 0 --> 2700
    bar [2550, 1510, 28]
```

---

## 📊 Telemetry & Execution Pipeline

Every turn is instrumented and stored in `logs/traces.jsonl` as well as displayed in the **Studio Settings → Live Telemetry** panel.

### Tracked Telemetry Fields

| Metric Field | Unit | Description |
| :--- | :--- | :--- |
| `stt_ms` | ms | Whisper `large-v3-turbo` transcription time (`0` in text chat mode). |
| `llm_ttft_ms` | ms | Time-To-First-Token from Qwen3.5-4B. |
| `llm_ms` | ms | Total LLM generation duration for the response. |
| `tokens_out` / `tok_per_sec` | tokens / tok/s | Output token count and generation throughput. |
| `tts_first_ms` | ms | Time to synthesize the first playable Kokoro audio chunk. |
| `total_ms` | ms | End-to-end turn completion time. |
| `voice_lock_sim` | float (`0.0–1.0`) | Cosine similarity score against enrolled `voiceprint.npy`. |
| `guardrail` / `status` | string | `ok`, `too_long`, `prompt_injection`, `repetition_cut`, `ignored_speaker`, or `filtered_empty_stt`. |

### Single-GPU Concurrency Model

```mermaid
flowchart LR
    WS["Asyncio WebSocket Loop"] --> E1["gpu_executor (1 worker): Whisper STT + Qwen LLM"]
    WS --> E2["tts_executor (1 worker): Kokoro ONNX GPU"]
    WS --> E3["spk_executor (1 worker): CAM++ CPU"]
    E1 -->|Sentence Queue| E2
```

- Using dedicated single-worker `ThreadPoolExecutor` queues keeps CUDA memory predictable on a **15 GB T4 GPU** while allowing **LLM token streaming** and **Kokoro TTS synthesis** to overlap seamlessly.

---

## 🎛️ Quick-Solve Control Panel

Step 2 uses Colab Form View (`cellView: "form"`) to keep the notebook clean and expose 4 one-click operational buttons:

| Button | Action | When to Use |
| :--- | :--- | :--- |
| **🩺 Health Check** | Inspects NVIDIA T4 GPU (`nvidia-smi`), Google Drive mount, `cloudflared`, `libcublas.so.12`, GPU RAM model state, Port `8000`, Python packages, and all 5 cached model files. | Verify system readiness or diagnose what is missing after a VM reset. |
| **🚀 Auto-Fix & Launch** | Mounts Drive, downloads any missing models, installs missing packages / CUDA `cu12` `ldconfig` / `llama-cpp-python` wheel, initializes `FastAPI` + models, starts `uvicorn`, and opens a Cloudflare tunnel (with **3x automatic retry**). | Primary launch button (also runs automatically when Step 2 starts). |
| **🔗 Refresh Link** | Kills stale `cloudflared` processes and generates a fresh `trycloudflare.com` URL in ~2–3 seconds **without reloading GPU models**. | Use if the tunnel URL drops or fails to load while the runtime is still active. |
| **🧹 Reset Server** | Gracefully stops `_voice_server` (`should_exit` + `force_exit`), terminates tunnels, and waits for Port `8000` to release without crashing the Colab kernel. | Use if Port `8000` becomes unresponsive and needs a clean restart. |

---

## 🚀 Quick Start Guide

1. **Open the Notebook in Google Colab:**  
   Click the **Open In Colab** badge above (or upload `Nova_AI_Voice_Chat_Studio.ipynb`).
2. **Select GPU Runtime:**  
   Go to `Runtime → Change runtime type → Hardware accelerator → T4 GPU`.
3. **Run Step 1 *(First Time Only)*:**  
   Click ▶ on **Step 1** to mount Google Drive and cache all models (~4.1 GB total) under `MyDrive/AI_Voice_Assistant/models/`.  
   *(Subsequent sessions skip downloading automatically if files are already cached.)*
4. **Run Step 2 (Quick-Solve & Launch):**  
   Click ▶ on **Step 2**. It automatically:
   - Mounts Google Drive (`/content/drive`)
   - Installs dependencies & configures CUDA `libcublas.so.12` (~30s on a fresh VM)
   - Loads & warms up Whisper, Qwen3.5-4B, Kokoro, and CAM++
   - Displays the **🚀 Open Nova Studio** link card.
5. **Start Talking or Chatting:**  
   Open the link, allow microphone permission, and tap **Start Call** (or switch to **💬 Chat**).

> **Note on Google Colab Sessions:** Because Colab free VMs are ephemeral, disconnecting or closing the browser for an extended period resets the VM. When you return, simply click ▶ on **Step 2** once — your Drive models and chat history remain intact!

---

## 🎙️ Studio Controls, Voices & Personas

### AI Personas

| Persona | Behavior Style |
| :--- | :--- |
| **✨ Companion** *(Default)* | Warm, upbeat, natural conversational friend. |
| **🎯 Coach** | Friendly English speaking & interview coach with gentle phrasing feedback and follow-ups. |
| **💻 Tutor** | Clear, encouraging coding and technical study buddy with intuitive spoken examples. |

### Available Kokoro Voices & Themes

| Voice ID | Profile | Accent |
| :--- | :--- | :--- |
| `af_heart` *(Default)* | Female — Heart (Warm & Friendly) | US English (`en-us`) |
| `af_bella` | Female — Bella (Expressive) | US English (`en-us`) |
| `af_nova` | Female — Nova (Bright) | US English (`en-us`) |
| `bf_emma` | Female — Emma | British English (`en-gb`) |
| `am_michael` | Male — Michael (Warm) | US English (`en-us`) |
| `am_adam` | Male — Adam | US English (`en-us`) |
| `bm_george` | Male — George | British English (`en-gb`) |

- **Orb Themes:** `🌊 Ocean Cyan`, `🌌 Aurora Violet`, `🌿 Emerald Pulse`, `🌅 Sunset Amber`
- **Voice Speed:** `0.85x` to `1.25x` (`0.05` step)
- **Voice-Lock Strictness:** `0.20` to `0.65` (Default `0.38`)

### Keyboard Shortcuts

| Key | Mode | Action |
| :--- | :--- | :--- |
| `Space` | Voice Call Active | Mute / Unmute microphone |
| `Esc` | Voice Mode | Immediately interrupt AI speech |
| `Enter` | Chat Mode (`#textInput`) | Send message |

---

## 🔒 Google Drive Storage & Security Guardrails

### Drive Folder Layout (Runtime Created)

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

> **Privacy Reminder:** Never commit your Google Drive `history/`, `logs/`, or `voiceprint.npy` files to a public repository. Only `Nova_AI_Voice_Chat_Studio.ipynb` belongs in version control.

### Built-In Guardrails & Safety

| Layer | Protection |
| :--- | :--- |
| **Input Guardrails** | Blocks audio clips longer than `20.0s` (`too_long`) and filters prompt-injection attempts (`prompt_injection`). |
| **STT Silence & Hallucination Filter** | Drops low-energy clips (`rms < 0.008`, `peak < 0.035`), high `no_speech_prob` (`> 0.65`), low `avg_logprob` (`< -1.15`), and common Whisper phantom phrases. |
| **Output Hygiene** | Strips URLs, markdown symbols, non-ASCII noise, redacts accidental `sk_`/`hf_`/`ghp_` key patterns, and cuts repetition loops (`repetition_cut`). |
| **Frontend XSS Protection** | All chat bubbles, captions, and session titles render via `.innerText` rather than raw HTML interpolation. |

---

## 🛠️ Troubleshooting & FAQ

| Issue | Likely Cause | Fix |
| :--- | :--- | :--- |
| **Google Drive asks to mount again after returning later** | Google Colab disconnects idle free VMs and assigns a fresh VM. | Expected Colab security behavior — run **Step 2** once (`▶`); cached models & history stay safe in Drive. |
| **Cloudflare tunnel link didn't appear** | Temporary Cloudflare quick-tunnel edge hiccup or stale tunnel process. | Click **🔗 Refresh Link** in the Control Panel (auto-retries 3 times without reloading models). |
| **`Mic or VAD error` in browser** | Microphone permission denied, CDN blocked, or WebSocket disconnected. | Allow mic access in browser site settings, check `🩺 Health Check`, or click **🔗 Refresh Link** and reload the tab. |
| **GPU not detected** | Colab runtime set to CPU instead of GPU. | Go to `Runtime → Change runtime type → T4 GPU`, then run **Step 2**. |
| **Port 8000 stuck after manual interrupt** | Previous server thread still closing. | Click **🧹 Reset Server**, then **🚀 Auto-Fix & Launch**. |

---

## 📄 License

This project is open-source under the [MIT License](LICENSE).  
Model weights remain subject to their respective upstream licenses (`Qwen`, `Whisper`, `Kokoro`, and `3D-Speaker`).
