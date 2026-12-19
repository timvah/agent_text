# 🎙️ Qwen-TTS Voice Clone Integration & Future Roadmap

This document outlines the architecture, manual operations, and implementation roadmap for connecting the local **Qwen3-TTS Voice Clone** model to the 60-Minute Video Engine (`agent_text`).

---

## 1. System Inventory & Validated Diagnostics

| Component | Path / Configuration | Status |
| :--- | :--- | :--- |
| **Model Weights** | `/home/timur/projects/tts/models/Qwen3-TTS-12Hz-0.6B-Base` | ✅ Verified (0.6B Base safetensors) |
| **Python Venv** | `/home/timur/projects/tts/qwen-tts/.env` (symlinked as `.venv`) | ✅ PyTorch 2.14, CUDA 13.0, `qwen-tts 0.1.1` |
| **Compute Device** | NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM) | ✅ Active (Inference takes ~1.8 GB VRAM) |
| **Triton / Compiler Fix** | `deregister_op_overrides(disable_dsl_names=['triton'])` | ✅ Mandatory (`gcc` absent, bypasses Triton JIT to SDPA) |
| **Reference Voice** | `config/reference_voice.wav` + `config/reference_voice.txt` | ✅ Leonid Kanevsky sample configured |
| **Reference Triad** | `config/voices/narrator.wav`, `engineer.wav`, `dispatcher.wav` | ✅ Triad structure initialized |
| **Synthesis Verification**| `config/test_synthesis.wav` | ✅ Successfully synthesized on GPU in 2.45s |

---

## 2. Architecture: Why a Warm Local Server?

A full 60-minute video consists of:
* **8 chapters** $\times$ **50–65 sentences** $\approx$ **400–500 audio clips**.
* Cold-loading the model for each clip or chapter takes 5–10 seconds $\rightarrow$ **30–50 minutes wasted on model loading alone**.
* Running a warm local server (FastAPI or Gradio) keeps the model resident in GPU VRAM (~1.8 GB), achieving **sub-second to 1.5s per sentence** synthesis.

```mermaid
flowchart LR
    A["Video Pipeline (src/pipeline.py)"] --> B["VoiceEngine (src/voice_engine.py)"]
    B -->|HTTP POST /synthesize| C["Warm TTS Server (scripts/tts_server.py)"]
    C -->|Qwen3TTSModel on RTX 3050| D["Raw Waveform (24kHz)"]
    D --> B
    B -->|Cosine Fades + EBU R128 (-14 LUFS)| E["Mastered Chapter WAV + Durations JSON"]
```

---

## 3. Manual Operations Guide

### A. How to Launch the Local TTS Server

#### Option 1: Fast Dedicated Server (FastAPI / Uvicorn) — *Recommended*
Uses lightweight HTTP endpoints without web UI overhead:
```bash
/home/timur/projects/tts/qwen-tts/.env/bin/python scripts/tts_server.py \
  --model-path /home/timur/projects/tts/models/Qwen3-TTS-12Hz-0.6B-Base \
  --port 7860 \
  --host 127.0.0.1
```

#### Option 2: Built-in Gradio Demo UI
Provides interactive web browser testing at `http://127.0.0.1:7860`:
```bash
/home/timur/projects/tts/qwen-tts/.env/bin/qwen-tts-demo \
  /home/timur/projects/tts/models/Qwen3-TTS-12Hz-0.6B-Base \
  --port 7860 \
  --ip 127.0.0.1 \
  --no-flash-attn
```

#### Option 3: Run as a Persistent Background Task
To keep the server running in the background across sessions:
```bash
nohup /home/timur/projects/tts/qwen-tts/.env/bin/python scripts/tts_server.py \
  --port 7860 > data/cache/tts_server.log 2>&1 &
```
To stop the server:
```bash
pkill -f "scripts/tts_server.py"
```

---

### B. How to Verify & Health-Check Manually

1. **Check server status:**
   ```bash
   curl -s http://127.0.0.1:7860/health
   # Expected response: {"status": "ok", "model": "Qwen3-TTS-12Hz-0.6B-Base", "device": "cuda:0"}
   ```

2. **Trigger a manual sentence synthesis test via curl:**
   ```bash
   curl -X POST http://127.0.0.1:7860/synthesize \
     -H "Content-Type: application/json" \
     -d '{
       "text": "Внимание. Проверка ручного синтеза голоса.",
       "language": "Russian"
     }' \
     --output data/cache/manual_test.wav
   ```

3. **Inspect the generated audio:**
   ```bash
   ffprobe -hide_banner data/cache/manual_test.wav
   ```

---

### C. How to Configure Cloned Voices

The project supports 3 distinct narrative voices (defined in `.agents/skills/narration-drafter/SKILL.md`):

| Speaker Key | Target Persona | Audio Sample Path | Transcript Path |
| :--- | :--- | :--- | :--- |
| `narrator` | Objective investigator (BBC / Kanevsky) | `config/voices/narrator.wav` | `config/voices/narrator.txt` |
| `character` | First-person engineer on tape recorder | `config/voices/engineer.wav` | `config/voices/engineer.txt` |
| `radio` | Base dispatcher / shortwave radio | `config/voices/dispatcher.wav` | `config/voices/dispatcher.txt` |

To add a new voice:
1. Place a 5–15 second clean WAV clip (mono, 16-bit or 24-bit, no background music) in `config/voices/<name>.wav`.
2. Write the exact spoken transcript of that clip in `config/voices/<name>.txt`.
3. Reference `<name>` in the chapter script or config.

---

### D. How to Run the Pipeline with Local TTS

Once the TTS server is running:

1. **Resume directly from the Voice stage** (skipping re-planning if scripts exist):
   ```bash
   /home/timur/projects/tts/qwen-tts/.env/bin/python src/pipeline.py \
     --project-id <project_id> \
     --resume-from voice
   ```

2. **Run a single chapter dry run:**
   ```bash
   /home/timur/projects/tts/qwen-tts/.env/bin/python -c "
   from src.config_loader import load_settings
   from src.voice_engine import VoiceEngine
   engine = VoiceEngine(load_settings())
   print('VoiceEngine online, server reachable:', engine.is_healthy())
   "
   ```

---

## 4. Implementation Roadmap for the Future

### Phase 1: Dedicated Server Implementation (`scripts/tts_server.py`)
- [ ] Create FastAPI-based server with endpoints:
  - `GET /health` and `GET /info`
  - `POST /synthesize`: accepts `{text, ref_audio, ref_text, language}` and streams PCM/WAV.
- [ ] Add CLI arguments (`--model-path`, `--port`, `--device`, `--dtype`).
- [ ] Include the native Triton op deregistration patch in server startup.

### Phase 2: Upgrading `VoiceEngine` (`src/voice_engine.py`)
- [ ] **Dual Transport Support:**
  - Fast HTTP `POST /synthesize` directly via `requests` (no Gradio client overhead).
  - Fallback to Gradio Client (`/run_voice_clone` or `/synthesize`) if Gradio UI is used.
- [ ] **Dynamic Speaker Routing:**
  - Route sentence synthesis to `config/voices/{speaker}.wav` based on `sentence.speaker`.
  - Fallback to `config/reference_voice.wav` if specific voice sample is missing.
- [ ] **Auto-Launch Option:**
  - If server is down, provide an auto-spawn helper that launches the background daemon automatically.

### Phase 3: Acoustic FX & Foley Integration
- [ ] Connect `foley-sound-designer` cues into pauses between sentences.
- [ ] Implement radio filter (bandpass 300–3400 Hz + subtle tape hiss) for sentences tagged with `speaker: "radio"`.

### Phase 4: Batch Benchmarking & Stress Test
- [ ] Benchmark full 50-sentence chapter synthesis throughput on RTX 3050.
- [ ] Verify GPU VRAM stability (ensure no memory leaks over 8 chapters).
- [ ] Validate EBU R128 compliance across concatenated audio stems.
