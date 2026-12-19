"""FastAPI TTS Warm Server for Qwen-TTS Voice Cloning on RTX 3050 GPU.

Keeps Qwen3TTSModel resident in GPU VRAM (~1.8 GB) to achieve sub-second
sentence synthesis without cold-load overhead.
"""

import argparse
import io
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Bypass transformers huggingface-hub 2.x dependency check
import types
dummy_check = types.ModuleType("transformers.dependency_versions_check")
dummy_check.dep_version_check = lambda *args, **kwargs: None
sys.modules["transformers.dependency_versions_check"] = dummy_check

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

# Ensure repo root in sys.path
_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("TTSServer")

# Triton fix for systems without gcc JIT compiler
try:
    from torch._native.registry import deregister_op_overrides
    deregister_op_overrides(disable_dsl_names=["triton"])
except Exception as e:
    logger.debug("Triton deregister op note: %s", e)

app = FastAPI(title="Qwen-TTS Fast Synthesis Server", version="1.0.0")

# Global model state
_model = None
_model_path: str = os.getenv(
    "QWEN_TTS_MODEL_PATH",
    str(_repo_root.parent / "tts" / "models" / "Qwen3-TTS-12Hz-0.6B-Base"),
)
_device: str = "cuda:0"
_voice_prompt_cache: Dict[Tuple[str, str, bool], Any] = {}
_prompt_lock = threading.Lock()


class SynthesizeRequest(BaseModel):
    text: str
    ref_audio: Optional[str] = None
    ref_audio_path: Optional[str] = None
    ref_text: Optional[str] = None
    language: str = "Russian"
    max_new_tokens: int = 500
    x_vector_only_mode: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repetition_penalty: Optional[float] = None
    subtalker_temperature: Optional[float] = None
    seed: Optional[int] = None


def get_model():
    global _model
    if _model is None:
        from qwen_tts import Qwen3TTSModel

        target_device = _device if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        logger.info("Loading Qwen3TTSModel from %s onto %s (%s)...", _model_path, target_device, dtype)

        torch.set_num_threads(6)
        _model = Qwen3TTSModel.from_pretrained(
            _model_path,
            device_map=target_device,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        logger.info("Qwen3TTSModel loaded and resident in VRAM.")
    return _model


@app.get("/health")
@app.get("/info")
def health_check():
    return {
        "status": "ok",
        "model": "Qwen3-TTS-12Hz-0.6B-Base",
        "device": _device if torch.cuda.is_available() else "cpu",
        "vram_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0,
    }


@app.post("/synthesize")
def synthesize(req: SynthesizeRequest):
    if not req.text or not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    ref_audio = req.ref_audio or req.ref_audio_path or "config/voices/narrator.wav"
    ref_text = req.ref_text or ""

    if not Path(ref_audio).exists():
        ref_audio = "config/reference_voice.wav"
    if not ref_text:
        cand_txt = Path(ref_audio).with_suffix(".txt")
        if cand_txt.exists():
            ref_text = cand_txt.read_text(encoding="utf-8").strip()

    model = get_model()
    ref_audio_resolved = str(Path(ref_audio).resolve())
    cache_key = (ref_audio_resolved, ref_text, bool(req.x_vector_only_mode))

    try:
        with _prompt_lock:
            voice_prompt = _voice_prompt_cache.get(cache_key)
        if voice_prompt is None:
            voice_prompt = model.create_voice_clone_prompt(
                ref_audio=ref_audio_resolved,
                ref_text=ref_text,
                x_vector_only_mode=bool(req.x_vector_only_mode),
            )
            with _prompt_lock:
                _voice_prompt_cache[cache_key] = voice_prompt
            logger.info("Cached voice clone prompt for %s (xvec_only=%s)", Path(ref_audio_resolved).name, req.x_vector_only_mode)

        gen_kwargs: Dict[str, Any] = {
            "non_streaming_mode": True,
            "max_new_tokens": req.max_new_tokens,
        }
        for key in ("temperature", "top_p", "top_k", "repetition_penalty", "subtalker_temperature"):
            val = getattr(req, key)
            if val is not None:
                gen_kwargs[key] = val

        if req.seed is not None:
            torch.manual_seed(req.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(req.seed)

        wavs, sr = model.generate_voice_clone(
            text=req.text.strip(),
            language=req.language,
            voice_clone_prompt=voice_prompt,
            **gen_kwargs,
        )
        waveform = np.asarray(wavs[0], dtype=np.float32).copy()

        # Edge fade on the very first 5ms to avoid click
        fade_samples = min(len(waveform), round(sr * 0.005))
        if fade_samples > 0:
            waveform[:fade_samples] *= np.linspace(0, 1, fade_samples, dtype=np.float32)

        buf = io.BytesIO()
        sf.write(buf, waveform, sr, format="WAV", subtype="PCM_16")
        buf.seek(0)

        return Response(content=buf.read(), media_type="audio/wav")
    except Exception as exc:
        logger.error("Synthesis failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


def main():
    global _model_path, _device
    parser = argparse.ArgumentParser(description="Qwen-TTS Fast Synthesis Server")
    parser.add_argument("--model-path", type=str, default=_model_path)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    _model_path = args.model_path
    _device = args.device

    # Pre-warm model in memory
    get_model()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
