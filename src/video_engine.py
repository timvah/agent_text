"""FFmpeg Video Engine with Dynamic Ken Burns, Audio Ducking & Lossless Concatenation.

Features:
- Dynamic 4-motion Ken Burns camera animations:
    - Zoom In (1.0x -> 1.15x toward center)
    - Zoom Out (1.15x -> 1.0x from center)
    - Pan Left to Right (horizontal slide across 16:9 frame)
    - Pan Right to Left (reverse horizontal slide)
- Safe 4K intermediate upscaling filtergraph eliminating memory leak risks
- Voice-activated sidechain ducking (BGM drops ~14dB during voice activity)
- Standardized intermediate rendering (Fixed 30fps CFR, 1920x1080, yuv420p)
- Automatic hardware encoding detection (h264_nvenc with libx264 fallback)
- Chapter-level rendering and lossless master concatenation via concat demuxer
"""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import logging
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import soundfile as sf

from src.aligner import AlignedSegment, ChapterAlignment
from src.drafter import MotionType
from src.plate_compositor import (
    PlateMeta,
    blend_screen,
    draw_radial_glow,
    get_live_film_finish,
    load_plate_meta,
)

logger = logging.getLogger(__name__)

# Cached encoder name
_DETECTED_ENCODER: Optional[str] = None

RENDER_CACHE_VERSION = "v6_hook_fx"
COLOR_OUT_VF = (
    "scale=out_range=tv:out_color_matrix=bt709,"
    "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv,"
    "format=yuv420p"
)
COLOR_OUT_ARGS = [
    "-colorspace", "bt709",
    "-color_primaries", "bt709",
    "-color_trc", "bt709",
    "-color_range", "tv",
    "-pix_fmt", "yuv420p",
]


def get_video_encoder() -> str:
    """Detects available video encoder, prioritizing h264_nvenc over libx264."""
    global _DETECTED_ENCODER
    if _DETECTED_ENCODER is not None:
        return _DETECTED_ENCODER

    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.1:size=64x64:rate=30",
            "-c:v",
            "h264_nvenc",
            "-f",
            "null",
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            logger.info("NVIDIA NVENC hardware encoder detected (h264_nvenc).")
            _DETECTED_ENCODER = "h264_nvenc"
            return "h264_nvenc"
    except Exception as exc:
        logger.debug("NVENC probe check failed: %s", exc)

    logger.info("Falling back to CPU libx264 encoder.")
    _DETECTED_ENCODER = "libx264"
    return "libx264"


def build_ken_burns_filter(
    motion_type: MotionType,
    duration: float,
    fps: int = 30,
    target_res: Tuple[int, int] = (1920, 1080),
) -> str:
    """Builds smooth cosine-eased FFmpeg Ken Burns crop/scale filter (~2.2x faster than 4K swscale).

    Scales to 2560x1440 (or proportional 1.33x canvas), applies cosine-eased subpixel crop
    expressions, and downscales cleanly to target_res.
    """
    total_frames = max(1, int(round(duration * fps)))
    cw = max(target_res[0], int(round(target_res[0] * 4.0 / 3.0)))
    ch = max(target_res[1], int(round(target_res[1] * 4.0 / 3.0)))
    # 1.15x zoom box -> (cw/1.15, ch/1.15); 1.10x pan box -> (cw/1.10, ch/1.10)
    zw = int(round(cw / 1.15)) & ~1
    zh = int(round(ch / 1.15)) & ~1
    dw = cw - zw
    dh = ch - zh

    pw = int(round(cw / 1.10)) & ~1
    ph = int(round(ch / 1.10)) & ~1
    pdw = cw - pw

    ease = f"(0.5*(1-cos(PI*n/{total_frames})))"
    base_scale = f"scale={cw}:{ch}:flags=bicubic:force_original_aspect_ratio=increase,crop={cw}:{ch}"

    if motion_type == "zoom_in":
        motion_crop = (
            f"crop=w={cw}-({dw}*{ease}):"
            f"h={ch}-({dh}*{ease}):"
            f"x=({cw}-out_w)/2:y=({ch}-out_h)/2"
        )
    elif motion_type == "zoom_out":
        motion_crop = (
            f"crop=w={zw}+({dw}*{ease}):"
            f"h={zh}+({dh}*{ease}):"
            f"x=({cw}-out_w)/2:y=({ch}-out_h)/2"
        )
    elif motion_type == "pan_left_to_right":
        motion_crop = (
            f"crop=w={pw}:h={ph}:"
            f"x=({pdw}*{ease}):"
            f"y=({ch}-{ph})/2"
        )
    elif motion_type == "pan_right_to_left":
        motion_crop = (
            f"crop=w={pw}:h={ph}:"
            f"x={pdw}-({pdw}*{ease}):"
            f"y=({ch}-{ph})/2"
        )
    else:
        motion_crop = (
            f"crop=w={cw}-({dw}*{ease}):"
            f"h={ch}-({dh}*{ease}):"
            f"x=({cw}-out_w)/2:y=({ch}-out_h)/2"
        )

    out_scale = f"scale={target_res[0]}:{target_res[1]}:flags=bicubic,setsar=1"
    return f"{base_scale},{motion_crop},{out_scale}"


def _run_ffmpeg_with_fallback(cmd: List[str], encoder: str, label: str) -> None:
    """Runs FFmpeg encode command, falling back cleanly from hardware NVENC to CPU libx264."""
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        return

    if encoder == "libx264":
        raise RuntimeError(f"FFmpeg render failed for {label}: {res.stderr[-400:]}")

    logger.warning(
        "Video encoding failed with %s (%s). Retrying with libx264...",
        encoder,
        res.stderr[-300:],
    )
    cmd_fallback = cmd.copy()
    idx = cmd_fallback.index(encoder)
    cmd_fallback[idx] = "libx264"
    cmd_fallback[idx + 1 : idx + 1] = ["-preset", "veryfast", "-crf", "19"]
    sub_res = subprocess.run(cmd_fallback, capture_output=True, text=True)
    if sub_res.returncode != 0:
        raise RuntimeError(f"FFmpeg render failed for {label}: {sub_res.stderr[-400:]}")


def _find_plate_meta_file(asset_path: Path) -> Optional[Path]:
    """Returns optional per-plate sidecar path matching load_plate_meta resolution order."""
    for cand in (
        asset_path.with_suffix(".plate_meta.json"),
        asset_path.parent / f"{asset_path.stem}_meta.json",
        asset_path.parent / "plate_meta.json",
    ):
        if cand.exists():
            return cand
    return None


def compute_segment_cache_hash(
    asset_path: Path,
    exact_frames: int,
    fps: int,
    target_res: Tuple[int, int],
    motion_type: str,
    visual_mode: Optional[str],
    atmosphere: Optional[str],
    encoder: str,
    scene_group: Optional[str] = None,
    fx_profile: Optional[str] = None,
) -> str:
    """Computes deterministic SHA-256 hash invalidating cached segments on asset/param changes."""
    stat = asset_path.stat()
    meta_file = _find_plate_meta_file(asset_path)
    meta_sig = ""
    if meta_file is not None:
        mstat = meta_file.stat()
        meta_sig = f"{meta_file.name}:{mstat.st_mtime_ns}:{mstat.st_size}"

    is_hook = "hook" if (scene_group and "_hook_" in str(scene_group)) else ""
    payload = "|".join([
        RENDER_CACHE_VERSION,
        str(asset_path.resolve()),
        str(stat.st_mtime_ns),
        str(stat.st_size),
        meta_sig,
        str(exact_frames),
        str(fps),
        f"{target_res[0]}x{target_res[1]}",
        str(motion_type),
        str(visual_mode or ""),
        str(atmosphere or ""),
        str(encoder),
        is_hook,
        str(fx_profile or ""),
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def ensure_atmospheric_overlay(
    mode: str = "rain",
    cache_path: Optional[Path] = None,
    fps: int = 30,
    target_res: Tuple[int, int] = (1920, 1080),
) -> Optional[Path]:
    """Generates a cached 3-second loopable autumn rain or drifting mist overlay MP4 (BT.709 TV)."""
    mode_clean = "mist" if (mode or "").lower() == "mist" else "rain"
    if cache_path is None:
        cache_path = Path(f"data/cache/svema_{mode_clean}_overlay_v2.mp4")

    if cache_path.exists() and cache_path.stat().st_size > 4096:
        return cache_path

    try:
        from PIL import Image, ImageDraw, ImageFilter

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        w, h = target_res
        duration = 3.0
        num_frames = int(duration * fps)
        rng = np.random.default_rng(1994 if mode_clean == "rain" else 1995)

        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
            "-vf", COLOR_OUT_VF,
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            *COLOR_OUT_ARGS,
            str(cache_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        if mode_clean == "rain":
            n_drops = 260
            dx0 = rng.uniform(0, w, n_drops)
            dy0 = rng.uniform(0, h, n_drops)
            speed_y = rng.uniform(950, 1600, n_drops)
            speed_x = rng.uniform(-110, -45, n_drops)
            length = rng.uniform(20, 48, n_drops)
            alpha = rng.integers(60, 155, n_drops)
            widths = rng.choice([1, 1, 2], size=n_drops)

            for f_idx in range(num_frames):
                t = f_idx / float(fps)
                img = Image.new("RGB", (w, h), (0, 0, 0))
                draw = ImageDraw.Draw(img)
                for i in range(n_drops):
                    vy = round(speed_y[i] * duration / h) * h / duration
                    vx = round(speed_x[i] * duration / w) * w / duration
                    x = (dx0[i] + vx * t) % w
                    y = (dy0[i] + vy * t) % h
                    col = int(alpha[i])
                    draw.line(
                        [(x, y), (x - 4, y + length[i])],
                        fill=(col, min(255, col + 6), min(255, col + 12)),
                        width=int(widths[i]),
                    )
                img = img.filter(ImageFilter.GaussianBlur(radius=0.7))
                assert proc.stdin is not None
                proc.stdin.write(img.tobytes())
        else:
            # Soft horizontal drifting ground/horizon mist bands
            base_noise = rng.normal(0.0, 1.0, (h // 8, w // 8)).astype(np.float32)
            mist_img = Image.fromarray(np.clip((base_noise * 42.0 + 55.0), 0, 255).astype(np.uint8), mode="L")
            mist_img = mist_img.resize((w, h), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(radius=28))
            mist_arr = np.asarray(mist_img, dtype=np.float32)
            # Concentrate mist near horizon/lower two-thirds
            yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
            vert_mask = np.clip(np.exp(-((yy - 0.58) * 2.4) ** 2) * 1.15, 0.12, 1.0)
            mist_arr = np.clip(mist_arr * vert_mask, 0, 255).astype(np.uint8)

            for f_idx in range(num_frames):
                shift_x = int(round((f_idx / float(num_frames)) * w))
                shifted = np.roll(mist_arr, shift_x, axis=1)
                rgb = np.stack([shifted * 0.92, shifted * 0.96, shifted], axis=-1).astype(np.uint8)
                assert proc.stdin is not None
                proc.stdin.write(rgb.tobytes())

        if proc.stdin:
            proc.stdin.close()
        proc.wait()
        if cache_path.exists() and cache_path.stat().st_size > 4096:
            return cache_path
    except Exception as exc:
        logger.warning("Could not build atmospheric overlay: %s", exc)
    return None


def _build_fade_filter(duration: float) -> str:
    """Builds subtle boundary fades preventing abrupt digital pops without blacking out active speech."""
    fade_d = min(0.14, max(0.04, duration * 0.08))
    fade_out_st = max(0.0, duration - fade_d)
    return f"fade=t=in:st=0:d={fade_d:.3f},fade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}"


def build_svema_post_filter(
    duration: float,
    atmosphere: Optional[str] = None,
    visual_mode: Optional[str] = None,
    include_fades: bool = True,
) -> str:
    """Builds 1994 Soviet Svema 35mm film color-grade, grain, vignette, and optional boundary fades."""
    fade_part = f",{_build_fade_filter(duration)}" if include_fades else ""

    if visual_mode in ("topo_map", "instrument", "dossier"):
        # Evidence desk items already carry paper/desk texture; apply unifying light film grain + fades
        return (
            f"eq=saturation=0.94:contrast=1.02,"
            f"noise=alls=3:allf=t+u"
            f"{fade_part}"
        )

    atmo = (atmosphere or "svema").lower()
    if atmo == "interior":
        grade = "eq=saturation=0.72:contrast=1.06:brightness=-0.01,colorbalance=rs=-0.03:gs=0.0:bs=0.02:rh=0.04:gh=0.01:bh=-0.04"
    elif atmo == "frost":
        grade = "eq=saturation=0.45:contrast=1.07:brightness=0.01,colorbalance=rs=-0.06:gs=0.01:bs=0.05:rh=-0.03:gh=0.01:bh=0.04"
    else:
        grade = "eq=saturation=0.62:contrast=1.07:brightness=-0.015,colorbalance=rs=-0.06:gs=0.01:bs=0.03:rm=-0.03:gm=0.01:bm=0.01"

    return (
        f"{grade},"
        f"noise=alls=6:allf=t+u,"
        f"vignette=PI/4.8"
        f"{fade_part}"
    )


def generate_ambient_bgm(output_path: Path, duration_seconds: float, sr: int = 48000) -> Path:
    """Synthesizes rich, gentle ambient background drone score if no music files exist."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    samples = int(sr * max(5.0, duration_seconds + 3.0))
    t = np.linspace(0, samples / sr, samples, endpoint=False, dtype=np.float32)

    # Ambient deep drone in D minor (D2: 73.42Hz, A2: 110Hz, F3: 174.61Hz)
    ch1 = (
        0.30 * np.sin(2 * np.pi * 73.42 * t)
        + 0.20 * np.sin(2 * np.pi * 110.0 * t + 0.5)
        + 0.15 * np.sin(2 * np.pi * 174.61 * t + 1.0)
    )
    # Slow LFO breathing modulation
    lfo = 0.5 * (1.0 + 0.3 * np.sin(2 * np.pi * 0.08 * t))
    bgm_audio = (ch1 * lfo).astype(np.float32)

    # Gentle stereo panning
    left = bgm_audio * 0.85
    right = bgm_audio * 0.90
    stereo = np.column_stack([left, right])

    # Fade in / out
    fade_len = int(sr * 2.0)
    if len(stereo) > 2 * fade_len:
        f_in = np.linspace(0, 1, fade_len, dtype=np.float32)[:, np.newaxis]
        f_out = np.linspace(1, 0, fade_len, dtype=np.float32)[:, np.newaxis]
        stereo[:fade_len] *= f_in
        stereo[-fade_len:] *= f_out

    sf.write(str(output_path), stereo, sr, subtype="PCM_16")
    return output_path


def get_or_create_bgm(
    bgm_dir: Optional[Path], output_bgm_path: Path, required_duration: float
) -> Path:
    """Finds ambient music file in bgm_dir, assets/sfx/ambient, or generates procedural score."""
    if bgm_dir and bgm_dir.exists():
        for ext in (".mp3", ".wav", ".flac", ".ogg", ".m4a"):
            found = list(bgm_dir.glob(f"*{ext}"))
            if found:
                logger.info("Found curated background music: %s", found[0])
                return found[0]

    # Check secondary sound library ambient directory
    sfx_ambient_dir = Path("assets/sfx/ambient")
    if sfx_ambient_dir.exists():
        ambient_samples = list(sfx_ambient_dir.glob("*.wav"))
        if ambient_samples:
            selected = ambient_samples[0]
            logger.info("Using secondary sound library ambient bed: %s", selected)
            return selected

    # Generate procedural ambient score
    logger.info("No curated BGM found; generating procedural ambient score.")
    return generate_ambient_bgm(output_bgm_path, required_duration)


def _fit_plate_to_resolution(asset_file: Path, target_res: Tuple[int, int]) -> Image.Image:
    """Loads an image and center-crop cover-fits it to exact target_res with crisp LANCZOS."""
    w, h = target_res
    img = Image.open(asset_file).convert("RGB")
    sw, sh = img.size
    if (sw, sh) != (w, h):
        scale = max(w / float(sw), h / float(sh))
        nw = max(w, int(round(sw * scale)))
        nh = max(h, int(round(sh * scale)))
        img = img.resize((nw, nh), Image.Resampling.LANCZOS)
        if sw < w or sh < h:
            img = img.filter(ImageFilter.UnsharpMask(radius=1.1, percent=45, threshold=4))
        left = max(0, (nw - w) // 2)
        top = max(0, (nh - h) // 2)
        img = img.crop((left, top, left + w, top + h))
    return img


def _build_svema_color_transform(
    atmosphere: Optional[str],
    visual_mode: Optional[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Precomputes 3x3 linear matrix and RGB bias matching Svema 1994 tonal palette."""
    if visual_mode in ("topo_map", "instrument", "dossier"):
        sat, contrast, ch_mul, bright = 0.94, 1.02, (1.0, 1.0, 1.0), 0.0
    else:
        atmo = (atmosphere or "svema").lower()
        if atmo == "interior":
            sat, contrast, ch_mul, bright = 0.72, 1.06, (1.01, 1.00, 0.97), -2.5
        elif atmo == "frost":
            sat, contrast, ch_mul, bright = 0.48, 1.07, (0.94, 1.01, 1.06), 2.0
        else:
            sat, contrast, ch_mul, bright = 0.64, 1.07, (0.95, 1.01, 1.02), -3.0

    luma = np.array([[0.2126, 0.7152, 0.0722]] * 3, dtype=np.float32)
    sat_mat = (1.0 - sat) * luma + sat * np.eye(3, dtype=np.float32)
    mul_arr = np.array(ch_mul, dtype=np.float32)
    mat_3x3 = (mul_arr[:, None] * contrast) * sat_mat
    bias_3 = 127.5 * (1.0 - contrast * mul_arr) + bright
    return mat_3x3, bias_3.astype(np.float32)


def _prepare_mist_strips(w: int, band_h: int, seed: int = 1994) -> Tuple[np.ndarray, np.ndarray]:
    """Generates two horizontally seamless 2x-wide RGB mist strips for horizon drift."""
    rng = np.random.default_rng(seed)
    sin_ramp = np.maximum(0.0, np.sin(np.linspace(0.0, math.pi, band_h, dtype=np.float32)))
    vert_env = (sin_ramp ** 1.35)[:, None]
    strips: List[np.ndarray] = []
    for base_amp, blur_r in ((34.0, 22), (24.0, 34)):
        low = rng.normal(0.5, 0.42, (max(4, band_h // 6), max(8, w // 8))).astype(np.float32)
        gray = Image.fromarray(np.clip(low * base_amp + 14.0, 0, 255).astype(np.uint8), mode="L")
        # Tile horizontally before blur so seam wraps smoothly at width w
        tiled_in = Image.new("L", (low.shape[1] * 2, low.shape[0]))
        tiled_in.paste(gray, (0, 0))
        tiled_in.paste(gray, (low.shape[1], 0))
        blurred = tiled_in.resize((w * 2, band_h), Image.Resampling.BICUBIC).filter(
            ImageFilter.GaussianBlur(radius=blur_r)
        )
        arr = np.asarray(blurred, dtype=np.float32)[:, w // 2 : w // 2 + w]
        arr = np.clip(arr * vert_env, 0.0, 56.0)
        rgb = np.stack([arr * 0.90, arr * 0.95, arr], axis=-1).astype(np.float32)
        strips.append(np.hstack([rgb, rgb]))
    return strips[0], strips[1]


def _compute_ken_burns_affine(
    motion_type: str,
    prog: float,
    zoom_max: float,
    w: int,
    h: int,
) -> Tuple[float, float, float, float, float, float]:
    """Computes subpixel PIL AFFINE coefficients with smooth cosine easing."""
    ease = 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, prog))))
    pan_zoom = max(1.045, min(1.08, zoom_max))

    if motion_type == "zoom_out":
        z = zoom_max - (zoom_max - 1.0) * ease
        ax = 1.0 / z
        ay = 1.0 / z
        tx = 0.5 * w * (1.0 - ax)
        ty = 0.5 * h * (1.0 - ay)
    elif motion_type == "pan_left_to_right":
        z = pan_zoom
        ax = 1.0 / z
        ay = 1.0 / z
        tx = (w - w * ax) * ease
        ty = 0.5 * (h - h * ay)
    elif motion_type == "pan_right_to_left":
        z = pan_zoom
        ax = 1.0 / z
        ay = 1.0 / z
        tx = (w - w * ax) * (1.0 - ease)
        ty = 0.5 * (h - h * ay)
    else:
        z = 1.0 + (zoom_max - 1.0) * ease
        ax = 1.0 / z
        ay = 1.0 / z
        tx = 0.5 * w * (1.0 - ax)
        ty = 0.5 * h * (1.0 - ay)

    tx = max(0.0, min(max(0.0, w - w * ax), tx))
    ty = max(0.0, min(max(0.0, h - h * ay), ty))
    return (ax, 0.0, tx, 0.0, ay, ty)


class _LivingSceneRenderer:
    """Synthesizes plate-space Living Still effects (water ripple, mist, lamps, rain)."""

    def __init__(
        self,
        asset_file: Path,
        target_res: Tuple[int, int] = (1920, 1080),
        atmosphere: Optional[str] = None,
        visual_mode: Optional[str] = None,
        loop_seconds: Optional[float] = None,
    ):
        self.w, self.h = target_res
        self.atmo = (atmosphere or "svema").lower()
        self.is_evidence = visual_mode in ("topo_map", "instrument", "dossier")
        self.loop_seconds = loop_seconds
        self.base_img = _fit_plate_to_resolution(asset_file, target_res)
        self.base_arr = np.asarray(self.base_img, dtype=np.float32)
        meta: Optional[PlateMeta] = load_plate_meta(asset_file)

        if loop_seconds and loop_seconds > 0.0:
            self.w_omega1 = 2.0 * math.pi * max(1, round(0.4 * loop_seconds)) / loop_seconds
            self.w_omega2 = 2.0 * math.pi * max(1, round(0.6 * loop_seconds)) / loop_seconds
            self.w_shimmer = 2.0 * math.pi * max(1, round(0.5 * loop_seconds)) / loop_seconds
        else:
            self.w_omega1, self.w_omega2, self.w_shimmer = 2.4, 3.6, 3.1

        self.water_cfg = None
        if meta and meta.water_band_y:
            wy0 = max(0, min(self.h - 4, int(round(meta.water_band_y[0] * self.h))))
            wy1 = max(wy0 + 4, min(self.h, int(round(meta.water_band_y[1] * self.h))))
            wx0 = max(0, min(self.w - 8, int(round(meta.water_band_x[0] * self.w)))) if meta.water_band_x else 0
            wx1 = max(wx0 + 8, min(self.w, int(round(meta.water_band_x[1] * self.w)))) if meta.water_band_x else self.w
            rows = np.arange(wy0, wy1, dtype=np.float32)
            fade = np.sin(np.linspace(0.0, math.pi, len(rows), dtype=np.float32))
            x_base = np.arange(wx0, wx1, dtype=np.float32)[None, :]
            row_idx = np.arange(wy0, wy1, dtype=np.int32)[:, None]
            self.water_cfg = (wy0, wy1, wx0, wx1, rows, fade, x_base, row_idx)

        self.win_rain_cfg = None
        if not self.is_evidence and meta and "window_rain" in meta.screen_quads:
            w_spec = meta.screen_quads["window_rain"]
            ref_w, ref_h = meta.reference_resolution
            sx, sy = self.w / float(max(1, ref_w)), self.h / float(max(1, ref_h))
            pts_w = [(p[0] * sx, p[1] * sy) for p in w_spec.points]
            rwx0 = max(0, int(min(p[0] for p in pts_w)))
            rwy0 = max(0, int(min(p[1] for p in pts_w)))
            rwx1 = min(self.w, int(math.ceil(max(p[0] for p in pts_w))))
            rwy1 = min(self.h, int(math.ceil(max(p[1] for p in pts_w))))
            if rwx1 > rwx0 + 4 and rwy1 > rwy0 + 4:
                rww, rwh = rwx1 - rwx0, rwy1 - rwy0
                mask_im = Image.new("L", (rww, rwh), 0)
                ImageDraw.Draw(mask_im).polygon([(p[0] - rwx0, p[1] - rwy0) for p in pts_w], fill=255)
                w_mask_f = (np.asarray(mask_im.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32) / 255.0)[..., None]
                rng_wr = np.random.default_rng(1996)
                r_sheet = Image.new("RGB", (rww, rwh), (0, 0, 0))
                r_drw = ImageDraw.Draw(r_sheet)
                for _ in range(75):
                    rx = float(rng_wr.uniform(0, rww))
                    ry = float(rng_wr.uniform(0, rwh))
                    rl = float(rng_wr.uniform(14, 34))
                    rc = int(rng_wr.integers(85, 160))
                    r_drw.line([(rx, ry), (rx - 2, ry + rl)], fill=(rc, rc + 8, rc + 14), width=1)
                self.win_rain_cfg = (
                    rwx0, rwy0, rwx1, rwy1, w_mask_f, w_spec.opacity,
                    np.asarray(r_sheet.filter(ImageFilter.GaussianBlur(0.7)), dtype=np.float32),
                )

        self.mist_cfg = None
        if not self.is_evidence and ((meta and meta.mist_band_y) or self.atmo in ("mist", "rain")):
            my0_f, my1_f = meta.mist_band_y if (meta and meta.mist_band_y) else (0.42, 0.78)
            my0 = max(0, min(self.h - 4, int(round(my0_f * self.h))))
            my1 = max(my0 + 4, min(self.h, int(round(my1_f * self.h))))
            mist_a, mist_b = _prepare_mist_strips(self.w, my1 - my0)
            self.mist_cfg = (my0, my1, mist_a, mist_b)

        self.rain_cfg = None
        if not self.is_evidence and self.atmo == "rain":
            hw, hh = max(64, self.w // 2), max(36, self.h // 2)
            rng = np.random.default_rng(1994)
            n_drops = 58
            self.rain_cfg = (
                hw,
                hh,
                n_drops,
                rng.uniform(0, hw, n_drops),
                rng.uniform(0, hh, n_drops),
                rng.uniform(360, 620, n_drops),
                rng.uniform(-48, -20, n_drops),
                rng.uniform(11, 25, n_drops),
                rng.integers(58, 140, n_drops),
            )

        self.lamps = []
        if not self.is_evidence and meta and meta.lamps:
            ref_w, ref_h = meta.reference_resolution
            sx, sy = self.w / float(max(1, ref_w)), self.h / float(max(1, ref_h))
            r_scale = min(sx, sy)
            for lp in meta.lamps:
                eff_hz = lp.flicker_hz
                if loop_seconds and loop_seconds > 0.0 and eff_hz > 0.0:
                    eff_hz = max(1, round(eff_hz * loop_seconds)) / loop_seconds
                self.lamps.append(
                    (lp.x * sx, lp.y * sy, max(8.0, lp.radius * r_scale), lp.color, eff_hz, lp.flicker_amp)
                )

    def _mist_layer(self, t: float) -> np.ndarray:
        _, _, mist_a, mist_b = self.mist_cfg  # type: ignore[misc]
        sh1 = int(round(t * 15.0)) % self.w
        sh2 = int(round(t * 7.5)) % self.w
        return mist_a[:, sh1 : sh1 + self.w] * 0.65 + mist_b[:, sh2 : sh2 + self.w] * 0.55

    def _rain_layer(self, t: float) -> np.ndarray:
        hw, hh, n_d, dx0, dy0, vy, vx, rlen, rcol = self.rain_cfg  # type: ignore[misc]
        r_img = Image.new("L", (hw, hh), 0)
        r_draw = ImageDraw.Draw(r_img)
        for i in range(n_d):
            rx = (dx0[i] + vx[i] * t) % hw
            ry = (dy0[i] + vy[i] * t) % hh
            r_draw.line([(rx, ry), (rx - 2.2, ry + rlen[i])], fill=int(rcol[i]), width=1)
        r_up = r_img.filter(ImageFilter.GaussianBlur(radius=0.65)).resize((self.w, self.h), Image.Resampling.BILINEAR)
        return np.asarray(r_up, dtype=np.float32)[..., None] * np.array([0.92, 0.96, 1.02], dtype=np.float32)

    def render_scene_frame(self, t: float) -> np.ndarray:
        """Synthesizes a single float32 [0..255] HxWx3 scene frame at timestamp t."""
        scene_f = self.base_arr.copy()

        if self.water_cfg is not None:
            wy0, wy1, wx0, wx1, rows, fade, x_base, row_idx = self.water_cfg
            dx = fade * (1.6 * np.sin(rows * 0.14 - t * self.w_omega1) + 0.8 * np.sin(rows * 0.31 + t * self.w_omega2))
            sx_coord = np.clip(x_base - dx[:, None], float(wx0), float(wx1 - 1))
            x0_i = np.floor(sx_coord).astype(np.int32)
            x1_i = np.minimum(wx1 - 1, x0_i + 1)
            frac = (sx_coord - x0_i)[..., None]
            wband = scene_f[row_idx, x0_i] * (1.0 - frac) + scene_f[row_idx, x1_i] * frac
            shimmer = 1.0 + 0.03 * fade * np.sin(rows * 0.22 - t * self.w_shimmer)
            scene_f[wy0:wy1, wx0:wx1] = wband * shimmer[:, None, None]

        if self.win_rain_cfg is not None:
            rwx0, rwy0, rwx1, rwy1, w_mask_f, w_op, r_sheet = self.win_rain_cfg
            win_h = max(1, rwy1 - rwy0)
            if self.loop_seconds and self.loop_seconds > 0.0:
                shift_y = int(round((t / self.loop_seconds) * win_h * 2.0)) % win_h
            else:
                shift_y = int(t * 360.0) % win_h
            rolled = np.roll(r_sheet, shift_y, axis=0)
            patch = scene_f[rwy0:rwy1, rwx0:rwx1]
            blended = blend_screen(patch, rolled, opacity=w_op)
            scene_f[rwy0:rwy1, rwx0:rwx1] = patch * (1.0 - w_mask_f) + blended * w_mask_f

        # Cosine crossfade tail for non-periodic mist/rain when baking seamless loops
        tail_alpha = 0.0
        if self.loop_seconds and self.loop_seconds > 0.0:
            fade_s = min(self.loop_seconds * 0.25, 0.65)
            if t > self.loop_seconds - fade_s:
                tail_prog = min(1.0, max(0.0, (t - (self.loop_seconds - fade_s)) / fade_s))
                tail_alpha = 0.5 * (1.0 - math.cos(math.pi * tail_prog))

        if self.mist_cfg is not None:
            my0, my1, _, _ = self.mist_cfg
            m_comb = self._mist_layer(t)
            if tail_alpha > 0.001:
                m_comb = (1.0 - tail_alpha) * m_comb + tail_alpha * self._mist_layer(t - self.loop_seconds)  # type: ignore[operator]
            scene_f[my0:my1] = blend_screen(scene_f[my0:my1], m_comb, opacity=0.45 if self.atmo == "mist" else 0.30)

        for cx, cy, rad, col, f_hz, f_amp in self.lamps:
            flick = 1.0
            if f_hz > 0.0 and f_amp > 0.0:
                flick += f_amp * (
                    0.65 * math.sin(2.0 * math.pi * f_hz * t)
                    + 0.35 * math.sin(2.0 * math.pi * f_hz * 2.0 * t + 0.9)
                )
            draw_radial_glow(scene_f, cx, cy, rad, col, intensity=max(0.08, 0.24 * flick))

        if self.rain_cfg is not None:
            r_arr = self._rain_layer(t)
            if tail_alpha > 0.001:
                r_arr = (1.0 - tail_alpha) * r_arr + tail_alpha * self._rain_layer(t - self.loop_seconds)  # type: ignore[operator]
            scene_f += r_arr * (1.0 - np.clip(scene_f, 0.0, 255.0) / 255.0) * 0.24

        return scene_f


def _pipe_rgb_frames_to_ffmpeg(
    output_path: Path,
    w: int,
    h: int,
    fps: int,
    total_frames: int,
    encoder: str,
    crf: int,
    frame_iter,
    label: str,
) -> Path:
    """Streams raw rgb24 frames into FFmpeg with BT.709 TV output and libx264 fallback."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames_buf = None

    def _run(use_enc: str, frames_seq) -> Tuple[int, str]:
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-vf",
            COLOR_OUT_VF,
            "-frames:v",
            str(total_frames),
            "-r",
            str(fps),
            "-c:v",
            use_enc,
            *COLOR_OUT_ARGS,
        ]
        if use_enc == "libx264":
            cmd.extend(["-preset", "veryfast", "-crf", str(crf)])
        cmd.append(str(output_path))

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stderr is not None
        try:
            for raw_bytes in frames_seq:
                proc.stdin.write(raw_bytes)
        except BrokenPipeError:
            pass
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
        return proc.wait(), proc.stderr.read().decode("utf-8", errors="replace")

    rc, err_msg = _run(encoder, frame_iter())
    if rc != 0 and encoder != "libx264":
        logger.warning("Encoding failed with %s for %s (%s). Retrying with libx264...", encoder, label, err_msg[-240:])
        rc, err_msg = _run("libx264", frame_iter())
    if rc != 0:
        raise RuntimeError(f"FFmpeg render failed for {label}: {err_msg[-400:]}")
    return output_path


def _living_loop_hash(
    asset_file: Path,
    atmosphere: Optional[str],
    visual_mode: Optional[str],
    fps: int,
    target_res: Tuple[int, int],
    loop_seconds: float,
) -> str:
    """Computes content-based SHA-256 key so identical plates share 4s Living Still loops across chapters."""
    h = hashlib.sha256()
    h.update(f"{RENDER_CACHE_VERSION}|{atmosphere or 'svema'}|{visual_mode or ''}|{fps}|{target_res[0]}x{target_res[1]}|{loop_seconds:.2f}|".encode("utf-8"))
    h.update(asset_file.read_bytes())
    meta_file = _find_plate_meta_file(asset_file)
    if meta_file is not None:
        h.update(b"|meta|")
        h.update(meta_file.read_bytes())
    return h.hexdigest()[:16]


def ensure_living_still_loop(
    asset_file: Path,
    atmosphere: Optional[str] = None,
    visual_mode: Optional[str] = None,
    fps: int = 24,
    target_res: Tuple[int, int] = (1920, 1080),
    loop_seconds: float = 4.0,
    cache_dir: Path = Path("data/cache/living_loops"),
    encoder: Optional[str] = None,
) -> Path:
    """Bakes or returns a cached 4s seamless Living Still base loop shared across chapters."""
    loop_hash = _living_loop_hash(asset_file, atmosphere, visual_mode, fps, target_res, loop_seconds)
    cache_dir.mkdir(parents=True, exist_ok=True)
    loop_path = cache_dir / f"loop_{loop_hash}.mp4"
    if loop_path.exists() and loop_path.stat().st_size > 4096:
        return loop_path

    enc = encoder or get_video_encoder()
    w, h = target_res
    loop_frames = max(4, int(round(loop_seconds * fps)))
    renderer = _LivingSceneRenderer(
        asset_file=asset_file,
        target_res=target_res,
        atmosphere=atmosphere,
        visual_mode=visual_mode,
        loop_seconds=loop_seconds,
    )

    def _gen():
        for f_idx in range(loop_frames):
            scene_f = renderer.render_scene_frame(f_idx / float(fps))
            yield np.clip(scene_f, 0, 255).astype(np.uint8).tobytes()

    tmp_path = cache_dir / f".tmp_{asset_file.stem}_{loop_hash}_{os.getpid()}.mp4"
    try:
        _pipe_rgb_frames_to_ffmpeg(
            output_path=tmp_path,
            w=w,
            h=h,
            fps=fps,
            total_frames=loop_frames,
            encoder=enc,
            crf=14,
            frame_iter=_gen,
            label=f"living loop {asset_file.name}",
        )
        os.replace(tmp_path, loop_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return loop_path


def render_living_plate_video(
    asset_file: Path,
    output_segment_path: Path,
    motion_type: str = "zoom_in",
    total_frames: int = 150,
    fps: int = 24,
    target_res: Tuple[int, int] = (1920, 1080),
    atmosphere: Optional[str] = None,
    visual_mode: Optional[str] = None,
    encoder: str = "libx264",
) -> Path:
    """Renders static atmospheric plate with Python subpixel Ken Burns, Living Stills FX, and 35mm grain."""
    total_frames = max(1, int(total_frames))
    duration = total_frames / float(fps)
    w, h = target_res
    atmo = (atmosphere or "svema").lower()
    zoom_max = min(1.10, max(1.035, 1.0 + 0.0045 * duration))
    mat_3x3, bias_3 = _build_svema_color_transform(atmo, visual_mode)

    renderer = _LivingSceneRenderer(
        asset_file=asset_file,
        target_res=target_res,
        atmosphere=atmo,
        visual_mode=visual_mode,
    )
    film_finish = get_live_film_finish(
        width=w,
        height=h,
        grain_strength=3.0 if renderer.is_evidence else 5.5,
        vignette_strength=0.22 if renderer.is_evidence else 0.36,
        warm_tungsten=True,
    )
    fade_frames = max(1, int(round(min(0.14, max(0.04, duration * 0.08)) * fps)))

    def _gen():
        for f_idx in range(total_frames):
            scene_f = renderer.render_scene_frame(f_idx / float(fps))
            scene_u8 = np.clip(scene_f, 0, 255).astype(np.uint8)
            prog = f_idx / float(max(1, total_frames - 1))
            affine_coeff = _compute_ken_burns_affine(motion_type, prog, zoom_max, w, h)
            kb_img = Image.fromarray(scene_u8, mode="RGB").transform(
                (w, h),
                Image.Transform.AFFINE,
                affine_coeff,
                resample=Image.Resampling.BICUBIC,
            )

            graded = np.asarray(kb_img, dtype=np.float32) @ mat_3x3.T + bias_3
            final_img = film_finish.apply(graded, f_idx)

            fade_gain = 1.0
            if f_idx < fade_frames:
                fade_gain = (f_idx + 1) / float(fade_frames)
            elif f_idx >= total_frames - fade_frames:
                fade_gain = max(0.0, (total_frames - f_idx) / float(fade_frames))

            if fade_gain < 0.999:
                yield np.clip(np.asarray(final_img, dtype=np.float32) * fade_gain, 0, 255).astype(np.uint8).tobytes()
            else:
                yield final_img.tobytes()

    return _pipe_rgb_frames_to_ffmpeg(
        output_path=output_segment_path,
        w=w,
        h=h,
        fps=fps,
        total_frames=total_frames,
        encoder=encoder,
        crf=20,
        frame_iter=_gen,
        label=asset_file.name,
    )


def _build_hook_fx_filter(
    scene_group: Optional[str],
    duration: float,
    fx_profile: Optional[str] = None,
    target_res: Tuple[int, int] = (1920, 1080),
) -> str:
    """Builds hook-only FFmpeg VFX (impact shake, 35mm splice flash, VHS RGB tear)."""
    prof = (fx_profile or "").strip().lower()
    if not prof and (not scene_group or "_hook_" not in str(scene_group)):
        return ""
    if not prof:
        prof = "hook_splice"

    w, h = target_res
    flash_d = min(0.09, max(0.04, duration * 0.05))

    if prof == "hook_impact":
        # Damped spring punch-in + micro-shake (first 0.35s) + 2-frame warm flash
        return (
            f",crop=w=iw*0.94:h=ih*0.94"
            f":x='(iw-ow)/2+if(lt(t,0.35),8*sin(t*75)*exp(-t*8),0)'"
            f":y='(ih-oh)/2+if(lt(t,0.35),6*cos(t*62)*exp(-t*8),0)'"
            f",scale={w}:{h}:flags=lanczos"
            f",eq=brightness='if(lt(t,{flash_d:.3f}),0.26*(1-t/{flash_d:.3f}),0)'"
        )
    if prof == "hook_splice":
        return (
            f",eq=brightness='if(lt(t,{flash_d:.3f}),0.30*(1-t/{flash_d:.3f}),0)'"
            f",fade=t=in:st=0:d={flash_d:.3f}:color=0xD8DDD4"
        )
    if prof == "hook_glitch_out":
        glitch_st = max(0.0, duration - 0.42)
        crt_st = max(0.0, duration - 0.08)
        return (
            f",fade=t=in:st=0:d={flash_d:.3f}:color=0xD8DDD4"
            f",rgbashift=rh=5:bh=-5:enable='gte(t,{glitch_st:.3f})'"
            f",fade=t=out:st={crt_st:.3f}:d=0.080:color=black"
        )
    if prof in ("hook_blackout", "hook_timecard"):
        return ""
    return f",fade=t=in:st=0:d={flash_d:.3f}:color=0xD8DDD4"


def render_segment_video(
    segment: AlignedSegment,
    output_segment_path: Path,
    fps: int = 24,
    target_res: Tuple[int, int] = (1920, 1080),
    override_duration: Optional[float] = None,
    exact_frames: Optional[int] = None,
    use_living_stills: bool = True,
    ffmpeg_threads: Optional[int] = None,
) -> Path:
    """Renders an individual segment or sustained scene block into standardized CFR 1080p BT.709 MP4."""
    output_segment_path.parent.mkdir(parents=True, exist_ok=True)
    encoder = get_video_encoder()

    raw_duration = max(0.5, override_duration if override_duration is not None else (segment.duration + segment.pause_after))
    total_frames = exact_frames if exact_frames is not None else max(1, int(round(raw_duration * fps)))
    total_duration = total_frames / float(fps)
    asset_file = Path(segment.asset_path)

    fx_profile = getattr(segment, "fx_profile", None)

    # Pure #000000 cliffhanger blackout beat
    if fx_profile == "hook_blackout":
        cmd_black = [
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", f"color=c=black:s={target_res[0]}x{target_res[1]}:r={fps}",
            "-frames:v", str(total_frames),
            "-vf", COLOR_OUT_VF,
            "-c:v", encoder,
            *COLOR_OUT_ARGS,
        ]
        if ffmpeg_threads:
            cmd_black.extend(["-threads", str(ffmpeg_threads)])
        if encoder == "libx264":
            cmd_black.extend(["-preset", "veryfast", "-crf", "18"])
        cmd_black.append(str(output_segment_path))
        _run_ffmpeg_with_fallback(cmd_black, encoder, f"blackout {segment.sentence_index}")
        return output_segment_path

    if not asset_file.exists():
        raise FileNotFoundError(f"Segment asset file does not exist: {asset_file}")

    # Static crisp Soviet OSD timecard with subtle grain & fades (no Ken Burns zoom)
    if fx_profile == "hook_timecard":
        svema_card = build_svema_post_filter(
            duration=total_duration,
            atmosphere="interior",
            visual_mode="dossier",
            include_fades=True,
        )
        cmd_card = [
            "ffmpeg", "-y",
            "-loop", "1", "-i", str(asset_file),
            "-vf", f"scale={target_res[0]}:{target_res[1]},setsar=1,{svema_card},{COLOR_OUT_VF}",
            "-frames:v", str(total_frames),
            "-r", str(fps),
            "-c:v", encoder,
            *COLOR_OUT_ARGS,
        ]
        if ffmpeg_threads:
            cmd_card.extend(["-threads", str(ffmpeg_threads)])
        if encoder == "libx264":
            cmd_card.extend(["-preset", "veryfast", "-crf", "18"])
        cmd_card.append(str(output_segment_path))
        _run_ffmpeg_with_fallback(cmd_card, encoder, f"timecard {segment.sentence_index}")
        return output_segment_path

    is_video = segment.asset_type == "video" or asset_file.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm")
    atmo = getattr(segment, "atmosphere", None)
    vmode = getattr(segment, "visual_mode", None)
    hook_fx = _build_hook_fx_filter(
        getattr(segment, "scene_group", None),
        total_duration,
        fx_profile=fx_profile,
        target_res=target_res,
    )

    if not is_video and use_living_stills:
        loop_mp4 = ensure_living_still_loop(
            asset_file=asset_file,
            atmosphere=atmo,
            visual_mode=vmode,
            fps=fps,
            target_res=target_res,
            encoder=encoder,
        )
        kb_filter = build_ken_burns_filter(
            motion_type=segment.motion_type,
            duration=total_duration,
            fps=fps,
            target_res=target_res,
        )
        svema_post = build_svema_post_filter(
            duration=total_duration,
            atmosphere=atmo,
            visual_mode=vmode,
            include_fades=True,
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-stream_loop",
            "-1",
            "-i",
            str(loop_mp4),
            "-vf",
            f"{kb_filter},{svema_post}{hook_fx},{COLOR_OUT_VF}",
            "-frames:v",
            str(total_frames),
            "-r",
            str(fps),
            "-c:v",
            encoder,
            *COLOR_OUT_ARGS,
        ]
        if ffmpeg_threads:
            cmd.extend(["-threads", str(ffmpeg_threads)])
        if encoder == "libx264":
            cmd.extend(["-preset", "veryfast", "-crf", "18"])
        cmd.append(str(output_segment_path))
        _run_ffmpeg_with_fallback(cmd, encoder, f"segment {segment.sentence_index}")
        return output_segment_path

    rain_overlay: Optional[Path] = None
    if not is_video and atmo in ("rain", "mist"):
        rain_overlay = ensure_atmospheric_overlay(
            mode="rain" if atmo == "rain" else "mist",
            fps=fps,
            target_res=target_res,
        )

    if is_video:
        svema_post = build_svema_post_filter(
            duration=total_duration,
            atmosphere=atmo,
            visual_mode=vmode,
            include_fades=True,
        )
        # Scale & center crop video, looping if shorter than segment duration
        vf = (
            f"scale={target_res[0]}:{target_res[1]}:force_original_aspect_ratio=increase,"
            f"crop={target_res[0]}:{target_res[1]},setsar=1,{svema_post}{hook_fx},{COLOR_OUT_VF}"
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-stream_loop",
            "-1",
            "-i",
            str(asset_file),
            "-vf",
            vf,
            "-frames:v",
            str(total_frames),
            "-r",
            str(fps),
            "-an",  # Strip source video audio
            "-c:v",
            encoder,
            *COLOR_OUT_ARGS,
        ]
        if encoder == "libx264":
            cmd.extend(["-preset", "veryfast", "-crf", "18"])
        cmd.append(str(output_segment_path))
    else:
        # Image with continuous Ken Burns motion + Svema 35mm grade + optional overlay (fades AFTER blend)
        kb_filter = build_ken_burns_filter(
            motion_type=segment.motion_type,
            duration=total_duration,
            fps=fps,
            target_res=target_res,
        )
        if rain_overlay and rain_overlay.exists():
            svema_no_fade = build_svema_post_filter(
                duration=total_duration,
                atmosphere=atmo,
                visual_mode=vmode,
                include_fades=False,
            )
            fade_filter = _build_fade_filter(total_duration)
            opacity = "0.22" if atmo == "rain" else "0.14"
            filter_complex = (
                f"[0:v]{kb_filter},{svema_no_fade},format=gbrp[base];"
                f"[1:v]setpts=PTS-STARTPTS,format=gbrp[ov];"
                f"[base][ov]blend=all_mode=screen:all_opacity={opacity}:shortest=1,"
                f"{fade_filter}{hook_fx},{COLOR_OUT_VF}[vout]"
            )
            cmd = [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(asset_file),
                "-stream_loop",
                "-1",
                "-i",
                str(rain_overlay),
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-frames:v",
                str(total_frames),
                "-r",
                str(fps),
                "-c:v",
                encoder,
                *COLOR_OUT_ARGS,
            ]
        else:
            svema_post = build_svema_post_filter(
                duration=total_duration,
                atmosphere=atmo,
                visual_mode=vmode,
                include_fades=True,
            )
            cmd = [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(asset_file),
                "-vf",
                f"{kb_filter},{svema_post}{hook_fx},{COLOR_OUT_VF}",
                "-frames:v",
                str(total_frames),
                "-r",
                str(fps),
                "-c:v",
                encoder,
                *COLOR_OUT_ARGS,
            ]
        if encoder == "libx264":
            cmd.extend(["-preset", "veryfast", "-crf", "18"])
        cmd.append(str(output_segment_path))

    _run_ffmpeg_with_fallback(cmd, encoder, f"segment {segment.sentence_index}")
    return output_segment_path


def mix_audio_ducking(
    narration_path: Path,
    bgm_path: Path,
    output_audio_path: Path,
    duck_threshold: float = 0.08,
    duck_ratio: float = 6.0,
    bgm_volume: float = 0.35,
) -> Path:
    """Mixes mastered narration with background music using sidechain compression."""
    output_audio_path.parent.mkdir(parents=True, exist_ok=True)

    # Sidechain compressor filtergraph
    # [1:a] (BGM) volume adjusted, fed through sidechaincompress keyed to [0:a] (voice)
    # amix combines ducked BGM with voice
    duck_filter = (
        f"[1:a]volume={bgm_volume}[bgm];"
        f"[bgm][0:a]sidechaincompress=threshold={duck_threshold}:"
        f"ratio={duck_ratio}:attack=30:release=400:level_in=1[ducked_bgm];"
        "[0:a][ducked_bgm]amix=inputs=2:duration=first:dropout_transition=2[aout]"
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(narration_path),
        "-stream_loop",
        "-1",
        "-i",
        str(bgm_path),
        "-filter_complex",
        duck_filter,
        "-map",
        "[aout]",
        "-c:a",
        "pcm_s16le",
        str(output_audio_path),
    ]

    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return output_audio_path
        logger.warning("FFmpeg ducking failed (%s). Falling back to Python DSP AudioMixer.", res.stderr[-200:])
    except Exception as exc:
        logger.warning("FFmpeg process unavailable (%s). Falling back to Python DSP AudioMixer.", exc)

    # Pure Python DSP fallback using SoundLibrary & AudioMixer
    try:
        from src.sound_library import AmbientBedConfig, AudioMixer
        import scipy.signal as signal

        speech_data, s_sr = sf.read(str(narration_path), dtype="float32")
        bgm_data, b_sr = sf.read(str(bgm_path), dtype="float32")

        if b_sr != s_sr:
            num_target = int(round(len(bgm_data) * s_sr / b_sr))
            bgm_data = signal.resample(bgm_data, num_target, axis=0) if bgm_data.ndim == 2 else signal.resample(bgm_data, num_target)

        # Estimate speech active intervals
        mono_speech = np.mean(speech_data, axis=1) if speech_data.ndim == 2 else speech_data
        hop = max(1, int(s_sr * 0.05))
        rms = np.sqrt(np.convolve(mono_speech**2, np.ones(hop) / hop, mode="same"))
        active_mask = (rms > 0.015).astype(int)
        diffs = np.diff(np.pad(active_mask, (1, 1)))
        starts = np.where(diffs == 1)[0] / float(s_sr)
        ends = np.where(diffs == -1)[0] / float(s_sr)
        intervals = list(zip(starts, ends)) if len(starts) == len(ends) else [(0.0, float(len(speech_data)) / s_sr)]

        ambient_db = 20.0 * math.log10(max(0.001, bgm_volume))
        cfg = AmbientBedConfig(track=str(bgm_path), volume_db=ambient_db, ducking_depth_db=-8.0)
        mixed, _ = AudioMixer.mix_chapter_audio(
            speech_audio=speech_data,
            speech_sr=s_sr,
            speech_intervals=intervals,
            ambient_audio=bgm_data,
            ambient_config=cfg,
        )
        sf.write(str(output_audio_path), mixed, s_sr, subtype="PCM_16")
        logger.info("Python DSP AudioMixer ducked audio written -> %s", output_audio_path)
    except Exception as fallback_exc:
        logger.error("Python DSP AudioMixer fallback failed: %s. Using raw narration.", fallback_exc)
        import shutil
        shutil.copyfile(narration_path, output_audio_path)

    return output_audio_path


def _bake_living_loop_worker(
    args: Tuple[Path, Optional[str], Optional[str], int, Tuple[int, int], str]
) -> Path:
    """Top-level picklable worker for parallel Living Still loop baking."""
    asset_file, atmo, vmode, fps, target_res, encoder = args
    return ensure_living_still_loop(
        asset_file=asset_file,
        atmosphere=atmo,
        visual_mode=vmode,
        fps=fps,
        target_res=target_res,
        encoder=encoder,
    )


def _render_block_worker(
    args: Tuple[AlignedSegment, Path, int, Tuple[int, int], float, int, Optional[int]]
) -> Path:
    """Top-level picklable worker for bounded parallel segment encoding."""
    rep_seg, seg_out, fps, target_res, exact_dur, exact_frames, ffmpeg_threads = args
    return render_segment_video(
        segment=rep_seg,
        output_segment_path=seg_out,
        fps=fps,
        target_res=target_res,
        override_duration=exact_dur,
        exact_frames=exact_frames,
        ffmpeg_threads=ffmpeg_threads,
    )


class VideoEngine:
    """Master video rendering and assembly engine."""

    def __init__(self, fps: int = 24, target_resolution: Tuple[int, int] = (1920, 1080)):
        self.fps = fps
        self.target_resolution = target_resolution

    def render_chapter(
        self,
        alignment: ChapterAlignment,
        output_chapter_mp4: Path,
        bgm_dir: Optional[Path] = None,
        srt_path: Optional[Path] = None,
        subtitles_path: Optional[Path] = None,
        burn_subtitles: bool = False,
    ) -> Path:
        """Renders complete chapter video with Ken Burns, sidechain ducking, and subtitles."""
        output_chapter_mp4.parent.mkdir(parents=True, exist_ok=True)
        ch_render_dir = output_chapter_mp4.parent / "render_temp"
        segments_dir = ch_render_dir / "segments"
        segments_dir.mkdir(parents=True, exist_ok=True)

        # Group consecutive segments sharing a scene_group into sustained continuous shots
        render_blocks: List[Tuple[str, AlignedSegment, float]] = []
        for seg in alignment.segments:
            seg_dur = seg.duration + seg.pause_after
            grp_key = getattr(seg, "scene_group", None)
            if grp_key and render_blocks and render_blocks[-1][0] == grp_key:
                prev_key, prev_seg, prev_dur = render_blocks[-1]
                render_blocks[-1] = (prev_key, prev_seg, prev_dur + seg_dur)
            else:
                key = grp_key or f"seg_{seg.sentence_index:03d}"
                render_blocks.append((key, seg, seg_dur))

        logger.info(
            "Rendering Chapter %d (%d segments merged into %d sustained scene blocks) -> %s",
            alignment.chapter_index,
            len(alignment.segments),
            len(render_blocks),
            output_chapter_mp4,
        )

        # Cumulative integer frame math prevents per-segment rounding drift
        cum_time = 0.0
        prev_end_frame = 0
        encoder = get_video_encoder()
        segment_paths: List[Path] = []
        uncached_tasks: List[Tuple[AlignedSegment, Path, int, Tuple[int, int], float, int, Optional[int]]] = []
        unique_loops: set[Tuple[Path, Optional[str], Optional[str]]] = set()

        for b_idx, (blk_key, rep_seg, blk_dur) in enumerate(render_blocks):
            cum_time += blk_dur
            end_frame = max(prev_end_frame + 1, int(round(cum_time * self.fps)))
            exact_frames = end_frame - prev_end_frame
            exact_dur = exact_frames / float(self.fps)
            prev_end_frame = end_frame

            asset_file = Path(rep_seg.asset_path)
            if not asset_file.exists():
                raise FileNotFoundError(f"Segment asset file does not exist: {asset_file}")

            seg_hash = compute_segment_cache_hash(
                asset_path=asset_file,
                exact_frames=exact_frames,
                fps=self.fps,
                target_res=self.target_resolution,
                motion_type=rep_seg.motion_type,
                visual_mode=getattr(rep_seg, "visual_mode", None),
                atmosphere=getattr(rep_seg, "atmosphere", None),
                encoder=encoder,
                scene_group=getattr(rep_seg, "scene_group", None),
                fx_profile=getattr(rep_seg, "fx_profile", None),
            )
            seg_out = segments_dir / f"scene_{b_idx:03d}_{blk_key}_{seg_hash}.mp4"
            if not seg_out.exists() or seg_out.stat().st_size < 1024:
                # Prune stale mismatched versions for this scene index
                for stale in segments_dir.glob(f"scene_{b_idx:03d}_*.mp4"):
                    if stale != seg_out:
                        stale.unlink(missing_ok=True)
                is_vid = rep_seg.asset_type == "video" or asset_file.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm")
                if not is_vid:
                    unique_loops.add((asset_file, getattr(rep_seg, "atmosphere", None), getattr(rep_seg, "visual_mode", None)))
                uncached_tasks.append((rep_seg, seg_out, self.fps, self.target_resolution, exact_dur, exact_frames, None))
            segment_paths.append(seg_out)

        # Pre-bake unique 4s Living Still loops in parallel (deduped by content hash!)
        unique_loop_jobs: Dict[str, Tuple[Path, Optional[str], Optional[str], int, Tuple[int, int], str]] = {}
        for asset_file, atmo, vmode in sorted(unique_loops, key=lambda x: str(x[0])):
            lh = _living_loop_hash(asset_file, atmo, vmode, self.fps, self.target_resolution, 4.0)
            cached_lp = Path("data/cache/living_loops") / f"loop_{lh}.mp4"
            if lh not in unique_loop_jobs and not (cached_lp.exists() and cached_lp.stat().st_size > 4096):
                unique_loop_jobs[lh] = (asset_file, atmo, vmode, self.fps, self.target_resolution, encoder)

        if len(unique_loop_jobs) > 1:
            l_workers = min(4, max(2, (os.cpu_count() or 4) // 2), len(unique_loop_jobs))
            logger.info("Pre-baking %d unique Living Still loops across %d parallel workers...", len(unique_loop_jobs), l_workers)
            with ProcessPoolExecutor(
                max_workers=l_workers,
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                list(pool.map(_bake_living_loop_worker, list(unique_loop_jobs.values())))
        elif len(unique_loop_jobs) == 1:
            _bake_living_loop_worker(next(iter(unique_loop_jobs.values())))

        if len(uncached_tasks) > 1:
            workers = min(4, max(2, (os.cpu_count() or 4) // 2), len(uncached_tasks))
            logger.info("Rendering %d uncached scene blocks across %d parallel workers...", len(uncached_tasks), workers)
            bounded_tasks = [
                (seg, out_p, fps_v, res_v, dur_v, frames_v, 2)
                for (seg, out_p, fps_v, res_v, dur_v, frames_v, _) in uncached_tasks
            ]
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                list(pool.map(_render_block_worker, bounded_tasks))
        elif len(uncached_tasks) == 1:
            _render_block_worker(uncached_tasks[0])

        # Create concat manifest for segments
        concat_txt = ch_render_dir / "segments_concat.txt"
        with open(concat_txt, "w", encoding="utf-8") as f:
            for p in segment_paths:
                # Use forward slashes for FFmpeg compatibility on Windows
                safe_path = str(p.resolve()).replace("\\", "/")
                f.write(f"file '{safe_path}'\n")

        # Concat video track
        video_track = ch_render_dir / "video_track.mp4"
        cmd_concat = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-c",
            "copy",
            str(video_track),
        ]
        res_v = subprocess.run(cmd_concat, capture_output=True, text=True)
        if res_v.returncode != 0:
            raise RuntimeError(f"FFmpeg segment concatenation failed: {res_v.stderr[-400:]}")

        # Mix Audio with Sidechain Ducking (prioritize pre-mixed sound design if present)
        narration_audio = Path(alignment.audio_file)
        sfx_audio = narration_audio.with_name("audio_mastered_with_sfx.wav")
        if sfx_audio.exists():
            logger.info("Using pre-mixed secondary sound design audio -> %s", sfx_audio)
            ducked_audio = sfx_audio
        else:
            bgm_file = ch_render_dir / "ambient_bgm.wav"
            bgm_path = get_or_create_bgm(
                bgm_dir=bgm_dir,
                output_bgm_path=bgm_file,
                required_duration=alignment.total_duration,
            )

            ducked_audio = ch_render_dir / "audio_ducked.wav"
            mix_audio_ducking(
                narration_path=narration_audio,
                bgm_path=bgm_path,
                output_audio_path=ducked_audio,
            )

        # Final muxing: Combine video track + ducked audio + subtitles
        cmd_final = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_track),
            "-i",
            str(ducked_audio),
        ]

        # Resolve subtitle file safely:
        # - burn_subtitles=True: prefer ASS for styled illumination (fallback to SRT)
        # - burn_subtitles=False: strictly require SRT/VTT for mov_text (never feed karaoke ASS into mov_text!)
        if burn_subtitles:
            sub_file = subtitles_path or srt_path
            if sub_file and sub_file.suffix.lower() == ".srt" and sub_file.with_suffix(".ass").exists():
                sub_file = sub_file.with_suffix(".ass")
        else:
            sub_file = None
            for cand in (srt_path, subtitles_path):
                if cand and cand.exists() and cand.suffix.lower() in (".srt", ".vtt"):
                    sub_file = cand
                    break
            if sub_file is None and subtitles_path and subtitles_path.with_suffix(".srt").exists():
                sub_file = subtitles_path.with_suffix(".srt")

        if sub_file and sub_file.exists():
            if burn_subtitles:
                safe_sub = str(sub_file.resolve()).replace("\\", "/").replace(":", "\\:")
                if sub_file.suffix.lower() == ".ass":
                    sub_filter = f"ass='{safe_sub}',{COLOR_OUT_VF}"
                else:
                    sub_filter = (
                        f"subtitles='{safe_sub}':force_style='FontSize=22,"
                        f"PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2.2,Shadow=2.0,MarginV=55',"
                        f"{COLOR_OUT_VF}"
                    )
                cmd_final.extend([
                    "-vf",
                    sub_filter,
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    encoder,
                    *COLOR_OUT_ARGS,
                ])
                if encoder == "libx264":
                    cmd_final.extend(["-preset", "veryfast", "-crf", "19"])
                cmd_final.extend([
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                ])
            else:
                # Embed clean SRT soft subtitle track
                cmd_final.extend([
                    "-i",
                    str(sub_file),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-map",
                    "2:s:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-c:s",
                    "mov_text",
                ])
        else:
            cmd_final.extend([
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ])

        cmd_final.append(str(output_chapter_mp4))
        if burn_subtitles and sub_file and sub_file.exists():
            _run_ffmpeg_with_fallback(cmd_final, encoder, f"chapter {alignment.chapter_index} final mux")
        else:
            res_final = subprocess.run(cmd_final, capture_output=True, text=True)
            if res_final.returncode != 0:
                raise RuntimeError(f"Final chapter muxing failed: {res_final.stderr[-400:]}")

        logger.info("Chapter %d rendered successfully -> %s", alignment.chapter_index, output_chapter_mp4)
        return output_chapter_mp4

    def concatenate_chapters(
        self,
        chapter_mp4_paths: List[Path],
        output_master_mp4: Path,
    ) -> Path:
        """Losslessly concatenates all rendered chapter MP4s into final master video."""
        output_master_mp4.parent.mkdir(parents=True, exist_ok=True)
        concat_txt = output_master_mp4.parent / "master_chapters_concat.txt"

        with open(concat_txt, "w", encoding="utf-8") as f:
            for p in chapter_mp4_paths:
                safe_path = str(p.resolve()).replace("\\", "/")
                f.write(f"file '{safe_path}'\n")

        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-c",
            "copy",
            str(output_master_mp4),
        ]

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Master chapter concatenation failed: {res.stderr[-400:]}")

        logger.info(
            "Master video concatenated losslessly from %d chapters -> %s",
            len(chapter_mp4_paths),
            output_master_mp4,
        )
        return output_master_mp4
