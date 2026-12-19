"""Procedural Evidence Desk & Animated Analog Instrument Renderer.

Generates authentic, legible 1994 Soviet archival documentary visuals at 1080p 30fps:
1. Genstab-style Topographic Maps (`topo_map`) with real elevation contours, marsh hatching,
   crisp Cyrillic labels, animated compass bearing, and acoustic pulse rings.
2. Animated Analog Instruments (`instrument`):
   - `barograph`: M-22AN rotating paper drum & falling pressure trace
   - `cassette_deck`: Legenda-404 spinning cassette reels & audio-reactive VU meter
   - `borehole_probe`: Cross-section casing schematic with descending TXA-0186 brass probe
   - `stopwatch`: Mechanical stopwatch tracking 240s rhythmic anomaly
   - `radio_transceiver`: Angara-1 (3185 kHz USB) panel with TX/RX lamps & audio-reactive S-meter
   - `seismograph_n349`: Scrolling 3-channel GOST 7826-82 millimeter paper & 28 Hz spike
3. Archival Dossiers & Technical Schematics (`dossier`):
   - Aged Soviet forms/logbooks with crisp Cyrillic typography, schematics, and red-pencil marks.

All renders pipe raw RGB frames directly into FFmpeg for fast zero-temp-PNG MP4 output.
"""

import logging
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.drafter import is_character_speaker
from src.plate_compositor import (
    PlateMeta,
    QuadSpec,
    blend_multiply,
    blend_screen,
    compute_perspective_coeffs,
    draw_radial_glow,
    find_hardware_plate_and_meta,
    get_live_film_finish,
    load_plate_meta,
    warp_image_to_quad,
)

logger = logging.getLogger(__name__)

TARGET_W = 1920
TARGET_H = 1080
DEFAULT_FPS = 24

# Verified Cyrillic-capable system font paths on Linux and Windows with graceful fallback
_WIN_FONTS = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
_FONT_PATHS = {
    "mono": [
        "/usr/share/fonts/opentype/urw-base35/NimbusMonoPS-Regular.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        str(_WIN_FONTS / "consola.ttf"),
        str(_WIN_FONTS / "cour.ttf"),
    ],
    "mono_bold": [
        "/usr/share/fonts/opentype/urw-base35/NimbusMonoPS-Bold.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        str(_WIN_FONTS / "consolab.ttf"),
        str(_WIN_FONTS / "courbd.ttf"),
    ],
    "sans": [
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        str(_WIN_FONTS / "segoeui.ttf"),
        str(_WIN_FONTS / "arial.ttf"),
    ],
    "sans_bold": [
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        str(_WIN_FONTS / "segoeuib.ttf"),
        str(_WIN_FONTS / "arialbd.ttf"),
    ],
    "serif": [
        "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        str(_WIN_FONTS / "times.ttf"),
        str(_WIN_FONTS / "georgia.ttf"),
    ],
}

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def load_font(style: str = "mono", size: int = 24) -> ImageFont.FreeTypeFont:
    """Loads a Cyrillic-capable font with caching."""
    key = (style, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]

    candidates = _FONT_PATHS.get(style, _FONT_PATHS["sans"])
    for path in candidates:
        if Path(path).exists():
            try:
                font = ImageFont.truetype(path, size=size)
                _FONT_CACHE[key] = font
                return font
            except Exception:
                continue
    font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def compute_audio_envelope(
    audio_path: Optional[Path],
    start_sec: float,
    duration_sec: float,
    fps: int = DEFAULT_FPS,
) -> np.ndarray:
    """Extracts normalized per-frame RMS amplitude envelope [0..1] for an audio slice."""
    num_frames = max(1, int(round(duration_sec * fps)))
    if not audio_path or not Path(audio_path).exists():
        return np.zeros(num_frames, dtype=np.float32)

    try:
        info = sf.info(str(audio_path))
        sr = info.samplerate
        start_frame = max(0, int(start_sec * sr))
        read_frames = max(1, int(duration_sec * sr))
        data, _ = sf.read(
            str(audio_path),
            start=start_frame,
            frames=read_frames,
            dtype="float32",
            always_2d=False,
        )
        if data.ndim == 2:
            data = np.mean(data, axis=1)
        if len(data) == 0:
            return np.zeros(num_frames, dtype=np.float32)

        samples_per_vid_frame = max(1, len(data) // num_frames)
        env = np.zeros(num_frames, dtype=np.float32)
        for i in range(num_frames):
            s0 = i * samples_per_vid_frame
            s1 = min(len(data), s0 + samples_per_vid_frame)
            if s1 > s0:
                rms = float(np.sqrt(np.mean(data[s0:s1] ** 2)))
                env[i] = rms

        # Normalize robustly with slight smoothing
        peak = max(0.05, float(np.percentile(env, 98)))
        env = np.clip(env / peak, 0.0, 1.0)
        # Smooth needle inertia
        smoothed = np.zeros_like(env)
        cur = 0.0
        for i in range(num_frames):
            alpha = 0.38 if env[i] > cur else 0.16
            cur = cur + alpha * (env[i] - cur)
            smoothed[i] = cur
        return smoothed
    except Exception as exc:
        logger.warning("Failed to compute audio envelope from %s: %s", audio_path, exc)
        return np.zeros(num_frames, dtype=np.float32)


def compute_audio_waveform(
    audio_path: Optional[Path],
    start_sec: float,
    duration_sec: float,
    fps: int = DEFAULT_FPS,
    points_per_frame: int = 96,
) -> np.ndarray:
    """Extracts normalized per-frame PCM waveform slices [-1..1] for oscilloscope traces."""
    num_frames = max(1, int(round(duration_sec * fps)))
    if not audio_path or not Path(audio_path).exists():
        return np.zeros((num_frames, points_per_frame), dtype=np.float32)

    try:
        info = sf.info(str(audio_path))
        sr = info.samplerate
        start_frame = max(0, int(start_sec * sr))
        read_frames = max(1, int(duration_sec * sr))
        data, _ = sf.read(
            str(audio_path),
            start=start_frame,
            frames=read_frames,
            dtype="float32",
            always_2d=False,
        )
        if data.ndim == 2:
            data = np.mean(data, axis=1)
        if len(data) == 0:
            return np.zeros((num_frames, points_per_frame), dtype=np.float32)

        peak = max(0.05, float(np.percentile(np.abs(data), 99)))
        norm_data = np.clip(data / peak, -1.0, 1.0)
        samples_per_vid_frame = max(points_per_frame, len(norm_data) // num_frames)
        waves = np.zeros((num_frames, points_per_frame), dtype=np.float32)
        for i in range(num_frames):
            s0 = min(len(norm_data) - 1, i * (len(norm_data) // max(1, num_frames)))
            s1 = min(len(norm_data), s0 + samples_per_vid_frame)
            if s1 - s0 >= 2:
                idx = np.linspace(s0, s1 - 1, points_per_frame).astype(np.int32)
                waves[i] = norm_data[idx]
        return waves
    except Exception as exc:
        logger.warning("Failed to compute audio waveform from %s: %s", audio_path, exc)
        return np.zeros((num_frames, points_per_frame), dtype=np.float32)


def _add_paper_texture_and_vignette(
    img: Image.Image,
    grain_strength: float = 9.0,
    vignette_strength: float = 0.45,
    warm_tungsten: bool = True,
) -> Image.Image:
    """Applies tactile archival paper/film grain and soft tungsten vignette."""
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape

    rng = np.random.default_rng(1994)
    grain = rng.normal(0.0, grain_strength, size=(h, w, 1)).astype(np.float32)
    arr += grain

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / (w * 0.5)
    ny = (yy - h * 0.5) / (h * 0.5)
    dist2 = nx * nx + ny * ny

    vig = np.clip(1.0 - vignette_strength * (dist2 ** 1.15), 0.25, 1.0)[..., np.newaxis]
    arr *= vig

    if warm_tungsten:
        # Subtle warm tungsten center falloff toward cool slate edges
        center_glow = np.clip(1.0 - 0.65 * dist2, 0.0, 1.0)[..., np.newaxis]
        arr[..., 0] += center_glow[..., 0] * 6.0
        arr[..., 2] -= (1.0 - center_glow[..., 0]) * 4.0

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _build_drift_vf(
    num_frames: int,
    drift_amp: float = 0.025,
    camera_crop: Optional[Sequence[float]] = None,
    w: int = TARGET_W,
    h: int = TARGET_H,
) -> str:
    """Builds C-accelerated FFmpeg cosine-eased camera drift filter (eliminates PIL affine overhead)."""
    if drift_amp <= 0.0005 and not camera_crop:
        return ""
    if camera_crop and len(camera_crop) == 4:
        x0, y0, x1, y1 = [float(v) for v in camera_crop]
    else:
        x0, y0, x1, y1 = 0.0, 0.0, float(w), float(h)
    cw = max(16.0, x1 - x0)
    ch = max(16.0, y1 - y0)
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    n_max = max(1, num_frames - 1)
    ease = f"(0.5*(1-cos(PI*min(n,{n_max})/{n_max})))"
    shrink = f"(1-{drift_amp:.5f}*{ease})"
    return (
        f"crop=w='{cw:.2f}*{shrink}':h='{ch:.2f}*{shrink}':"
        f"x='{cx:.2f}-out_w/2':y='{cy:.2f}-out_h/2',"
        f"scale={w}:{h}:flags=bicubic,"
    )


class _FFmpegPipeWriter:
    """Streams raw 1080p RGB frames directly into FFmpeg MP4 encoder."""

    def __init__(
        self,
        output_path: Path,
        width: int = TARGET_W,
        height: int = TARGET_H,
        fps: int = DEFAULT_FPS,
        extra_vf: str = "",
    ):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height
        self.fps = fps
        self.extra_vf = extra_vf
        self.proc: Optional[subprocess.Popen] = None

    def __enter__(self) -> "_FFmpegPipeWriter":
        vf_str = (
            f"{self.extra_vf}"
            "scale=in_range=full:out_range=tv:out_color_matrix=bt709,"
            "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv,format=yuv420p"
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{self.width}x{self.height}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-vf",
            vf_str,
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-pix_fmt",
            "yuv420p",
            str(self.output_path),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return self

    def write_frame(self, img: Image.Image) -> None:
        if img.size != (self.width, self.height):
            img = img.resize((self.width, self.height), Image.Resampling.BILINEAR)
        if img.mode != "RGB":
            img = img.convert("RGB")
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(img.tobytes())

    def write_raw(self, raw_bytes: bytes) -> None:
        """Writes pre-packed 1080p rgb24 bytes directly to FFmpeg without PIL conversion."""
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(raw_bytes)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.proc is not None:
            if self.proc.stdin:
                self.proc.stdin.close()
            stderr_bytes = self.proc.stderr.read() if self.proc.stderr else b""
            ret = self.proc.wait()
            if ret != 0 and exc_type is None:
                raise RuntimeError(f"FFmpeg pipe render failed for {self.output_path}: {stderr_bytes.decode(errors='ignore')[-400:]}")


def _render_2x_rgba(size: Tuple[int, int], draw_fn) -> Image.Image:
    """Renders vector art onto a 2x supersampled RGBA canvas and LANCZOS-downsamples for crisp AA."""
    w, h = size
    hi = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(hi, "RGBA")
    draw_fn(d, 2)
    return hi.resize((w, h), Image.Resampling.LANCZOS)


def _apply_camera_drift(
    img: Image.Image,
    prog: float,
    base_crop: Optional[Sequence[float]] = None,
    zoom_delta: float = 0.045,
) -> Image.Image:
    """Applies smooth cosine-eased subpixel camera push-in via BICUBIC affine transform."""
    ease = 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, prog))))
    if base_crop and len(base_crop) == 4:
        x0, y0, x1, y1 = [float(v) for v in base_crop]
    else:
        x0, y0, x1, y1 = 0.0, 0.0, float(TARGET_W), float(TARGET_H)

    cw = x1 - x0
    ch = y1 - y0
    shrink = 1.0 - zoom_delta * ease
    nw = cw * shrink
    nh = ch * shrink
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    sx0 = cx - nw * 0.5
    sy0 = cy - nh * 0.5

    # Map output pixel (X, Y) in 0..TARGET_W x 0..TARGET_H -> input (sx0 + X*(nw/TARGET_W), ...)
    ax = nw / float(TARGET_W)
    ay = nh / float(TARGET_H)
    return img.transform(
        (TARGET_W, TARGET_H),
        Image.Transform.AFFINE,
        (ax, 0.0, sx0, 0.0, ay, sy0),
        resample=Image.Resampling.BICUBIC,
    )


def _apply_camera_drift_u8(
    arr_u8: np.ndarray,
    prog: float,
    base_crop: Optional[Sequence[float]] = None,
    zoom_delta: float = 0.025,
) -> np.ndarray:
    """Fast cosine-eased camera drift operating on uint8 HxWx3 buffers via PIL BICUBIC."""
    if zoom_delta <= 0.0005 and not base_crop:
        return arr_u8
    img = Image.fromarray(arr_u8, mode="RGB")
    drifted = _apply_camera_drift(img, prog, base_crop=base_crop, zoom_delta=zoom_delta)
    return np.asarray(drifted, dtype=np.uint8)


_WOOD_DESK_CACHE: Dict[Tuple[int, int, int], Image.Image] = {}


def _build_wood_desk_base(w: int = TARGET_W, h: int = TARGET_H, seed: int = 1994) -> Image.Image:
    """Generates subtle dark weathered wooden workbench surface, cached across renders."""
    key = (w, h, seed)
    if key in _WOOD_DESK_CACHE:
        return _WOOD_DESK_CACHE[key].copy()

    cache_file = Path("data/cache/evidence_bases") / f"wood_desk_{w}x{h}_s{seed}.png"
    if cache_file.exists():
        try:
            loaded = Image.open(cache_file).convert("RGB")
            if loaded.size == (w, h):
                _WOOD_DESK_CACHE[key] = loaded
                return loaded.copy()
        except Exception:
            pass

    rng = np.random.default_rng(seed)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    grain = (
        np.sin(yy * 210.0 + np.sin(xx * 9.0) * 2.4) * 3.5
        + np.sin(yy * 520.0 + xx * 14.0) * 1.8
        + rng.normal(0.0, 1.5, (h, w)).astype(np.float32)
    )
    # Horizontal plank seams
    seams = np.zeros((h, w), dtype=np.float32)
    for py in (220, 490, 760):
        seams[max(0, py - 2) : min(h, py + 2), :] = -11.0

    r = np.clip(38.0 + grain + seams, 12, 70)
    g = np.clip(31.0 + grain * 0.85 + seams, 10, 58)
    b = np.clip(25.0 + grain * 0.70 + seams, 8, 48)
    img = Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")
    _WOOD_DESK_CACHE[key] = img
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        img.save(cache_file)
    except Exception:
        pass
    return img.copy()


# -------------------------------------------------------------------------
# 1. GENSTAB TOPOGRAPHIC MAP RENDERER
# -------------------------------------------------------------------------

def _build_topo_base(params: Dict[str, Any]) -> Tuple[Image.Image, List[Dict[str, Any]]]:
    """Builds full-resolution 1080p Soviet Genstab-style topographic map canvas (terrain + grid)."""
    w, h = TARGET_W, TARGET_H

    # Full-resolution elevation field for crisp 1px minor & 2px major contour lines
    gx = np.linspace(0, 4.2, w, dtype=np.float32)
    gy = np.linspace(0, 2.6, h, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    elev = (
        np.sin(xx * 1.6 + 0.4) * np.cos(yy * 1.4 - 0.3) * 1.2
        + np.sin(xx * 3.1 - yy * 2.2) * 0.45
        + np.exp(-((xx - 1.5) ** 2 + (yy - 1.35) ** 2) * 2.8) * 1.5  # Dry hillock (Сухой Бугор)
        - np.exp(-((xx - 2.9) ** 2 + (yy - 1.1) ** 2) * 1.6) * 0.9   # Peat basin
    )

    arr = np.empty((h, w, 3), dtype=np.float32)
    arr[..., 0] = 192.0
    arr[..., 1] = 186.0
    arr[..., 2] = 162.0

    # Subtle paper fiber modulation
    rng = np.random.default_rng(1984)
    fiber = rng.normal(0.0, 2.8, (h, w, 1)).astype(np.float32)
    arr += fiber

    marsh_mask = elev < 0.25
    arr[marsh_mask, 0] -= 15.0
    arr[marsh_mask, 1] -= 8.0
    arr[marsh_mask, 2] -= 2.0

    dry_mask = elev > 0.65
    arr[dry_mask, 0] += 7.0
    arr[dry_mask, 1] += 3.0
    arr[dry_mask, 2] -= 7.0

    # Tactile NW relief hillshade from elevation gradient (zero render-time overhead)
    gy, gx = np.gradient(elev)
    hillshade = np.clip(-gx * 16.0 - gy * 16.0, -14.0, 14.0)[..., None]
    arr += hillshade

    # Subtle authentic Genstab paper fold creases (vertical center + horizontal third)
    x_coord = np.arange(w, dtype=np.float32)[None, :]
    y_coord = np.arange(h, dtype=np.float32)[:, None]
    v_fold = np.exp(-((x_coord - w * 0.5) / 6.0) ** 2) * (-11.0) + np.exp(-((x_coord - w * 0.5 - 5.0) / 5.0) ** 2) * 6.0
    h_fold = np.exp(-((y_coord - h * 0.48) / 5.5) ** 2) * (-9.0) + np.exp(-((y_coord - h * 0.48 - 4.0) / 4.5) ** 2) * 5.0
    arr += (v_fold + h_fold)[..., None]

    # Minor contours + thicker index contours
    levels_min = np.floor((elev + 2.0) * 5.0)
    c_min = np.zeros_like(elev, dtype=bool)
    c_min[:-1, :] |= levels_min[:-1, :] != levels_min[1:, :]
    c_min[:, :-1] |= levels_min[:, :-1] != levels_min[:, 1:]

    levels_maj = np.floor((elev + 2.0) * 1.25)
    c_maj = np.zeros_like(elev, dtype=bool)
    c_maj[:-1, :] |= levels_maj[:-1, :] != levels_maj[1:, :]
    c_maj[:, :-1] |= levels_maj[:, :-1] != levels_maj[:, 1:]
    c_maj[1:, :] |= c_maj[:-1, :]

    arr[c_min] = np.array([138, 118, 92], dtype=np.float32)
    arr[c_maj] = np.array([106, 86, 62], dtype=np.float32)

    base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(base)

    # Soviet topographic marsh symbols (horizontal dashed hatches in lowlands)
    step_y = 26
    step_x = 34
    for py in range(105, h - 90, step_y):
        for px in range(95, w - 95, step_x):
            e_val = elev[py, px]
            if e_val < 0.15 and ((px + py) % 3 != 0):
                draw.line([(px, py), (px + 14, py)], fill=(94, 112, 116), width=1)
                if (px // step_x + py // step_y) % 4 == 0:
                    draw.line([(px + 4, py - 3), (px + 4, py)], fill=(94, 112, 116), width=1)
                    draw.line([(px + 9, py - 4), (px + 9, py)], fill=(94, 112, 116), width=1)

    # Smooth river / stream meanders via 2x AA overlay
    def _draw_streams(sd: ImageDraw.ImageDraw, sc: int) -> None:
        s1 = [(p[0] * sc, p[1] * sc) for p in [(1180, 95), (1230, 240), (1210, 410), (1285, 580), (1245, 760), (1320, 980)]]
        s2 = [(p[0] * sc, p[1] * sc) for p in [(120, 690), (340, 620), (540, 560), (740, 540)]]
        sd.line(s1, fill=(72, 104, 122, 235), width=5 * sc, joint="curve")
        sd.line(s2, fill=(78, 108, 122, 225), width=3 * sc, joint="curve")

    streams_ov = _render_2x_rgba((w, h), _draw_streams)
    base = Image.alpha_composite(base.convert("RGBA"), streams_ov).convert("RGB")
    draw = ImageDraw.Draw(base)

    # Kilometer grid lines & bright legible coordinate border
    margin = 74
    draw.rectangle([margin, margin, w - margin, h - margin], outline=(38, 38, 34), width=3)
    draw.rectangle([margin - 8, margin - 8, w - margin + 8, h - margin + 8], outline=(42, 42, 38), width=1)

    grid_font = load_font("mono_bold", 16)
    grid_step = 180
    for i, gx_pos in enumerate(range(margin + 160, w - margin - 60, grid_step)):
        draw.line([(gx_pos, margin), (gx_pos, h - margin)], fill=(86, 88, 78), width=1)
        draw.text((gx_pos - 10, margin - 26), f"{44 + i}", fill=(24, 24, 20), font=grid_font)
        draw.text((gx_pos - 10, h - margin + 10), f"{44 + i}", fill=(24, 24, 20), font=grid_font)

    for j, gy_pos in enumerate(range(margin + 140, h - margin - 40, grid_step)):
        draw.line([(margin, gy_pos), (w - margin, gy_pos)], fill=(86, 88, 78), width=1)
        draw.text((margin - 36, gy_pos - 9), f"{18 - j}", fill=(24, 24, 20), font=grid_font)
        draw.text((w - margin + 14, gy_pos - 9), f"{18 - j}", fill=(24, 24, 20), font=grid_font)

    # Header & Map Sheet Title
    hdr_font = load_font("mono_bold", 22)
    sub_font = load_font("mono", 17)
    sheet_code = params.get("sheet_code", "O-37-087-Б  (БРЕЙТОВО-ВОСТОК)")
    coords = params.get("coordinates", "58°24'14\" С.Ш.   38°16'38\" В.Д.   МАСШТАБ 1:25 000")
    draw.text((margin + 16, 22), f"ГЕНШТАБ СССР  •  ЛИСТ {sheet_code}", fill=(26, 26, 22), font=hdr_font)
    draw.text((w - margin - 640, 26), coords, fill=(38, 38, 32), font=sub_font)

    nodes = params.get("nodes") or [
        {"id": "station", "label": "СТАНЦИЯ №42\n(СУХОЙ БУГОР)", "x": 660, "y": 540, "symbol": "station"},
        {"id": "pit7", "label": "ШУРФ №7\n(ПИКЕТ 14+200)", "x": 1240, "y": 490, "symbol": "target"},
        {"id": "duker", "label": "ДЮКЕР В-3\n(КВ. 47-14)", "x": 310, "y": 595, "symbol": "node"},
        {"id": "zheleznoe", "label": "УР. ЖЕЛЕЗНОЕ\n(КВ. 44-11)", "x": 420, "y": 240, "symbol": "unknown"},
    ]

    # Bottom Legend Box
    small_font = load_font("mono", 16)
    legend_route = params.get("legend_route", "▲ КОНТРОЛЬНЫЙ ШУРФ / АЗИМУТ 85°")
    draw.rectangle([margin + 24, h - margin - 115, margin + 470, h - margin - 20], fill=(204, 198, 174), outline=(45, 45, 40), width=2)
    draw.text((margin + 40, h - margin - 102), "УСЛОВНЫЕ ОБОЗНАЧЕНИЯ:", fill=(30, 30, 28), font=small_font)
    draw.text((margin + 40, h - margin - 74), "■ ПОСТ НАБЛЮДЕНИЯ ЦТРЭ", fill=(35, 35, 32), font=small_font)
    draw.text((margin + 40, h - margin - 48), legend_route, fill=(145, 35, 30), font=small_font)

    return base, nodes


def _draw_topo_nodes_overlay(nodes: List[Dict[str, Any]]) -> Image.Image:
    """Renders crisp node symbols & label pills ABOVE animated route lines so routes never cross text."""
    label_font = load_font("mono_bold", 20)
    small_font = load_font("mono", 16)
    ov = Image.new("RGBA", (TARGET_W, TARGET_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")

    for node in nodes:
        nx, ny = int(node["x"]), int(node["y"])
        sym = node.get("symbol", "node")
        if sym == "station":
            draw.rectangle([nx - 10, ny - 10, nx + 10, ny + 10], fill=(35, 35, 32, 255), outline=(225, 220, 200, 255), width=2)
        elif sym == "target":
            draw.polygon([(nx, ny - 13), (nx + 12, ny + 9), (nx - 12, ny + 9)], fill=(158, 38, 32, 255), outline=(30, 20, 20, 255))
        elif sym == "unknown":
            draw.line([(nx - 9, ny - 9), (nx + 9, ny + 9)], fill=(95, 42, 38, 255), width=3)
            draw.line([(nx - 9, ny + 9), (nx + 9, ny - 9)], fill=(95, 42, 38, 255), width=3)
        else:
            draw.ellipse([nx - 8, ny - 8, nx + 8, ny + 8], fill=(48, 52, 48, 255), outline=(215, 210, 190, 255), width=2)

        lines = node["label"].split("\n")
        box_w = max(len(line) for line in lines) * 13 + 22
        box_h = len(lines) * 24 + 12
        # Place label pill offset cleanly according to node placement
        offset_dir = node.get("label_side", "right")
        lx = (nx - box_w - 18) if offset_dir == "left" else (nx + 18)
        ly = ny - box_h // 2
        draw.rectangle([lx + 3, ly + 3, lx + box_w + 3, ly + box_h + 3], fill=(40, 38, 32, 65))
        draw.rectangle([lx, ly, lx + box_w, ly + box_h], fill=(214, 209, 188, 248), outline=(58, 56, 48, 240), width=1)
        for idx, line in enumerate(lines):
            f_use = label_font if idx == 0 else small_font
            draw.text((lx + 11, ly + 6 + idx * 24), line, fill=(24, 24, 22, 255), font=f_use)
    return ov


def render_topo_map(
    output_path: Path,
    duration: float,
    params: Optional[Dict[str, Any]] = None,
    fps: int = DEFAULT_FPS,
) -> Path:
    """Renders an animated 1080p MP4 Genstab topographic map with bearing route, AA compass & pulses."""
    params = params or {}
    base_img, nodes = _build_topo_base(params)
    nodes_ov = _draw_topo_nodes_overlay(nodes)
    num_frames = max(1, int(round(duration * fps)))

    src_idx = int(params.get("route_from_idx", 0))
    dst_idx = int(params.get("route_to_idx", 1 if len(nodes) > 1 else 0))
    src_node = nodes[min(src_idx, len(nodes) - 1)]
    dst_node = nodes[min(dst_idx, len(nodes) - 1)]
    x0, y0 = int(src_node["x"]), int(src_node["y"])
    x1, y1 = int(dst_node["x"]), int(dst_node["y"])
    route_label = params.get("route_label", "АЗИМУТ 85° • ДИСТАНЦИЯ 600 М")
    bearing_deg = float(params.get("bearing_deg", 85.0))
    pulse_enabled = bool(params.get("pulse", True))

    mono_bold = load_font("mono_bold", 20)
    mono_sm = load_font("mono", 16)
    finish = get_live_film_finish(grain_strength=4.5, vignette_strength=0.30, warm_tungsten=True)

    # Pre-render static 2x compass dial bezel with drop shadow & glass glare once
    cx_c, cy_c, cr = TARGET_W - 195, 195, 76
    compass_sz = (cr * 2 + 44, cr * 2 + 44)

    def _draw_compass_dial(cd: ImageDraw.ImageDraw, sc: int) -> None:
        ccx, ccy = (compass_sz[0] // 2) * sc, (compass_sz[1] // 2) * sc
        rr = cr * sc
        # Soft cast shadow under brass compass
        cd.ellipse([ccx - rr - 6 * sc, ccy - rr - 4 * sc, ccx + rr + 18 * sc, ccy + rr + 20 * sc],
                   fill=(24, 22, 18, 110))
        cd.ellipse([ccx - rr - 10 * sc, ccy - rr - 10 * sc, ccx + rr + 10 * sc, ccy + rr + 10 * sc],
                   fill=(52, 48, 38, 250), outline=(186, 158, 98, 255), width=4 * sc)
        cd.ellipse([ccx - rr - 3 * sc, ccy - rr - 3 * sc, ccx + rr + 3 * sc, ccy + rr + 3 * sc],
                   outline=(118, 96, 52, 255), width=2 * sc)
        cd.ellipse([ccx - rr, ccy - rr, ccx + rr, ccy + rr],
                   fill=(218, 212, 192, 252), outline=(45, 45, 42, 255), width=2 * sc)
        for deg in range(0, 360, 15):
            rad = math.radians(deg - 90)
            r_in = rr - ((12 if deg % 45 == 0 else 6) * sc)
            cd.line(
                [(ccx + r_in * math.cos(rad), ccy + r_in * math.sin(rad)),
                 (ccx + (rr - 2 * sc) * math.cos(rad), ccy + (rr - 2 * sc) * math.sin(rad))],
                fill=(40, 40, 38, 225),
                width=(2 if deg % 90 == 0 else 1) * sc,
            )
        # Subtle glass specular arc top-left
        cd.arc([ccx - rr + 8 * sc, ccy - rr + 8 * sc, ccx + rr - 8 * sc, ccy + rr - 8 * sc],
               195, 258, fill=(255, 252, 240, 130), width=4 * sc)

    compass_dial_img = _render_2x_rgba(compass_sz, _draw_compass_dial)
    cd_draw = ImageDraw.Draw(compass_dial_img)
    cd_draw.text((compass_sz[0] // 2 - 5, compass_sz[1] // 2 - cr + 14), "С", fill=(155, 32, 28, 255), font=mono_sm)

    # Precompute RGB + alpha arrays for fast compositing without 1080p PIL RGBA churn
    base_rgb = base_img.convert("RGB")
    nodes_rgb_ov = nodes_ov
    comp_dx, comp_dy = cx_c - compass_sz[0] // 2, cy_c - compass_sz[1] // 2
    nodes_arr = np.asarray(nodes_rgb_ov, dtype=np.float32)
    nodes_a = (nodes_arr[..., 3:4] / 255.0)
    nodes_c = nodes_arr[..., :3] * nodes_a

    # Pre-bake static nodes & compass dial onto a clean base? Nodes go OVER route/pulse,
    # so composite nodes only over dirty bbox or fast numpy blend!
    base_f = np.asarray(base_rgb, dtype=np.float32)
    static_with_nodes = Image.fromarray(
        np.clip(base_f * (1.0 - nodes_a) + nodes_c, 0, 255).astype(np.uint8), mode="RGB"
    )
    static_with_nodes_rgba = static_with_nodes.convert("RGBA")
    static_with_nodes_rgba.alpha_composite(compass_dial_img, dest=(comp_dx, comp_dy))
    static_with_nodes = static_with_nodes_rgba.convert("RGB")

    drift_vf = _build_drift_vf(num_frames, drift_amp=0.045, w=TARGET_W, h=TARGET_H)
    with _FFmpegPipeWriter(output_path, TARGET_W, TARGET_H, fps, extra_vf=drift_vf) as writer:
        for f_idx in range(num_frames):
            t = f_idx / float(fps)
            f_prog = f_idx / max(1.0, float(num_frames - 1))
            prog = min(1.0, (f_idx + 1) / max(1.0, num_frames * 0.55))

            frame_img = static_with_nodes.copy()
            # 1. Animated route line & acoustic shockwaves (drawn on small ROI + re-apply nodes in ROI)
            cur_x = x0 + (x1 - x0) * prog
            cur_y = y0 + (y1 - y0) * prog
            route_draw = ImageDraw.Draw(frame_img, "RGBA")
            steps = max(2, int(math.hypot(cur_x - x0, cur_y - y0) / 14))
            for s in range(0, steps, 2):
                p0 = s / float(steps)
                p1 = min(1.0, (s + 1) / float(steps))
                sx0, sy0 = x0 + (cur_x - x0) * p0, y0 + (cur_y - y0) * p0
                sx1, sy1 = x0 + (cur_x - x0) * p1, y0 + (cur_y - y0) * p1
                route_draw.line([(sx0, sy0), (sx1, sy1)], fill=(168, 34, 28, 225), width=4)

            if pulse_enabled and prog > 0.40:
                pulse_patch_sz = 230
                cycle = (t * 0.55) % 1.0

                def _draw_pulse(pd: ImageDraw.ImageDraw, sc: int) -> None:
                    pc = (pulse_patch_sz // 2) * sc
                    r1 = (16 + cycle * 92) * sc
                    a1 = int(210 * (1.0 - cycle))
                    pd.ellipse([pc - r1, pc - r1, pc + r1, pc + r1], outline=(175, 35, 28, a1), width=3 * sc)
                    if cycle > 0.35:
                        c2 = (cycle - 0.35) / 0.65
                        r2 = (16 + c2 * 68) * sc
                        a2 = int(155 * (1.0 - c2))
                        pd.ellipse([pc - r2, pc - r2, pc + r2, pc + r2], outline=(175, 35, 28, a2), width=2 * sc)

                p_ov = _render_2x_rgba((pulse_patch_sz, pulse_patch_sz), _draw_pulse)
                px_dest = x1 - pulse_patch_sz // 2
                py_dest = y1 - pulse_patch_sz // 2
                patch_bg = frame_img.crop((px_dest, py_dest, px_dest + pulse_patch_sz, py_dest + pulse_patch_sz)).convert("RGBA")
                patch_bg.alpha_composite(p_ov)
                frame_img.paste(patch_bg.convert("RGB"), (px_dest, py_dest))

            # Re-stamp crisp node pills only around route/pulse dirty region
            rx0 = max(0, min(x0, x1) - 240)
            ry0 = max(0, min(y0, y1) - 140)
            rx1 = min(TARGET_W, max(x0, x1) + 260)
            ry1 = min(TARGET_H, max(y0, y1) + 140)
            roi_base = frame_img.crop((rx0, ry0, rx1, ry1)).convert("RGBA")
            roi_base.alpha_composite(nodes_rgb_ov.crop((rx0, ry0, rx1, ry1)))
            frame_img.paste(roi_base.convert("RGB"), (rx0, ry0))

            # Route callout pill above midpoint
            if prog > 0.25:
                pill_d = ImageDraw.Draw(frame_img, "RGBA")
                mx = int(max(100, min(TARGET_W - 480, (x0 + x1) * 0.5 - 165)))
                my = int(max(95, min(TARGET_H - 130, (y0 + y1) * 0.5 - 64)))
                pill_w = max(280, len(route_label) * 13 + 24)
                pill_d.rectangle([mx - 5, my - 2, mx + pill_w + 3, my + 30], fill=(24, 22, 18, 70))
                pill_d.rectangle([mx - 8, my - 5, mx + pill_w, my + 27], fill=(216, 210, 188, 242), outline=(145, 34, 28, 235), width=2)
                pill_d.text((mx + 2, my), route_label, fill=(145, 28, 22, 255), font=mono_bold)

            # 3. Brass surveyor compass needle (ROI-only 2x AA!)
            wobble = math.sin(t * 3.8) * 3.5 * max(0.0, 1.0 - prog)
            ang = math.radians(bearing_deg - 90 + wobble)

            def _draw_needle(nd: ImageDraw.ImageDraw, sc: int) -> None:
                ccx, ccy = (compass_sz[0] // 2) * sc, (compass_sz[1] // 2) * sc
                nd.line([(ccx, ccy), (ccx + 54 * sc * math.cos(ang), ccy + 54 * sc * math.sin(ang))], fill=(172, 30, 25, 255), width=4 * sc)
                nd.line([(ccx, ccy), (ccx - 32 * sc * math.cos(ang), ccy - 32 * sc * math.sin(ang))], fill=(40, 45, 55, 255), width=3 * sc)
                nd.ellipse([ccx - 5 * sc, ccy - 5 * sc, ccx + 5 * sc, ccy + 5 * sc], fill=(175, 150, 95, 255))

            needle_roi = _render_2x_rgba(compass_sz, _draw_needle)
            comp_patch = frame_img.crop((comp_dx, comp_dy, comp_dx + compass_sz[0], comp_dy + compass_sz[1])).convert("RGBA")
            comp_patch.alpha_composite(needle_roi)
            frame_img.paste(comp_patch.convert("RGB"), (comp_dx, comp_dy))

            writer.write_raw(finish.apply_grain_u8(np.asarray(frame_img, dtype=np.uint8), f_idx).tobytes())

    return output_path


# -------------------------------------------------------------------------
# 2. ANIMATED ANALOG INSTRUMENTS RENDERER
# -------------------------------------------------------------------------

def _render_barograph(output_path: Path, duration: float, fps: int, params: Dict[str, Any]) -> Path:
    """Renders Barograph M-22AN cylindrical paper drum with co-scrolling falling pressure trace."""
    num_frames = max(1, int(round(duration * fps)))
    title_font = load_font("mono_bold", 26)
    sm_font = load_font("mono", 18)

    # Wood workbench below & dark atmospheric studio wall above
    wood = _build_wood_desk_base(TARGET_W, TARGET_H, seed=1993)
    bg = Image.new("RGB", (TARGET_W, TARGET_H), (20, 23, 25))
    bg.paste(wood.crop((0, 770, TARGET_W, TARGET_H)), (0, 770))

    draw_bg = ImageDraw.Draw(bg)
    draw_bg.line([(0, 770), (TARGET_W, 770)], fill=(78, 66, 50), width=3)
    # Brass base plate of M-22AN with subtle bevel
    draw_bg.rectangle([280, 720, 1640, 795], fill=(116, 94, 54), outline=(48, 38, 22), width=3)
    draw_bg.line([(282, 722), (1638, 722)], fill=(158, 132, 82), width=2)
    draw_bg.text((310, 744), "БАРОГРАФ МЕТЕОРОЛОГИЧЕСКИЙ М-22АН  •  ГИДРОМЕТСЛУЖБА СССР", fill=(222, 208, 174), font=sm_font)

    drum_x0, drum_y0, drum_x1, drum_y1 = 460, 220, 1260, 700
    draw_bg.rectangle([drum_x0, drum_y0 - 22, drum_x1, drum_y0], fill=(125, 102, 58), outline=(55, 45, 25), width=2)
    draw_bg.rectangle([drum_x0, drum_y1, drum_x1, drum_y1 + 22], fill=(125, 102, 58), outline=(55, 45, 25), width=2)

    # Pre-render 2x AA aneroid capsule stack on right side
    def _draw_capsules(cd: ImageDraw.ImageDraw, sc: int) -> None:
        for k in range(5):
            cy = (560 - k * 28) * sc
            cd.ellipse([1420 * sc, cy, 1560 * sc, cy + 22 * sc], fill=(148, 122, 74, 255), outline=(60, 48, 26, 255), width=2 * sc)
            cd.ellipse([1440 * sc, cy + 4 * sc, 1510 * sc, cy + 10 * sc], fill=(185, 158, 105, 110))
        cd.rectangle([1475 * sc, 270 * sc, 1505 * sc, 570 * sc], fill=(74, 78, 80, 255), outline=(35, 38, 40, 255), width=2 * sc)

    cap_ov = _render_2x_rgba((TARGET_W, TARGET_H), _draw_capsules)
    bg = Image.alpha_composite(bg.convert("RGBA"), cap_ov).convert("RGB")
    draw_bg = ImageDraw.Draw(bg)
    draw_bg.text((310, 90), "НЕПРЕРЫВНАЯ РЕГИСТРАЦИЯ АТМОСФЕРНОГО ДАВЛЕНИЯ", fill=(192, 196, 186), font=title_font)

    # Precompute cylindrical drum shading LUT (bright center, soft curved falloff at left/right edges)
    drum_w = drum_x1 - drum_x0
    drum_h = drum_y1 - drum_y0
    cyl_u = np.linspace(-1.0, 1.0, drum_w, dtype=np.float32)[None, :]
    cyl_shade = (0.76 + 0.24 * np.sqrt(np.clip(1.0 - cyl_u ** 2, 0.0, 1.0)))[..., np.newaxis]
    paper_base = np.full((drum_h, drum_w, 3), [210.0, 206.0, 190.0], dtype=np.float32) * cyl_shade
    paper_base_img = Image.fromarray(np.clip(paper_base, 0, 255).astype(np.uint8))

    finish = get_live_film_finish(grain_strength=5.0, vignette_strength=0.38, warm_tungsten=True)

    drift_vf = _build_drift_vf(num_frames, drift_amp=0.045, w=TARGET_W, h=TARGET_H)
    with _FFmpegPipeWriter(output_path, TARGET_W, TARGET_H, fps, extra_vf=drift_vf) as writer:
        for f_idx in range(num_frames):
            t = f_idx / float(fps)
            prog = f_idx / max(1.0, float(num_frames - 1))
            frame = bg.copy()
            frame.paste(paper_base_img, (drum_x0, drum_y0))
            d = ImageDraw.Draw(frame)

            # Horizontal pressure lines (770 down to 730 mmHg)
            for p_idx, mm in enumerate([770, 760, 750, 740, 730]):
                py = drum_y0 + 45 + p_idx * 95
                d.line([(drum_x0, py), (drum_x1, py)], fill=(150, 156, 144), width=1 if mm != 750 else 2)
                d.text((drum_x0 + 12, py - 20), f"{mm}", fill=(85, 92, 84), font=sm_font)

            # Cylindrical foreshortened vertical time grid scrolling left
            scroll_t = t * 0.18
            for k_grid in range(-8, 12):
                # World angular phase on cylinder [-pi/2 .. pi/2]
                theta = (k_grid * 0.24 - (scroll_t % 0.24))
                if abs(theta) < 1.38:
                    gx = int((drum_x0 + drum_x1) * 0.5 + math.sin(theta) * (drum_w * 0.48))
                    if drum_x0 < gx < drum_x1:
                        d.line([(gx, drum_y0), (gx, drum_y1)], fill=(162, 168, 155), width=1)

            # Co-scrolling falling purple-ink barograph trace (evaluated in paper-world time!)
            pen_x = drum_x1 - 120
            pts = []
            for px in range(drum_x0 + 36, pen_x + 1, 4):
                # Map screen x back to physical paper time so existing ink moves left with grid
                paper_age = (pen_x - px) / float(pen_x - drum_x0 - 36)
                world_u = max(0.0, 1.0 - paper_age + scroll_t * 0.14)
                drop = min(310.0, (world_u ** 1.45) * 235.0)
                jitter = math.sin(world_u * 26.0) * 1.4
                pts.append((px, drum_y0 + 82 + drop + jitter))

            # Render pen curve & mechanical arm with 2x AA on drum/arm overlay
            pen_y = pts[-1][1]
            pivot_x, pivot_y = 1490, 340

            def _draw_trace_and_arm(td: ImageDraw.ImageDraw, sc: int) -> None:
                if len(pts) >= 2:
                    td.line([(p[0] * sc, p[1] * sc) for p in pts], fill=(92, 42, 118, 240), width=4 * sc, joint="curve")
                td.line([(pivot_x * sc, pivot_y * sc), (pen_x * sc, pen_y * sc)], fill=(162, 138, 84, 255), width=5 * sc)
                td.ellipse([(pen_x - 6) * sc, (pen_y - 6) * sc, (pen_x + 6) * sc, (pen_y + 6) * sc],
                           fill=(80, 35, 105, 255), outline=(30, 20, 30, 255), width=2 * sc)

            frame_rgba = Image.alpha_composite(frame.convert("RGBA"), _render_2x_rgba((TARGET_W, TARGET_H), _draw_trace_and_arm))
            fd = ImageDraw.Draw(frame_rgba)
            cur_mm = 744.2 - 3.8 * prog
            fd.rectangle([280, 145, 650, 195], fill=(28, 32, 34), outline=(85, 92, 86), width=1)
            fd.text((296, 158), f"ДАВЛЕНИЕ: {cur_mm:.1f} ММ РТ. СТ.", fill=(215, 195, 140), font=sm_font)

            writer.write_raw(finish.apply_grain_u8(np.asarray(frame_rgba.convert("RGB"), dtype=np.uint8), f_idx).tobytes())
    return output_path


def _render_cassette_deck(
    output_path: Path,
    duration: float,
    fps: int,
    params: Dict[str, Any],
    audio_path: Optional[Path] = None,
    audio_start: float = 0.0,
) -> Path:
    """Renders Legenda-404 tape recorder with threaded tape path, AA spools & voice-reactive VU meter."""
    num_frames = max(1, int(round(duration * fps)))
    env = compute_audio_envelope(audio_path, audio_start, duration, fps=fps)

    title_font = load_font("mono_bold", 26)
    sm_font = load_font("mono", 18)
    vu_font = load_font("mono", 13)
    label_txt = params.get("cassette_label", "ЗАПИСЬ № 8  •  СТАНЦИЯ 42  •  24.10.1994  17:40")

    wood = _build_wood_desk_base(TARGET_W, TARGET_H, seed=1992)
    bg = wood.copy()
    d = ImageDraw.Draw(bg)
    # Brushed metal chassis with recessed window and beveled keys
    d.rectangle([264, 144, 1664, 944], fill=(14, 15, 16))
    d.rectangle([260, 140, 1660, 940], fill=(42, 45, 47), outline=(92, 96, 98), width=4)
    d.rectangle([290, 170, 1630, 910], fill=(28, 31, 33), outline=(62, 66, 68), width=2)
    d.text((330, 195), "МАГНИТОФОН «ЛЕГЕНДА-404»  •  КАССЕТА МК-60", fill=(198, 204, 194), font=title_font)

    # Cassette shell (MK-60)
    d.rectangle([420, 270, 1500, 740], fill=(48, 50, 52), outline=(96, 100, 102), width=3)
    for sx, sy in [(444, 294), (1476, 294), (444, 716), (1476, 716)]:
        d.ellipse([sx - 8, sy - 8, sx + 8, sy + 8], fill=(86, 90, 92), outline=(30, 32, 34), width=1)
        d.line([(sx - 5, sy - 3), (sx + 5, sy + 3)], fill=(26, 28, 30), width=2)
    d.rectangle([470, 310, 1450, 410], fill=(196, 190, 170), outline=(80, 78, 70), width=2)
    d.text((510, 344), label_txt, fill=(32, 32, 30), font=title_font)

    # Tape viewing window + lower bridge with guide rollers & capstan
    d.rectangle([580, 435, 1340, 620], fill=(20, 22, 24), outline=(105, 110, 112), width=3)
    d.polygon([(560, 740), (620, 650), (1300, 650), (1360, 740)], fill=(34, 36, 38), outline=(76, 80, 82))
    for rx in (595, 1325):
        d.ellipse([rx - 14, 680, rx + 14, 708], fill=(120, 124, 126), outline=(45, 48, 50), width=2)
    d.rectangle([890, 668, 1030, 718], fill=(82, 86, 88), outline=(40, 42, 44), width=2)

    # Bottom transport keys with 3D highlight edge
    for i, lbl in enumerate(["ЗАПИСЬ", "ВОСПР.", "ПЕРЕМ.", "СТОП", "ПАУЗА"]):
        kx = 420 + i * 215
        fill_col = (128, 38, 34) if i == 0 else (62, 66, 68)
        d.rectangle([kx, 785, kx + 195, 875], fill=fill_col, outline=(115, 118, 115), width=2)
        d.line([(kx + 2, 787), (kx + 193, 787)], fill=(155, 155, 150) if i != 0 else (180, 75, 70), width=2)
        d.text((kx + 42, 818), lbl, fill=(228, 228, 220), font=sm_font)

    # Pre-render static VU meter housing (right side of deck)
    vx, vy, vw, vh = 1365, 195, 240, 125
    d.rectangle([vx, vy, vx + vw, vy + vh], fill=(214, 200, 156), outline=(55, 55, 50), width=3)
    d.text((vx + 68, vy + 96), "дБ  УРОВЕНЬ", fill=(42, 42, 38), font=vu_font)

    def _draw_vu_scale(vd: ImageDraw.ImageDraw, sc: int) -> None:
        cx_v, cy_v = (vw // 2) * sc, (vh - 30) * sc
        r_v = 72 * sc
        vd.arc([cx_v - r_v, cy_v - r_v, cx_v + r_v, cy_v + r_v], 210, 330, fill=(38, 38, 36, 255), width=2 * sc)
        vd.arc([cx_v - r_v, cy_v - r_v, cx_v + r_v, cy_v + r_v], 294, 330, fill=(178, 42, 35, 255), width=4 * sc)
        for tick_deg in range(210, 331, 15):
            rad = math.radians(tick_deg)
            x_in = cx_v + (r_v - 10 * sc) * math.cos(rad)
            y_in = cy_v + (r_v - 10 * sc) * math.sin(rad)
            x_out = cx_v + r_v * math.cos(rad)
            y_out = cy_v + r_v * math.sin(rad)
            vd.line([(x_in, y_in), (x_out, y_out)], fill=(168, 38, 32, 255) if tick_deg >= 294 else (38, 38, 36, 255), width=2 * sc)

    vu_scale_ov = _render_2x_rgba((vw, vh), _draw_vu_scale)
    bg_rgba = bg.convert("RGBA")
    bg_rgba.alpha_composite(vu_scale_ov, dest=(vx, vy))
    bg = bg_rgba.convert("RGB")

    finish = get_live_film_finish(grain_strength=5.2, vignette_strength=0.38, warm_tungsten=True)
    l_cx, r_cx, reel_y = 755, 1165, 528

    drift_vf = _build_drift_vf(num_frames, drift_amp=0.045, w=TARGET_W, h=TARGET_H)
    with _FFmpegPipeWriter(output_path, TARGET_W, TARGET_H, fps, extra_vf=drift_vf) as writer:
        for f_idx in range(num_frames):
            t = f_idx / float(fps)
            prog = f_idx / max(1.0, float(num_frames - 1))
            level = float(env[f_idx]) if f_idx < len(env) else 0.15

            frame_rgba = bg.convert("RGBA")

            # 2x AA spinning tape reels + continuous magnetic tape ribbon to guide rollers
            l_rad = int(96 - 16 * prog)
            r_rad = int(72 + 16 * prog)

            def _draw_reels_and_tape(rd: ImageDraw.ImageDraw, sc: int) -> None:
                # Tape path from outer edges of reels around rollers across capstan
                rd.line([( (l_cx - l_rad + 6) * sc, (reel_y + 18) * sc), (595 * sc, 694 * sc), (1325 * sc, 694 * sc), ((r_cx + r_rad - 6) * sc, (reel_y + 18) * sc)],
                        fill=(68, 44, 32, 240), width=4 * sc, joint="curve")
                for cx, tape_r, spd in [(l_cx, l_rad, -2.2), (r_cx, r_rad, -2.6)]:
                    rd.ellipse([(cx - tape_r) * sc, (reel_y - tape_r) * sc, (cx + tape_r) * sc, (reel_y + tape_r) * sc],
                               fill=(26, 22, 20, 255), outline=(58, 52, 48, 255), width=2 * sc)
                    rd.ellipse([(cx - 42) * sc, (reel_y - 42) * sc, (cx + 42) * sc, (reel_y + 42) * sc],
                               fill=(206, 202, 192, 255), outline=(80, 80, 78, 255), width=2 * sc)
                    rd.ellipse([(cx - 18) * sc, (reel_y - 18) * sc, (cx + 18) * sc, (reel_y + 18) * sc], fill=(35, 36, 38, 255))
                    for tooth in range(6):
                        ang = t * spd + tooth * (math.pi / 3.0)
                        tx0, ty0 = (cx + 20 * math.cos(ang)) * sc, (reel_y + 20 * math.sin(ang)) * sc
                        tx1, ty1 = (cx + 38 * math.cos(ang)) * sc, (reel_y + 38 * math.sin(ang)) * sc
                        rd.line([(tx0, ty0), (tx1, ty1)], fill=(65, 65, 62, 255), width=5 * sc)

                # VU needle stays strictly inside scale radius above "дБ УРОВЕНЬ"
                n_deg = 216.0 + level * 108.0
                n_rad = math.radians(n_deg)
                piv_x, piv_y = (vx + vw // 2) * sc, (vy + vh - 30) * sc
                rd.line([(piv_x, piv_y), (piv_x + 68 * sc * math.cos(n_rad), piv_y + 68 * sc * math.sin(n_rad))],
                        fill=(165, 34, 28, 255), width=3 * sc)
                rd.ellipse([piv_x - 5 * sc, piv_y - 5 * sc, piv_x + 5 * sc, piv_y + 5 * sc], fill=(35, 35, 32, 255))

            reels_ov = _render_2x_rgba((TARGET_W, TARGET_H), _draw_reels_and_tape)
            frame_rgba = Image.alpha_composite(frame_rgba, reels_ov)

            fd = ImageDraw.Draw(frame_rgba)
            led_on = int(t * 2.0) % 2 == 0
            fd.ellipse([330, 290, 356, 316], fill=(220, 48, 36) if led_on else (95, 28, 24), outline=(140, 140, 135))
            fd.text((322, 326), "ЗАП", fill=(200, 120, 110), font=sm_font)

            rgb_frame = frame_rgba.convert("RGB")
            arr_f = np.asarray(rgb_frame, dtype=np.float32)
            if led_on:
                draw_radial_glow(arr_f, 343, 303, 28, (235, 65, 42), intensity=0.55)
            writer.write_raw(finish.apply_grain_u8(np.clip(arr_f, 0, 255).astype(np.uint8), f_idx).tobytes())
    return output_path


def _render_borehole_probe(output_path: Path, duration: float, fps: int, params: Dict[str, Any]) -> Path:
    """Renders textured geological cross-section of Borehole #7 with TXA-0186 brass probe."""
    num_frames = max(1, int(round(duration * fps)))
    title_font = load_font("mono_bold", 26)
    sm_font = load_font("mono", 18)
    lg_font = load_font("mono_bold", 42)
    start_depth = float(params.get("start_depth", 0.20))
    target_depth = float(params.get("target_depth", 4.70))

    bg = Image.new("RGB", (TARGET_W, TARGET_H), (20, 24, 26))
    sx0, sy0, sx1, sy1 = 120, 155, 1180, 965
    strata = [
        (155, 265, (46, 56, 44), "0.0 м — СФАГНУМ / ВЕРХОВОЙ МХОВИК"),
        (265, 530, (48, 42, 34), "1.5 м — НАСЫЩЕННЫЙ ТОРФ (ВОДА)"),
        (530, 785, (34, 35, 38), "3.2 м — ДОННЫЙ САПРОПЕЛЬ"),
        (785, 965, (56, 53, 48), "4.7 м — ПЛОТНАЯ КОРЕННАЯ ГЛИНА"),
    ]

    # Textured organic soil grain in NumPy (peat fibers & mineral speckles)
    rng = np.random.default_rng(7014)
    arr_bg = np.asarray(bg, dtype=np.float32)
    for y_top, y_bot, col, _ in strata:
        sh = y_bot - y_top
        sw = sx1 - sx0
        soil_noise = rng.normal(0.0, 4.5, (sh, sw, 1)).astype(np.float32)
        # Horizontal sedimentary streaks
        streaks = np.sin(np.linspace(0, sh * 0.45, sh)[:, None, None]) * 3.0
        patch = np.full((sh, sw, 3), col, dtype=np.float32) + soil_noise + streaks
        arr_bg[y_top:y_bot, sx0:sx1] = np.clip(patch, 10, 240)
    bg = Image.fromarray(arr_bg.astype(np.uint8))

    d = ImageDraw.Draw(bg)
    d.rectangle([sx0, sy0, sx1, sy1], outline=(94, 100, 96), width=2)
    for y_top, _, _, lbl in strata:
        d.line([(sx0, y_top), (sx1, y_top)], fill=(86, 92, 86), width=1)
        d.text((sx0 + 28, y_top + 16), lbl, fill=(190, 195, 184), font=sm_font)

    # Vertical asbestos-cement pipe (150mm), lowered below header text
    pipe_x0, pipe_x1 = 620, 740
    d.rectangle([pipe_x0, 146, pipe_x1, 905], fill=(18, 22, 24), outline=(145, 150, 144), width=6)
    d.rectangle([1230, 155, 1800, 965], fill=(24, 28, 30), outline=(90, 96, 92), width=2)
    d.text((120, 62), params.get("title", "ПИКЕТ 14+200  •  КОНТРОЛЬНЫЙ ШУРФ №7  •  ЗОНД ТХА-0186"), fill=(205, 210, 200), font=title_font)
    d.text((1265, 190), "ДИАМЕТР ТРУБЫ: 150 ММ", fill=(165, 172, 165), font=sm_font)
    d.text((1265, 225), "ПРОЕКТНАЯ ГЛУБИНА: 5.20 М", fill=(165, 172, 165), font=sm_font)

    finish = get_live_film_finish(grain_strength=5.0, vignette_strength=0.36, warm_tungsten=False)

    drift_vf = _build_drift_vf(num_frames, drift_amp=0.045, w=TARGET_W, h=TARGET_H)
    with _FFmpegPipeWriter(output_path, TARGET_W, TARGET_H, fps, extra_vf=drift_vf) as writer:
        for f_idx in range(num_frames):
            t = f_idx / float(fps)
            prog = f_idx / max(1.0, float(num_frames - 1))
            frame_rgba = bg.convert("RGBA")

            if start_depth >= target_depth - 0.1:
                # Subsequent scene: probe already resting at 4.70m vibrating at 28 Hz
                depth_m = target_depth
                is_vibrating = True
            else:
                descend = min(1.0, prog / 0.52)
                depth_m = start_depth + descend * (target_depth - start_depth)
                is_vibrating = prog > 0.62

            probe_frac = (depth_m - 0.20) / 4.50
            probe_y = int(152 + max(0.0, min(1.0, probe_frac)) * 625)
            cable_shake = math.sin(t * 55.0) * 3.0 if is_vibrating else 0.0
            cx = (pipe_x0 + pipe_x1) // 2 + cable_shake

            def _draw_probe_and_rings(pd: ImageDraw.ImageDraw, sc: int) -> None:
                pd.line([(cx * sc, 142 * sc), (cx * sc, probe_y * sc)], fill=(195, 200, 205, 255), width=3 * sc)
                # Shaded brass cylinder TXA-0186
                pd.rectangle([(cx - 22) * sc, probe_y * sc, (cx + 22) * sc, (probe_y + 78) * sc],
                             fill=(176, 146, 76, 255), outline=(72, 58, 28, 255), width=2 * sc)
                pd.rectangle([(cx - 14) * sc, probe_y * sc, (cx - 4) * sc, (probe_y + 78) * sc],
                             fill=(212, 184, 112, 150))
                pd.rectangle([(cx - 14) * sc, (probe_y + 12) * sc, (cx + 14) * sc, (probe_y + 24) * sc],
                             fill=(218, 190, 118, 255))

                if is_vibrating:
                    pulse_t = (t * 0.9) % 1.0
                    pr = (30 + pulse_t * 360) * sc
                    pa = int(215 * (1.0 - pulse_t))
                    pd.ellipse([cx * sc - pr, (probe_y + 40) * sc - pr, cx * sc + pr, (probe_y + 40) * sc + pr],
                               outline=(205, 68, 52, pa), width=4 * sc)

            frame_rgba = Image.alpha_composite(frame_rgba, _render_2x_rgba((TARGET_W, TARGET_H), _draw_probe_and_rings))
            fd = ImageDraw.Draw(frame_rgba)
            fd.text((1265, 325), "ТЕКУЩАЯ ГЛУБИНА:", fill=(160, 168, 160), font=sm_font)
            fd.text((1265, 360), f"{depth_m:0.2f} М", fill=(224, 218, 185), font=lg_font)

            tension_kg = 4.2 + probe_frac * 2.5 + (18.5 if is_vibrating else 0.0)
            status = "УПОР В ПЛОТНУЮ МАССУ (28 ГЦ)" if is_vibrating else "ШТАТНОЕ ПОГРУЖЕНИЕ"
            st_col = (215, 78, 62) if is_vibrating else (145, 185, 148)
            fd.text((1265, 465), f"НАТЯЖЕНИЕ ТРОСА: {tension_kg:0.1f} КГ", fill=(185, 190, 182), font=sm_font)
            fd.text((1265, 515), status, fill=st_col, font=sm_font)

            writer.write_raw(finish.apply_grain_u8(np.asarray(frame_rgba.convert("RGB"), dtype=np.uint8), f_idx).tobytes())
    return output_path


def _render_stopwatch(output_path: Path, duration: float, fps: int, params: Dict[str, Any]) -> Path:
    """Renders 2x-antialiased Komandirskie stopwatch with 30-min subdial & narration-synced 240s pulse."""
    num_frames = max(1, int(round(duration * fps)))
    title_font = load_font("mono_bold", 26)
    sm_font = load_font("mono", 18)
    xs_font = load_font("mono", 13)
    lg_font = load_font("mono_bold", 44)
    dial_num_font = load_font("mono_bold", 24)

    # Sync 240s climax to narration sentence rather than trailing last 1s
    pulse_frac = max(0.30, min(0.75, float(params.get("pulse_frac", 0.52))))

    wood = _build_wood_desk_base(TARGET_W, TARGET_H, seed=1990)
    bg = wood.copy()
    d = ImageDraw.Draw(bg)
    d.text((140, 75), "ХРОНОМЕТРАЖ АКУСТИЧЕСКОГО ИМПУЛЬСА  •  ШУРФ №7", fill=(205, 210, 200), font=title_font)

    cx, cy, r = 560, 520, 290
    sub_cx, sub_cy, sub_r = cx, cy - 115, 62

    def _draw_watch_case(wd: ImageDraw.ImageDraw, sc: int) -> None:
        wcx, wcy, wr = cx * sc, cy * sc, r * sc
        # Top winding crown + drop shadow
        wd.ellipse([wcx - wr - 18 * sc, wcy - wr - 18 * sc, wcx + wr + 30 * sc, wcy + wr + 30 * sc], fill=(12, 12, 10, 120))
        wd.rectangle([(cx - 26) * sc, (cy - r - 56) * sc, (cx + 26) * sc, (cy - r - 20) * sc],
                     fill=(102, 106, 108, 255), outline=(40, 42, 44, 255), width=3 * sc)
        wd.ellipse([wcx - wr - 24 * sc, wcy - wr - 24 * sc, wcx + wr + 24 * sc, wcy + wr + 24 * sc],
                   fill=(86, 90, 92, 255), outline=(38, 40, 42, 255), width=6 * sc)
        wd.ellipse([wcx - wr, wcy - wr, wcx + wr, wcy + wr],
                   fill=(216, 212, 196, 255), outline=(45, 45, 42, 255), width=3 * sc)
        for sec in range(60):
            ang = math.radians(sec * 6 - 90)
            r_in = wr - ((26 if sec % 5 == 0 else 12) * sc)
            wd.line([(wcx + r_in * math.cos(ang), wcy + r_in * math.sin(ang)),
                     (wcx + (wr - 6 * sc) * math.cos(ang), wcy + (wr - 6 * sc) * math.sin(ang))],
                    fill=(32, 32, 30, 255), width=(3 if sec % 5 == 0 else 1) * sc)
        # 30-minute sub-dial inside main dial
        scx, scy, sr = sub_cx * sc, sub_cy * sc, sub_r * sc
        wd.ellipse([scx - sr, scy - sr, scx + sr, scy + sr], fill=(204, 198, 180, 255), outline=(72, 70, 65, 255), width=2 * sc)
        for m_tick in range(0, 30, 5):
            ang = math.radians(m_tick * 12 - 90)
            wd.line([(scx + (sr - 9 * sc) * math.cos(ang), scy + (sr - 9 * sc) * math.sin(ang)),
                     (scx + (sr - 2 * sc) * math.cos(ang), scy + (sr - 2 * sc) * math.sin(ang))],
                    fill=(36, 36, 34, 255), width=2 * sc)

    watch_ov = _render_2x_rgba((TARGET_W, TARGET_H), _draw_watch_case)
    bg_rgba = Image.alpha_composite(bg.convert("RGBA"), watch_ov)
    bd = ImageDraw.Draw(bg_rgba)
    for val, deg in [("60", 0), ("15", 90), ("30", 180), ("45", 270)]:
        rad = math.radians(deg - 90)
        nx, ny = cx + (r - 52) * math.cos(rad) - 14, cy + (r - 52) * math.sin(rad) - 14
        bd.text((nx, ny), val, fill=(32, 32, 30), font=dial_num_font)
    bd.text((sub_cx - 10, sub_cy + 14), "МИН", fill=(75, 72, 66), font=xs_font)
    bd.text((cx - 72, cy + 72), "КОМАНДИРСКИЕ", fill=(65, 65, 60), font=sm_font)
    # Right telemetry panel
    bd.rectangle([1020, 220, 1780, 820], fill=(22, 26, 28, 238), outline=(78, 84, 80, 255), width=2)
    bd.text((1060, 255), "ФИКСАЦИЯ ПЕРИОДИЧНОСТИ (Т):", fill=(175, 182, 174), font=sm_font)
    bd.text((1060, 535), "АКУСТИЧЕСКИЙ ИНДИКАТОР (28 ГЦ):", fill=(175, 182, 174), font=sm_font)
    bg = bg_rgba.convert("RGB")

    finish = get_live_film_finish(grain_strength=5.0, vignette_strength=0.38, warm_tungsten=True)

    drift_vf = _build_drift_vf(num_frames, drift_amp=0.045, w=TARGET_W, h=TARGET_H)
    with _FFmpegPipeWriter(output_path, TARGET_W, TARGET_H, fps, extra_vf=drift_vf) as writer:
        for f_idx in range(num_frames):
            prog = f_idx / max(1.0, float(num_frames - 1))
            # Time mapping: reach 240s right at pulse_frac so visual peak matches narration!
            if prog <= pulse_frac:
                sim_sec = (prog / pulse_frac) * 240.0
            else:
                sim_sec = 240.0 + ((prog - pulse_frac) / max(0.01, 1.0 - pulse_frac)) * 18.0
            frame_rgba = bg.convert("RGBA")

            s_ang = math.radians((sim_sec % 60.0) * 6.0 - 90.0)
            m_ang = math.radians((sim_sec / 60.0) * 12.0 - 90.0)  # 30-min sub-dial (12 deg/min)
            hit_240 = sim_sec >= 239.5

            def _draw_hands(hd: ImageDraw.ImageDraw, sc: int) -> None:
                # 30-min subdial hand
                scx, scy = sub_cx * sc, sub_cy * sc
                hd.line([(scx, scy), (scx + 42 * sc * math.cos(m_ang), scy + 42 * sc * math.sin(m_ang))],
                        fill=(35, 38, 42, 255), width=4 * sc)
                hd.ellipse([scx - 4 * sc, scy - 4 * sc, scx + 4 * sc, scy + 4 * sc], fill=(35, 38, 42, 255))
                # Sweeping second hand
                wcx, wcy = cx * sc, cy * sc
                hd.line([(wcx - 35 * sc * math.cos(s_ang), wcy - 35 * sc * math.sin(s_ang)),
                         (wcx + 248 * sc * math.cos(s_ang), wcy + 248 * sc * math.sin(s_ang))],
                        fill=(172, 35, 28, 255), width=3 * sc)
                hd.ellipse([wcx - 10 * sc, wcy - 10 * sc, wcx + 10 * sc, wcy + 10 * sc], fill=(50, 50, 48, 255))

            frame_rgba = Image.alpha_composite(frame_rgba, _render_2x_rgba((TARGET_W, TARGET_H), _draw_hands))
            fd = ImageDraw.Draw(frame_rgba)

            mm_i = int(sim_sec // 60)
            ss_i = int(sim_sec % 60)
            fd.text((1060, 305), f"{mm_i:02d}:{ss_i:02d}  ({int(sim_sec):03d} СЕК)", fill=(224, 218, 186), font=lg_font)

            fd.text((1060, 405), "60 СЕК:  ТИШИНА", fill=(140, 150, 142) if sim_sec < 60 else (185, 195, 185), font=sm_font)
            fd.text((1060, 440), "120 СЕК: ТИШИНА", fill=(140, 150, 142) if sim_sec < 120 else (185, 195, 185), font=sm_font)
            fd.text((1060, 475), f"240 СЕК: {'ПОВТОРНЫЙ УДАР!' if hit_240 else '...'}",
                    fill=(220, 72, 58) if hit_240 else (140, 150, 142), font=sm_font)

            wx0, wy0, wx1, wy1 = 1060, 580, 1730, 770
            fd.rectangle([wx0, wy0, wx1, wy1], fill=(16, 20, 18), outline=(70, 82, 72), width=2)
            mid_y = (wy0 + wy1) // 2
            pts = []
            pulse_age = sim_sec - 240.0
            for x in range(wx0 + 10, wx1 - 10, 3):
                norm = (x - (wx0 + 10)) / float(wx1 - wx0 - 20)
                amp = 3.0
                if hit_240:
                    decay = math.exp(-max(0.0, pulse_age) * 0.14)
                    amp += 74.0 * decay * math.exp(-((norm - 0.55) * 14.0) ** 2)
                pts.append((x, mid_y + math.sin(x * 0.45 + f_idx * 0.6) * amp))
            fd.line(pts, fill=(215, 80, 62) if hit_240 else (120, 175, 130), width=3)

            writer.write_raw(finish.apply_grain_u8(np.asarray(frame_rgba.convert("RGB"), dtype=np.uint8), f_idx).tobytes())
    return output_path


def _render_radio_transceiver_photoreal(
    output_path: Path,
    plate_path: Path,
    meta: PlateMeta,
    duration: float,
    fps: int,
    params: Dict[str, Any],
    audio_path: Optional[Path] = None,
    audio_start: float = 0.0,
) -> Path:
    """Composites real PCM CRT scope, kicking S-meter, TX/RX lamps & rain onto photographic desk plate."""
    num_frames = max(1, int(round(duration * fps)))
    env = compute_audio_envelope(audio_path, audio_start, duration, fps=fps)
    waves = compute_audio_waveform(audio_path, audio_start, duration, fps=fps, points_per_frame=96)
    speaker_spans = params.get("speaker_spans", [])

    # Load and gently sharpen photographic base to 1080p
    with Image.open(plate_path) as im:
        base_plate = im.convert("RGB").resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)
        base_plate = base_plate.filter(ImageFilter.UnsharpMask(radius=1.1, percent=45, threshold=2))
    base_arr = np.asarray(base_plate, dtype=np.float32)

    # Precompute local homography coeffs + dark CRT phosphor glass mask for oscilloscope quad
    scope_spec = meta.screen_quads.get("oscilloscope")
    scope_box = None
    scope_coeffs = None
    scope_mask_f = None
    if scope_spec is not None:
        pts = scope_spec.points
        sx0 = max(0, int(min(p[0] for p in pts)) - 4)
        sy0 = max(0, int(min(p[1] for p in pts)) - 4)
        sx1 = min(TARGET_W, int(math.ceil(max(p[0] for p in pts))) + 4)
        sy1 = min(TARGET_H, int(math.ceil(max(p[1] for p in pts))) + 4)
        scope_box = (sx0, sy0, sx1, sy1)
        sw, sh = sx1 - sx0, sy1 - sy0
        local_quad = [[p[0] - sx0, p[1] - sy0] for p in pts]
        scope_coeffs = compute_perspective_coeffs((220, 90), local_quad)
        sc_mask = Image.new("L", (sw, sh), 0)
        ImageDraw.Draw(sc_mask).polygon([(p[0], p[1]) for p in local_quad], fill=235)
        scope_mask_f = (np.asarray(sc_mask.filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32) / 255.0)[..., np.newaxis]

    # Precompute S-meter scale face & bounding-box homography
    smeter_spec = meta.meters.get("s_meter")
    meter_box = None
    meter_coeffs = None
    meter_scale_img = None
    if smeter_spec is not None:
        pts = smeter_spec.quad
        mx0 = max(0, int(min(p[0] for p in pts)) - 2)
        my0 = max(0, int(min(p[1] for p in pts)) - 2)
        mx1 = min(TARGET_W, int(math.ceil(max(p[0] for p in pts))) + 2)
        my1 = min(TARGET_H, int(math.ceil(max(p[1] for p in pts))) + 2)
        meter_box = (mx0, my0, mx1, my1)
        mw_src, mh_src = 220, 96
        local_quad = [[p[0] - mx0, p[1] - my0] for p in pts]
        meter_coeffs = compute_perspective_coeffs((mw_src, mh_src), local_quad)

        def _draw_meter_bg(md: ImageDraw.ImageDraw, sc: int) -> None:
            px = smeter_spec.pivot_rel[0] * mw_src * sc
            py = smeter_spec.pivot_rel[1] * mh_src * sc
            rad = min(mw_src * 0.44, mh_src * smeter_spec.needle_len_rel * 1.02) * sc
            md.arc([px - rad, py - rad, px + rad, py + rad], smeter_spec.min_deg, smeter_spec.max_deg,
                   fill=(42, 36, 26, 220), width=2 * sc)
            md.arc([px - rad, py - rad, px + rad, py + rad], 292, smeter_spec.max_deg,
                   fill=(175, 38, 28, 220), width=3 * sc)
            for td in range(int(smeter_spec.min_deg), int(smeter_spec.max_deg) + 1, 12):
                tr = math.radians(td)
                md.line([(px + (rad - 7 * sc) * math.cos(tr), py + (rad - 7 * sc) * math.sin(tr)),
                         (px + rad * math.cos(tr), py + rad * math.sin(tr))],
                        fill=(42, 36, 26, 220), width=2 * sc)

        meter_scale_img = _render_2x_rgba((mw_src, mh_src), _draw_meter_bg).convert("RGB")
        # Tint pale parchment backlight into scale canvas for multiply blend
        m_bg = Image.new("RGB", (mw_src, mh_src), smeter_spec.backlight_color)
        meter_scale_img = Image.composite(meter_scale_img, m_bg, Image.fromarray(
            np.where(np.asarray(meter_scale_img).sum(axis=2) > 0, 220, 0).astype(np.uint8)
        ))

    # Precompute window rain mask & looping rain sheet if window_rain quad exists
    win_spec = meta.screen_quads.get("window_rain")
    win_box = None
    win_mask_f = None
    win_rain_sheet = None
    if win_spec is not None:
        pts = win_spec.points
        wx0 = max(0, int(min(p[0] for p in pts)))
        wy0 = max(0, int(min(p[1] for p in pts)))
        wx1 = min(TARGET_W, int(math.ceil(max(p[0] for p in pts))))
        wy1 = min(TARGET_H, int(math.ceil(max(p[1] for p in pts))))
        win_box = (wx0, wy0, wx1, wy1)
        ww, wh = wx1 - wx0, wy1 - wy0
        mask_im = Image.new("L", (ww, wh), 0)
        ImageDraw.Draw(mask_im).polygon([(p[0] - wx0, p[1] - wy0) for p in pts], fill=255)
        win_mask_f = (np.asarray(mask_im.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32) / 255.0)[..., np.newaxis]
        rng_w = np.random.default_rng(1994)
        rain_im = Image.new("RGB", (ww, wh), (0, 0, 0))
        rd = ImageDraw.Draw(rain_im)
        for _ in range(95):
            rx = float(rng_w.uniform(0, ww))
            ry = float(rng_w.uniform(0, wh))
            rl = float(rng_w.uniform(18, 42))
            rc = int(rng_w.integers(90, 170))
            rd.line([(rx, ry), (rx - 3, ry + rl)], fill=(rc, rc + 8, rc + 14), width=1)
        win_rain_sheet = np.asarray(rain_im.filter(ImageFilter.GaussianBlur(0.8)), dtype=np.float32)

    # Precompute subtle typed radio watch logbook on desk_logbook quad if present
    log_spec = meta.screen_quads.get("desk_logbook")
    if log_spec is not None:
        log_w, log_h = 360, 220
        log_sheet = Image.new("RGBA", (log_w, log_h), (255, 255, 255, 0))
        ld = ImageDraw.Draw(log_sheet, "RGBA")
        l_font = load_font("mono", 14)
        ld.text((18, 18), "ВАХТЕННЫЙ ЖУРНАЛ РАДИОСВЯЗИ", fill=(48, 44, 40, 200), font=l_font)
        ld.line([(18, 42), (330, 42)], fill=(70, 65, 58, 160), width=1)
        for row_i, row_txt in enumerate([
            "18:02  ШУРФ 7: ИМПУЛЬС 28 ГЦ",
            "18:06  ПЕРИОД: 240.0 СЕК",
            "19:15  СЕАНС: 3185 кГц ВБП",
            "19:18  ЗАПРОС: СЕВЕР-4 (БРЕЙТОВО)",
        ]):
            ry = 56 + row_i * 34
            ld.line([(18, ry + 22), (330, ry + 22)], fill=(120, 114, 102, 90), width=1)
            ld.text((20, ry), row_txt, fill=(42, 38, 34, 195), font=l_font)
        _LocalQuadWarper((log_w, log_h), log_spec).composite(base_arr, log_sheet)

    cam_angle = str(params.get("camera_angle", "wide_desk"))
    crop_box = meta.camera_crops.get(cam_angle) or meta.camera_crops.get("wide_desk")
    finish = get_live_film_finish(grain_strength=4.5, vignette_strength=0.30, warm_tungsten=True)
    base_arr *= finish.vig
    if finish.r_shift is not None and finish.b_shift is not None:
        base_arr[..., 0] += finish.r_shift
        base_arr[..., 2] += finish.b_shift
    base_u8 = np.clip(base_arr, 0, 255).astype(np.uint8)

    drift_vf = _build_drift_vf(num_frames, drift_amp=0.045, camera_crop=crop_box, w=TARGET_W, h=TARGET_H)
    with _FFmpegPipeWriter(output_path, TARGET_W, TARGET_H, fps, extra_vf=drift_vf) as writer:
        for f_idx in range(num_frames):
            t = f_idx / float(fps)
            prog = f_idx / max(1.0, float(num_frames - 1))
            level = float(env[f_idx]) if f_idx < len(env) else 0.15
            wave_slice = waves[f_idx] if f_idx < len(waves) else np.zeros(96, dtype=np.float32)

            active_spk = "character"
            for sp0, sp1, spk in speaker_spans:
                if sp0 <= t <= sp1:
                    active_spk = spk
                    break
            is_tx = is_character_speaker(active_spk)
            is_rx = active_spk == "radio"

            frame_u8 = base_u8.copy()

            # 1. Window rain streaks gently falling behind cabin glass
            if win_box is not None and win_mask_f is not None and win_rain_sheet is not None:
                wx0, wy0, wx1, wy1 = win_box
                shift_y = int(t * 420.0) % (wy1 - wy0)
                rolled = np.roll(win_rain_sheet, shift_y, axis=0)
                patch = frame_u8[wy0:wy1, wx0:wx1].astype(np.float32)
                blended = blend_screen(patch, rolled, opacity=win_spec.opacity if win_spec else 0.32)
                frame_u8[wy0:wy1, wx0:wx1] = np.clip(patch * (1.0 - win_mask_f) + blended * win_mask_f, 0, 255).astype(np.uint8)

            # 2. Perspective-mapped glowing phosphor CRT oscilloscope (real voice PCM + bloom)
            if scope_box is not None and scope_coeffs is not None:
                sx0, sy0, sx1, sy1 = scope_box
                sw, sh = sx1 - sx0, sy1 - sy0
                scope_src = Image.new("RGB", (220, 90), (0, 0, 0))
                sd = ImageDraw.Draw(scope_src)
                col_core = (155, 235, 165) if is_rx else (245, 208, 115)
                col_glow = (70, 175, 90) if is_rx else (185, 130, 45)
                pts_sc = []
                n_pts = len(wave_slice)
                for i_p in range(n_pts):
                    px = 12.0 + (i_p / float(max(1, n_pts - 1))) * 196.0
                    carrier = math.sin(i_p * 0.65 + t * 24.0) * (0.04 + 0.05 * level)
                    py = 45.0 + float(wave_slice[i_p] + carrier) * (28.0 + 8.0 * level)
                    pts_sc.append((px, max(6.0, min(84.0, py))))
                if len(pts_sc) >= 2:
                    sd.line(pts_sc, fill=col_glow, width=6)
                    glow_src = scope_src.filter(ImageFilter.GaussianBlur(2.6))
                    sd_core = ImageDraw.Draw(glow_src)
                    sd_core.line(pts_sc, fill=col_core, width=2)
                    scope_src = glow_src

                warped_scope = scope_src.transform(
                    (sw, sh), Image.Transform.PERSPECTIVE, scope_coeffs, resample=Image.Resampling.BICUBIC
                )
                patch = frame_u8[sy0:sy1, sx0:sx1].astype(np.float32)
                if scope_mask_f is not None:
                    crt_glass = np.array([14.0, 26.0, 18.0], dtype=np.float32)[None, None, :]
                    patch = patch * (1.0 - scope_mask_f * 0.90) + crt_glass * (scope_mask_f * 0.90)
                frame_u8[sy0:sy1, sx0:sx1] = np.clip(
                    blend_screen(patch, np.asarray(warped_scope, dtype=np.float32), opacity=scope_spec.opacity),
                    0, 255,
                ).astype(np.uint8)

            # 3. Perspective-mapped S-meter dial + needle (multiply blend + backlight)
            if smeter_spec is not None and meter_box is not None and meter_coeffs is not None and meter_scale_img is not None:
                mx0, my0, mx1, my1 = meter_box
                mw_box, mh_box = mx1 - mx0, my1 - my0
                mw_src, mh_src = meter_scale_img.size

                def _draw_sneedle(nd: ImageDraw.ImageDraw, sc: int) -> None:
                    px = smeter_spec.pivot_rel[0] * mw_src * sc
                    py = smeter_spec.pivot_rel[1] * mh_src * sc
                    n_deg = smeter_spec.min_deg + (0.08 + 0.88 * level) * (smeter_spec.max_deg - smeter_spec.min_deg)
                    n_rad = math.radians(n_deg)
                    nlen = min(mw_src * 0.42, mh_src * smeter_spec.needle_len_rel) * sc
                    nd.line([(px, py), (px + nlen * math.cos(n_rad), py + nlen * math.sin(n_rad))],
                            fill=(*smeter_spec.needle_color, 255), width=3 * sc)
                    nd.ellipse([px - 4 * sc, py - 4 * sc, px + 4 * sc, py + 4 * sc], fill=(35, 32, 28, 255))

                needle_ov = _render_2x_rgba((mw_src, mh_src), _draw_sneedle)
                m_comp = Image.alpha_composite(meter_scale_img.convert("RGBA"), needle_ov).convert("RGB")
                warped_meter = m_comp.transform(
                    (mw_box, mh_box), Image.Transform.PERSPECTIVE, meter_coeffs, resample=Image.Resampling.BICUBIC
                )
                patch = frame_u8[my0:my1, mx0:mx1].astype(np.float32)
                mask_m = np.ones((mh_box, mw_box), dtype=np.float32) * 0.85
                mask_m[:3, :] = 0.25
                mask_m[-3:, :] = 0.25
                mask_m[:, :3] = 0.25
                mask_m[:, -3:] = 0.25
                frame_u8[my0:my1, mx0:mx1] = np.clip(
                    blend_multiply(patch, np.asarray(warped_meter, dtype=np.float32), mask_m), 0, 255
                ).astype(np.uint8)

            # 4. TX / RX lamps, dial meters & warm bulb flicker (ROI-only float32!)
            for lamp in meta.lamps:
                intensity = 0.0
                if lamp.role == "tx":
                    intensity = 0.92 if is_tx else 0.08
                elif lamp.role == "rx":
                    intensity = 0.90 if is_rx else 0.10
                elif lamp.role == "dial":
                    intensity = 0.35 + 0.25 * level + (math.sin(t * lamp.flicker_hz * 6.283) * lamp.flicker_amp if lamp.flicker_hz else 0.0)
                else:
                    flick = math.sin(t * lamp.flicker_hz * 6.283) * lamp.flicker_amp if lamp.flicker_hz else 0.0
                    intensity = max(0.0, 0.22 + flick)
                r_int = int(math.ceil(lamp.radius))
                lx0, lx1 = max(0, int(lamp.x) - r_int), min(TARGET_W, int(lamp.x) + r_int + 1)
                ly0, ly1 = max(0, int(lamp.y) - r_int), min(TARGET_H, int(lamp.y) + r_int + 1)
                if lx1 > lx0 and ly1 > ly0:
                    sub_f = frame_u8[ly0:ly1, lx0:lx1].astype(np.float32)
                    draw_radial_glow(sub_f, lamp.x - lx0, lamp.y - ly0, lamp.radius, lamp.color, intensity=intensity)
                    frame_u8[ly0:ly1, lx0:lx1] = np.clip(sub_f, 0, 255).astype(np.uint8)

            # 5. Rolling 45-frame film grain (camera drift runs in C via FFmpeg extra_vf!)
            writer.write_raw(finish.apply_grain_u8(frame_u8, f_idx).tobytes())

    return output_path


def _render_radio_transceiver(
    output_path: Path,
    duration: float,
    fps: int,
    params: Dict[str, Any],
    audio_path: Optional[Path] = None,
    audio_start: float = 0.0,
) -> Path:
    """Renders Angara-1 transceiver via photorealistic PlateMeta homography compositor or 2x fallback."""
    plate_meta_path = params.get("plate_meta_path")
    if plate_meta_path and Path(plate_meta_path).exists():
        meta = load_plate_meta(Path(plate_meta_path))
        plate_img_path = Path(params.get("plate_image_path") or Path(plate_meta_path).with_suffix(".jpg"))
        if meta is not None and plate_img_path.exists():
            return _render_radio_transceiver_photoreal(
                output_path, plate_img_path, meta, duration, fps, params, audio_path=audio_path, audio_start=audio_start
            )

    found = find_hardware_plate_and_meta(params.get("project_id") or "mologa_wetlands_1994", "radio_transceiver")
    if found is not None and not params.get("force_procedural", False):
        plate_img_path, meta = found
        return _render_radio_transceiver_photoreal(
            output_path, plate_img_path, meta, duration, fps, params, audio_path=audio_path, audio_start=audio_start
        )

    # Upgraded 2x SSAA procedural fallback with real PCM waveforms & live grain
    num_frames = max(1, int(round(duration * fps)))
    env = compute_audio_envelope(audio_path, audio_start, duration, fps=fps)
    waves = compute_audio_waveform(audio_path, audio_start, duration, fps=fps, points_per_frame=120)
    speaker_spans = params.get("speaker_spans", [])

    title_font = load_font("mono_bold", 26)
    sm_font = load_font("mono", 18)
    dial_font = load_font("mono_bold", 34)

    bg = _build_wood_desk_base(TARGET_W, TARGET_H, seed=1991)
    d = ImageDraw.Draw(bg)
    d.rectangle([140, 130, 1780, 950], fill=(54, 62, 52), outline=(92, 102, 88), width=5)
    d.rectangle([175, 165, 1745, 915], fill=(44, 52, 43), outline=(30, 36, 30), width=3)
    d.text((215, 190), "РАДИОСТАНЦИЯ «АНГАРА-1» (2Р20)  •  ЧАСТОТА 3185 кГц USB", fill=(212, 214, 198), font=title_font)
    d.rectangle([215, 260, 665, 650], fill=(32, 38, 32), outline=(85, 92, 82), width=3)
    for row in range(285, 630, 22):
        d.line([(245, row), (635, row)], fill=(20, 24, 20), width=8)
    d.rectangle([710, 260, 1320, 390], fill=(34, 30, 22), outline=(115, 118, 102), width=3)
    d.rectangle([725, 275, 1305, 375], fill=(175, 146, 82))
    for tick in range(745, 1290, 18):
        th = 24 if ((tick - 745) // 18) % 5 == 0 else 12
        d.line([(tick, 375 - th), (tick, 375)], fill=(36, 32, 24), width=2)
    d.text((775, 295), "3185.0  кГц  ВБП", fill=(28, 24, 18), font=dial_font)
    d.line([(1015, 275), (1015, 375)], fill=(175, 38, 30), width=4)
    for kx, ky, klbl in [(820, 770, "ЧАСТОТА"), (1035, 770, "ГРОМКОСТЬ"), (1250, 770, "УСИЛЕНИЕ")]:
        d.ellipse([kx - 58, ky - 58, kx + 58, ky + 58], fill=(28, 30, 28), outline=(120, 126, 116), width=3)
        d.ellipse([kx - 42, ky - 42, kx + 42, ky + 42], fill=(42, 46, 44), outline=(80, 84, 80), width=2)
        d.text((kx - 48, ky + 72), klbl, fill=(195, 200, 188), font=sm_font)

    mx, my, mw, mh = 1365, 260, 330, 175
    d.rectangle([mx, my, mx + mw, my + mh], fill=(210, 200, 164), outline=(55, 58, 52), width=3)
    d.text((mx + 42, my + 142), "СИГНАЛ  S1..S9", fill=(40, 40, 36), font=load_font("mono", 15))
    ox0, oy0, ox1, oy1 = 710, 425, 1695, 650
    d.rectangle([ox0, oy0, ox1, oy1], fill=(16, 26, 20), outline=(85, 95, 84), width=3)

    finish = get_live_film_finish(grain_strength=5.0, vignette_strength=0.38, warm_tungsten=True)

    drift_vf = _build_drift_vf(num_frames, drift_amp=0.045, w=TARGET_W, h=TARGET_H)
    with _FFmpegPipeWriter(output_path, TARGET_W, TARGET_H, fps, extra_vf=drift_vf) as writer:
        for f_idx in range(num_frames):
            t = f_idx / float(fps)
            prog = f_idx / max(1.0, float(num_frames - 1))
            level = float(env[f_idx]) if f_idx < len(env) else 0.15
            wave_slice = waves[f_idx] if f_idx < len(waves) else np.zeros(120, dtype=np.float32)

            active_spk = "character"
            for sp0, sp1, spk in speaker_spans:
                if sp0 <= t <= sp1:
                    active_spk = spk
                    break
            is_tx = is_character_speaker(active_spk)
            is_rx = active_spk == "radio"

            frame_rgba = bg.convert("RGBA")

            def _draw_dyn(dd: ImageDraw.ImageDraw, sc: int) -> None:
                px, py = (mx + mw // 2) * sc, (my + mh - 36) * sc
                r_arc = 104 * sc
                dd.arc([px - r_arc, py - r_arc, px + r_arc, py + r_arc], 210, 330, fill=(38, 38, 36, 255), width=3 * sc)
                n_deg = 212 + (0.08 + 0.88 * level) * 116.0
                n_rad = math.radians(n_deg)
                dd.line([(px, py), (px + 96 * sc * math.cos(n_rad), py + 96 * sc * math.sin(n_rad))],
                        fill=(168, 35, 28, 255), width=4 * sc)
                mid_y = ((oy0 + oy1) // 2) * sc
                pts = []
                for i_p, val in enumerate(wave_slice):
                    px_w = (ox0 + 18 + (i_p / float(max(1, len(wave_slice) - 1))) * (ox1 - ox0 - 36)) * sc
                    py_w = mid_y + float(val) * (68.0 * sc)
                    pts.append((px_w, py_w))
                trace_col = (145, 220, 155, 255) if is_rx else (232, 198, 115, 255)
                if len(pts) >= 2:
                    dd.line(pts, fill=trace_col, width=3 * sc)

            frame_rgba = Image.alpha_composite(frame_rgba, _render_2x_rgba((TARGET_W, TARGET_H), _draw_dyn))
            fd = ImageDraw.Draw(frame_rgba)
            fd.ellipse([230, 710, 262, 742], fill=(215, 65, 45) if is_tx else (72, 32, 28), outline=(140, 140, 130), width=2)
            fd.text((280, 714), "ПРД • МАЯК-42", fill=(225, 200, 165) if is_tx else (120, 125, 118), font=sm_font)
            fd.ellipse([230, 775, 262, 807], fill=(115, 205, 125) if is_rx else (32, 62, 38), outline=(140, 140, 130), width=2)
            fd.text((280, 779), "ПРМ • СЕВЕР-4", fill=(180, 225, 185) if is_rx else (120, 125, 118), font=sm_font)

            writer.write_raw(finish.apply_grain_u8(np.asarray(frame_rgba.convert("RGB"), dtype=np.uint8), f_idx).tobytes())
    return output_path


def _render_seismograph_n349(output_path: Path, duration: float, fps: int, params: Dict[str, Any]) -> Path:
    """Renders N-349 three-channel scrolling GOST 7826-82 millimeter paper with realistic noise & 28 Hz spike."""
    num_frames = max(1, int(round(duration * fps)))
    spike_frac = max(0.25, min(0.74, float(params.get("spike_frac", 0.65))))

    title_font = load_font("mono_bold", 26)
    sm_font = load_font("mono", 18)

    wood = _build_wood_desk_base(TARGET_W, TARGET_H, seed=1989)
    bg = wood.copy()
    d = ImageDraw.Draw(bg)
    d.rectangle([100, 100, 1820, 980], fill=(38, 42, 44), outline=(92, 96, 92), width=4)
    d.text((135, 125), "РЕГИСТРАТОР Н-349  •  ЛЕНТА ГОСТ 7826-82  •  СКОРОСТЬ 20 ММ/МИН", fill=(205, 208, 198), font=title_font)
    d.rectangle([135, 185, 195, 920], fill=(122, 102, 62), outline=(52, 42, 25), width=2)
    d.rectangle([1725, 185, 1785, 920], fill=(122, 102, 62), outline=(52, 42, 25), width=2)

    px0, py0, px1, py1 = 195, 195, 1725, 910
    pen_x = 1480
    finish = get_live_film_finish(grain_strength=4.8, vignette_strength=0.36, warm_tungsten=True)

    # Precompute textured millimeter chart paper backdrop
    pw, ph = px1 - px0, py1 - py0
    rng = np.random.default_rng(349)
    p_noise = rng.normal(0.0, 2.5, (ph, pw, 1)).astype(np.float32)
    paper_arr = np.full((ph, pw, 3), [214.0, 210.0, 194.0], dtype=np.float32) + p_noise
    paper_base_img = Image.fromarray(np.clip(paper_arr, 0, 255).astype(np.uint8))

    drift_vf = _build_drift_vf(num_frames, drift_amp=0.045, w=TARGET_W, h=TARGET_H)
    with _FFmpegPipeWriter(output_path, TARGET_W, TARGET_H, fps, extra_vf=drift_vf) as writer:
        for f_idx in range(num_frames):
            t = f_idx / float(fps)
            prog = f_idx / max(1.0, float(num_frames - 1))
            frame = bg.copy()
            frame.paste(paper_base_img, (px0, py0))
            fd = ImageDraw.Draw(frame)
            fd.rectangle([px0, py0, px1, py1], outline=(80, 80, 74), width=2)

            scroll_x = int(t * 75.0)
            for gx in range(px0 + (40 - scroll_x % 40), px1, 40):
                fd.line([(gx, py0), (gx, py1)], fill=(178, 186, 174), width=1)
            for gy in range(py0 + 40, py1, 40):
                fd.line([(px0, gy), (px1, gy)], fill=(178, 186, 174), width=1)

            ch_ys = [py0 + 145, py0 + 365, py0 + 575]
            ch_labels = ["КАН.1: СПЭ-1 (600 Ом)", "КАН.2: ВЕРТ. ОСЬ", "КАН.3: ЭТАЛОН 50 Гц"]
            for c_idx, (cy, clbl) in enumerate(zip(ch_ys, ch_labels)):
                fd.text((px0 + 18, cy - 88), clbl, fill=(75, 78, 72), font=sm_font)
                pts = []
                for x in range(px0 + 8, pen_x + 1, 3):
                    t_at_x = t - (pen_x - x) / 75.0
                    p_at_x = t_at_x / max(0.1, duration)
                    if c_idx == 2:
                        # High-frequency crisp 50Hz calibration signal
                        val = math.sin(t_at_x * 95.0) * 1.4
                    else:
                        amp = 2.6
                        if c_idx == 0 and p_at_x >= spike_frac:
                            dt_spike = p_at_x - spike_frac
                            burst = math.exp(-((dt_spike - 0.035) * 18.0) ** 2) + 0.65 * math.exp(-((dt_spike - 0.13) * 14.0) ** 2)
                            amp += 96.0 * burst
                        elif c_idx == 1 and p_at_x >= spike_frac:
                            dt_spike = p_at_x - spike_frac
                            amp += 40.0 * math.exp(-((dt_spike - 0.035) * 18.0) ** 2)
                        # Multi-harmonic microseismic texture instead of pure sine
                        micro = (
                            0.55 * math.sin(t_at_x * 19.0 + c_idx)
                            + 0.30 * math.sin(t_at_x * 43.0 + 1.7)
                            + 0.15 * math.sin(t_at_x * 71.0)
                        )
                        val = micro * amp
                    pts.append((x, cy + val))
                ink_col = (145, 32, 28) if c_idx == 0 else (38, 44, 64)
                fd.line(pts, fill=ink_col, width=3 if c_idx == 0 else 2)

                last_y = pts[-1][1]
                fd.line([(pen_x, last_y), (px1 - 15, cy)], fill=(88, 92, 94), width=5)
                fd.ellipse([pen_x - 5, last_y - 5, pen_x + 5, last_y + 5], fill=(40, 40, 40))

            if prog >= spike_frac + 0.03:
                fd.rectangle([px1 - 515, py0 + 20, px1 - 30, py0 + 62], fill=(224, 216, 194), outline=(155, 34, 28), width=2)
                fd.text((px1 - 498, py0 + 30), "ПИК: 28 ГЦ • ПЕРИОД 240 СЕК", fill=(155, 28, 22), font=sm_font)

            writer.write_raw(finish.apply_grain_u8(np.asarray(frame, dtype=np.uint8), f_idx).tobytes())
    return output_path


class _LocalQuadWarper:
    """Precomputes local bounding-box homography for fast per-frame quad compositing."""

    def __init__(self, src_size: Tuple[int, int], spec: QuadSpec):
        pts = spec.points
        self.x0 = max(0, int(min(p[0] for p in pts)) - 4)
        self.y0 = max(0, int(min(p[1] for p in pts)) - 4)
        self.x1 = min(TARGET_W, int(math.ceil(max(p[0] for p in pts))) + 4)
        self.y1 = min(TARGET_H, int(math.ceil(max(p[1] for p in pts))) + 4)
        self.w = max(1, self.x1 - self.x0)
        self.h = max(1, self.y1 - self.y0)
        local_quad = [[p[0] - self.x0, p[1] - self.y0] for p in pts]
        self.coeffs = compute_perspective_coeffs(src_size, local_quad)
        self.mode = spec.blend_mode
        self.opacity = spec.opacity

        mask_img = Image.new("L", (self.w, self.h), 0)
        ImageDraw.Draw(mask_img).polygon([tuple(p) for p in local_quad], fill=255)
        self.mask_f = (np.asarray(mask_img.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255.0) * self.opacity

    def composite(self, canvas: np.ndarray, src_rgba: Image.Image) -> None:
        warped = src_rgba.transform(
            (self.w, self.h),
            Image.Transform.PERSPECTIVE,
            self.coeffs,
            resample=Image.Resampling.BICUBIC,
        )
        w_arr = np.asarray(warped, dtype=np.float32)
        src_alpha = (w_arr[..., 3] / 255.0) * self.mask_f
        is_u8 = canvas.dtype == np.uint8
        patch = canvas[self.y0 : self.y1, self.x0 : self.x1].astype(np.float32) if is_u8 else canvas[self.y0 : self.y1, self.x0 : self.x1]
        if self.mode == "multiply":
            out = blend_multiply(patch, w_arr[..., :3], mask_alpha=src_alpha)
        elif self.mode == "screen":
            ov = w_arr[..., :3] * src_alpha[..., None]
            out = blend_screen(patch, ov, opacity=1.0)
        else:
            a = src_alpha[..., None]
            out = patch * (1.0 - a) + w_arr[..., :3] * a
        canvas[self.y0 : self.y1, self.x0 : self.x1] = np.clip(out, 0, 255).astype(np.uint8) if is_u8 else out


def _stream_photoreal_plate(
    output_path: Path,
    plate_path: Path,
    meta: PlateMeta,
    duration: float,
    fps: int,
    draw_frame_fn,
    drift_amp: float = 0.025,
    grain_strength: float = 4.6,
    base_prep_fn=None,
    camera_crop: Optional[Sequence[float]] = None,
) -> Path:
    """Fast photorealistic hardware/dossier compositor with live lamps, smooth camera drift & 35mm grain."""
    num_frames = max(1, int(round(duration * fps)))
    with Image.open(plate_path) as im:
        base_plate = im.convert("RGB").resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)
        base_plate = base_plate.filter(ImageFilter.UnsharpMask(radius=1.0, percent=40, threshold=2))
    base_arr = np.asarray(base_plate, dtype=np.float32)

    if base_prep_fn is not None:
        base_prep_fn(base_arr)

    # Pre-bake static (non-flickering) lamps; animate flickering lamps per frame on local ROIs
    dynamic_lamps = []
    for lamp in meta.lamps:
        if lamp.flicker_hz > 0.0 and lamp.flicker_amp > 0.0:
            dynamic_lamps.append(lamp)
        else:
            draw_radial_glow(base_arr, lamp.x, lamp.y, lamp.radius, lamp.color, intensity=0.22)

    finish = get_live_film_finish(TARGET_W, TARGET_H, grain_strength=grain_strength, vignette_strength=0.30, warm_tungsten=True)
    base_arr *= finish.vig
    if finish.r_shift is not None and finish.b_shift is not None:
        base_arr[..., 0] += finish.r_shift
        base_arr[..., 2] += finish.b_shift
    base_u8 = np.clip(base_arr, 0, 255).astype(np.uint8)

    drift_vf = _build_drift_vf(num_frames, drift_amp=drift_amp, camera_crop=camera_crop, w=TARGET_W, h=TARGET_H)
    with _FFmpegPipeWriter(output_path, TARGET_W, TARGET_H, fps, extra_vf=drift_vf) as writer:
        for f_idx in range(num_frames):
            t = f_idx / float(fps)
            prog = f_idx / float(max(1, num_frames - 1))
            canvas_u8 = base_u8.copy()
            draw_frame_fn(canvas_u8, f_idx, t, prog)

            if dynamic_lamps:
                # Apply flickering tungsten/indicator glows only inside each lamp's bounding box
                for lamp in dynamic_lamps:
                    flick = (
                        0.65 * math.sin(2.0 * math.pi * lamp.flicker_hz * t)
                        + 0.35 * math.sin(2.0 * math.pi * lamp.flicker_hz * 2.0 * t + 0.9)
                    )
                    intensity = max(0.05, 0.22 + lamp.flicker_amp * flick)
                    r_int = int(math.ceil(lamp.radius))
                    lx0 = max(0, int(lamp.x) - r_int)
                    lx1 = min(TARGET_W, int(lamp.x) + r_int + 1)
                    ly0 = max(0, int(lamp.y) - r_int)
                    ly1 = min(TARGET_H, int(lamp.y) + r_int + 1)
                    if lx1 > lx0 and ly1 > ly0:
                        sub_f = canvas_u8[ly0:ly1, lx0:lx1].astype(np.float32)
                        draw_radial_glow(sub_f, lamp.x - lx0, lamp.y - ly0, lamp.radius, lamp.color, intensity=intensity)
                        canvas_u8[ly0:ly1, lx0:lx1] = np.clip(sub_f, 0, 255).astype(np.uint8)

            canvas_u8 = finish.apply_grain_u8(canvas_u8, f_idx)
            writer.write_raw(canvas_u8.tobytes())
    return output_path


def _render_barograph_photoreal(
    output_path: Path,
    plate_path: Path,
    meta: PlateMeta,
    duration: float,
    fps: int,
    params: Dict[str, Any],
) -> Path:
    """Multiply-blends falling barograph ink curve anchored directly to the physical pen nib."""
    start_mm = float(params.get("start_mm", 764.0))
    end_mm = float(params.get("end_mm", 741.0))
    src_w, src_h = 480, 420
    warper = _LocalQuadWarper((src_w, src_h), meta.screen_quads["chart_drum"]) if "chart_drum" in meta.screen_quads else None
    font = load_font("mono_bold", 20)
    # Physical brass pen nib sits at (832, 508) inside chart_drum [[605, 322], [995, 322], [995, 695], [605, 695]]
    pen_u = 0.582
    pen_v = 0.499
    pen_x = int(round(pen_u * src_w))
    pen_y_rest = int(round(pen_v * src_h))

    def _draw(canvas_u8: np.ndarray, f_idx: int, t: float, prog: float) -> None:
        if warper is None:
            return
        sheet = Image.new("RGBA", (src_w, src_h), (255, 255, 255, 0))
        d = ImageDraw.Draw(sheet, "RGBA")
        # Trace scrolls leftward off the rotating cylindrical drum while new ink lays down AT the real pen nib!
        pts = []
        n_steps = 80
        scroll_u = t * 0.032
        for k in range(n_steps + 1):
            frac = k / float(n_steps)  # 0 (left drum edge) .. 1 (pen nib)
            px = 18.0 + frac * (pen_x - 18.0)
            age_u = (1.0 - frac)
            hist_u = max(0.0, prog - age_u * 0.55 + scroll_u * 0.10)
            # Curve rises gently in the past and descends toward the physical nib level
            drop_offset = (1.0 - frac) * (-54.0 * prog - 22.0) + 2.2 * math.sin((frac - scroll_u) * 14.0)
            py = pen_y_rest + drop_offset
            pts.append((px, max(44.0, min(src_h - 30.0, py))))
        # Snap final point onto the real pen nib with subtle clockwork micro-tremor
        nib_tremor = math.sin(t * 18.0) * 0.8
        pts[-1] = (float(pen_x), float(pen_y_rest) + nib_tremor)

        if len(pts) >= 2:
            d.line(pts, fill=(84, 24, 118, 228), width=4, joint="curve")
        # Wet ink dot right under the brass pen nib
        d.ellipse([pen_x - 4, pen_y_rest + nib_tremor - 4, pen_x + 4, pen_y_rest + nib_tremor + 4], fill=(108, 28, 128, 235))
        cur_mm = start_mm + (end_mm - start_mm) * (prog ** 1.25)
        d.text((22, 18), f"{cur_mm:.1f} ММ РТ. СТ.", fill=(52, 34, 42, 220), font=font)
        # Subtle ink softness for multiply blend into textured drum paper
        sheet = sheet.filter(ImageFilter.GaussianBlur(0.35))
        warper.composite(canvas_u8, sheet)

    return _stream_photoreal_plate(output_path, plate_path, meta, duration, fps, _draw, drift_amp=0.025)


def _render_cassette_deck_photoreal(
    output_path: Path,
    plate_path: Path,
    meta: PlateMeta,
    duration: float,
    fps: int,
    params: Dict[str, Any],
    audio_path: Optional[Path] = None,
    audio_start: float = 0.0,
) -> Path:
    """Composites shaded MK-60 cassette, spinning reels & audio-reactive VU needle onto Legenda-404 photo."""
    env = compute_audio_envelope(audio_path, audio_start, duration, fps=fps)
    well_w, well_h = 440, 190
    well_warper = _LocalQuadWarper((well_w, well_h), meta.screen_quads["cassette_well"]) if "cassette_well" in meta.screen_quads else None
    vu_spec = meta.meters.get("vu_meter")
    vu_warper = None
    if vu_spec is not None:
        vu_warper = _LocalQuadWarper((180, 100), QuadSpec(points=vu_spec.quad, opacity=0.90, blend_mode="alpha"))
    lbl_font = load_font("mono_bold", 15)
    cass_label = str(params.get("cassette_label", "ЗАПИСЬ №8 • СТ. 42 • МК-60"))[:28]

    def _draw(canvas_u8: np.ndarray, f_idx: int, t: float, prog: float) -> None:
        if well_warper is not None:
            cass = Image.new("RGBA", (well_w, well_h), (0, 0, 0, 0))
            d = ImageDraw.Draw(cass, "RGBA")
            # Dark smoke translucent MK-60 cassette shell filling the recessed compartment
            d.rounded_rectangle([8, 6, well_w - 8, well_h - 6], radius=8, fill=(22, 22, 24, 215), outline=(68, 70, 72, 220), width=2)
            # Cream paper label strip on upper cassette housing
            d.rounded_rectangle([32, 16, well_w - 32, 54], radius=3, fill=(192, 184, 156, 225), outline=(82, 76, 66, 200), width=1)
            d.text((48, 26), cass_label, fill=(32, 30, 28, 235), font=lbl_font)
            # Clear inner tape window
            d.rounded_rectangle([62, 66, well_w - 62, 152], radius=6, fill=(12, 13, 15, 220), outline=(74, 76, 78, 200), width=2)
            l_rad = int(42 - 7 * prog)
            r_rad = int(28 + 7 * prog)
            for cx, rad, speed in ((144, l_rad, -2.5), (296, r_rad, -3.2)):
                cy = 109
                # Dark oxide magnetic tape pack
                d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(32, 20, 14, 235), outline=(58, 42, 32, 220), width=1)
                # White toothed hub
                d.ellipse([cx - 17, cy - 17, cx + 17, cy + 17], fill=(214, 208, 192, 240), outline=(92, 88, 82, 240), width=1)
                d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(22, 22, 24, 245))
                ang0 = t * speed
                for spoke in range(6):
                    a = ang0 + spoke * (math.pi / 3.0)
                    d.line([(cx + math.cos(a) * 7, cy + math.sin(a) * 7), (cx + math.cos(a) * 16, cy + math.sin(a) * 16)], fill=(45, 42, 38, 245), width=3)
            # Magnetic tape ribbon passing below window
            d.line([(144 - l_rad + 4, 146), (296 + r_rad - 4, 146)], fill=(64, 38, 26, 220), width=3)
            # Subtle specular highlight across smoke plastic shell
            d.line([(20, 12), (well_w - 60, 48)], fill=(255, 250, 235, 22), width=10)
            well_warper.composite(canvas_u8, cass)

        if vu_warper is not None and vu_spec is not None:
            lvl = float(env[min(f_idx, len(env) - 1)])
            deg = vu_spec.min_deg + (vu_spec.max_deg - vu_spec.min_deg) * min(1.0, lvl * 1.18)
            rad = math.radians(deg)
            vu = Image.new("RGBA", (180, 100), (0, 0, 0, 0))
            vd = ImageDraw.Draw(vu, "RGBA")
            # Warm amber backlit scale face softly masking static needle
            vd.rounded_rectangle([6, 6, 174, 94], radius=6, fill=(234, 186, 98, 165), outline=(90, 72, 42, 180), width=2)
            px, py = 90, 86
            r_arc = 64
            vd.arc([px - r_arc, py - r_arc, px + r_arc, py + r_arc], int(vu_spec.min_deg), int(vu_spec.max_deg), fill=(42, 34, 24, 220), width=2)
            vd.arc([px - r_arc, py - r_arc, px + r_arc, py + r_arc], 292, int(vu_spec.max_deg), fill=(185, 36, 28, 230), width=3)
            nx = px + math.cos(rad) * 62
            ny = py + math.sin(rad) * 62
            vd.line([(px + 2, py + 2), (nx + 2, ny + 2)], fill=(30, 20, 12, 95), width=4)
            vd.line([(px, py), (nx, ny)], fill=(192, 28, 22, 250), width=3)
            vd.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(32, 28, 26, 250))
            vu_warper.composite(canvas_u8, vu)

    return _stream_photoreal_plate(output_path, plate_path, meta, duration, fps, _draw, drift_amp=0.022)


def _render_stopwatch_photoreal(
    output_path: Path,
    plate_path: Path,
    meta: PlateMeta,
    duration: float,
    fps: int,
    params: Dict[str, Any],
) -> Path:
    """Composites ticking crimson stopwatch hand (after removing static hand) + 28 Hz scope trace."""
    pulse_frac = float(params.get("pulse_frac", 0.52))
    dial_w, dial_h = 360, 360
    dial_warper = _LocalQuadWarper((dial_w, dial_h), meta.screen_quads["dial"]) if "dial" in meta.screen_quads else None
    sc_w, sc_h = 320, 100
    sc_warper = _LocalQuadWarper((sc_w, sc_h), meta.screen_quads["scope"]) if "scope" in meta.screen_quads else None

    def _erase_static_hand(base_arr: np.ndarray) -> None:
        """Removes the photographed static black second hand on the dial face once at startup."""
        # Photographed hand runs from pivot (555, 608) out to rim (728, 560) and back to (485, 628)
        cx0, cy0 = 555.0, 608.0
        for r_s in np.linspace(-64.0, 174.0, 290):
            if abs(r_s) < 12.0:
                continue
            sx = int(round(cx0 + r_s * 0.964))
            sy = int(round(cy0 - r_s * 0.266))
            for dy in range(-5, 6):
                for dx in range(-5, 6):
                    px = max(0, min(TARGET_W - 1, sx + dx))
                    py = max(0, min(TARGET_H - 1, sy + dy))
                    pix = base_arr[py, px]
                    # Replace dark hand/shadow pixels with clean surrounding cream dial tone
                    if float(pix[0]) * 0.3 + float(pix[1]) * 0.59 + float(pix[2]) * 0.11 < 175.0:
                        # Sample 10px orthogonal above/below the hand
                        sample_y = max(0, min(TARGET_H - 1, sy + (11 if dy >= 0 else -11)))
                        base_arr[py, px] = base_arr[sample_y, px] * 0.5 + base_arr[max(0, min(TARGET_H - 1, sy - 11)), px] * 0.5

    def _draw(canvas_u8: np.ndarray, f_idx: int, t: float, prog: float) -> None:
        if dial_warper is not None:
            if prog <= pulse_frac:
                sim_sec = (prog / max(0.05, pulse_frac)) * 240.0
            else:
                sim_sec = 240.0 + ((prog - pulse_frac) / max(0.05, 1.0 - pulse_frac)) * 18.0
            ang = -math.pi / 2.0 + (2.0 * math.pi) * ((sim_sec % 60.0) / 60.0)
            cx, cy = dial_w // 2, dial_h // 2

            def _draw_hand(dd: ImageDraw.ImageDraw, sc: int) -> None:
                hcx, hcy = cx * sc, cy * sc
                # Soft drop shadow on cream dial
                dd.line([((cx + 3) * sc - math.cos(ang) * 28 * sc, (cy + 4) * sc - math.sin(ang) * 28 * sc),
                         ((cx + 3) * sc + math.cos(ang) * 144 * sc, (cy + 4) * sc + math.sin(ang) * 144 * sc)],
                        fill=(40, 34, 28, 95), width=5 * sc)
                dd.line([(hcx - math.cos(ang) * 28 * sc, hcy - math.sin(ang) * 28 * sc),
                         (hcx + math.cos(ang) * 144 * sc, hcy + math.sin(ang) * 144 * sc)],
                        fill=(196, 26, 22, 248), width=4 * sc)
                dd.ellipse([hcx - 8 * sc, hcy - 8 * sc, hcx + 8 * sc, hcy + 8 * sc], fill=(38, 34, 30, 250))

            dial_warper.composite(canvas_u8, _render_2x_rgba((dial_w, dial_h), _draw_hand))

        if sc_warper is not None:
            sc = Image.new("RGB", (sc_w, sc_h), (8, 14, 10))
            sd = ImageDraw.Draw(sc)
            pulse = math.exp(-((prog - pulse_frac) / 0.09) ** 2)
            pts = []
            for x in range(8, sc_w - 8, 3):
                u = x / float(sc_w)
                amp = (5.0 + 34.0 * pulse) * math.sin(u * 42.0 - t * 20.0) + 2.5 * math.sin(u * 92.0 + t * 12.0)
                pts.append((x, max(6.0, min(sc_h - 6.0, sc_h * 0.5 + amp))))
            col_glow = (210, 110, 45) if pulse > 0.35 else (65, 165, 85)
            col_core = (255, 210, 125) if pulse > 0.35 else (150, 245, 140)
            if len(pts) >= 2:
                sd.line(pts, fill=col_glow, width=6)
                sc = sc.filter(ImageFilter.GaussianBlur(2.2))
                ImageDraw.Draw(sc).line(pts, fill=col_core, width=2)
            sc_rgba = sc.convert("RGBA")
            sc_rgba.putalpha(225)
            sc_warper.composite(canvas_u8, sc_rgba)

    return _stream_photoreal_plate(
        output_path, plate_path, meta, duration, fps, _draw, drift_amp=0.024, base_prep_fn=_erase_static_hand
    )


def _render_seismograph_photoreal(
    output_path: Path,
    plate_path: Path,
    meta: PlateMeta,
    duration: float,
    fps: int,
    params: Dict[str, Any],
) -> Path:
    """Multiply-blends 3 live vertical seismic ink traces aligned directly under the 3 N-349 styluses."""
    spike_frac = float(params.get("spike_frac", 0.50))
    pw, ph = 640, 480
    warper = _LocalQuadWarper((pw, ph), meta.screen_quads["paper_roll"]) if "paper_roll" in meta.screen_quads else None
    font = load_font("mono_bold", 16)

    def _draw(canvas_u8: np.ndarray, f_idx: int, t: float, prog: float) -> None:
        if warper is None:
            return
        paper = Image.new("RGBA", (pw, ph), (255, 255, 255, 0))
        d = ImageDraw.Draw(paper, "RGBA")
        # 3 physical styluses sit across top brass roller at u = 0.24, 0.51, 0.78; chart feeds top -> bottom!
        channels = (
            (int(pw * 0.24), (176, 26, 22, 235), 1.0, False),
            (int(pw * 0.51), (26, 28, 34, 232), 0.55, False),
            (int(pw * 0.78), (40, 62, 54, 220), 0.22, True),
        )
        scroll_px = t * 48.0
        for cx, col, gain, is_calib in channels:
            pts = []
            for y in range(6, ph - 10, 4):
                t_at_y = t - y / 48.0
                p_at_y = t_at_y / max(0.1, duration)
                if is_calib:
                    x_off = 3.0 * math.sin(t_at_y * 78.0)
                else:
                    amp = 3.2
                    if p_at_y >= spike_frac:
                        dt_s = p_at_y - spike_frac
                        burst = math.exp(-((dt_s - 0.04) * 16.0) ** 2) + 0.6 * math.exp(-((dt_s - 0.14) * 13.0) ** 2)
                        amp += 54.0 * burst * gain
                    micro = 0.55 * math.sin(t_at_y * 18.0 + cx) + 0.30 * math.sin(t_at_y * 41.0) + 0.15 * math.sin(t_at_y * 73.0)
                    x_off = micro * amp
                pts.append((cx + x_off, y))
            if len(pts) >= 2:
                d.line(pts, fill=col, width=3 if gain > 0.8 else 2)
            # Active stylus ink point right at top edge under the brass roller
            d.ellipse([pts[0][0] - 4, 2, pts[0][0] + 4, 10], fill=col)

        if prog >= spike_frac + 0.02:
            d.rectangle([24, ph - 48, 320, ph - 14], fill=(240, 232, 210, 215), outline=(165, 32, 28, 220), width=2)
            d.text((34, ph - 40), "ИМПУЛЬС: 28 ГЦ • 240 СЕК", fill=(162, 28, 22, 235), font=font)
        paper = paper.filter(ImageFilter.GaussianBlur(0.35))
        warper.composite(canvas_u8, paper)

    return _stream_photoreal_plate(output_path, plate_path, meta, duration, fps, _draw, drift_amp=0.022)


def _render_borehole_photoreal(
    output_path: Path,
    plate_path: Path,
    meta: PlateMeta,
    duration: float,
    fps: int,
    params: Dict[str, Any],
) -> Path:
    """Composites aged Soviet field telemetry card + live bog puddle ripples & acoustic rings onto Pit #7 plate."""
    start_d = float(params.get("start_depth", 0.0))
    target_d = float(params.get("target_depth", 4.70))
    hw, hh = 500, 620
    warper = _LocalQuadWarper((hw, hh), meta.screen_quads["hud_panel"]) if "hud_panel" in meta.screen_quads else None
    big_font = load_font("mono_bold", 44)
    md_font = load_font("mono_bold", 20)
    sm_font = load_font("mono", 16)

    # Precompute weathered field-card backing once (aged manila/stencil card with brass rivets)
    card_bg = Image.new("RGBA", (hw, hh), (0, 0, 0, 0))
    cd = ImageDraw.Draw(card_bg, "RGBA")
    # Soft drop shadow + aged card
    cd.rounded_rectangle([12, 14, hw - 4, hh - 4], radius=6, fill=(10, 12, 10, 115))
    cd.rounded_rectangle([4, 4, hw - 12, hh - 12], radius=6, fill=(208, 200, 178, 228), outline=(64, 60, 52, 235), width=3)
    cd.rounded_rectangle([12, 12, hw - 20, hh - 20], radius=4, outline=(120, 112, 96, 150), width=1)
    for rx, ry in ((22, 22), (hw - 30, 22), (22, hh - 30), (hw - 30, hh - 30)):
        cd.ellipse([rx - 6, ry - 6, rx + 6, ry + 6], fill=(142, 118, 68, 245), outline=(48, 40, 24, 245), width=1)
    cd.text((34, 34), "ПОЛЕВОЙ ЛИСТ • ШУРФ №7", fill=(32, 30, 26, 245), font=md_font)
    cd.text((34, 62), "ЗОНД ТХА-0186 (ТРУБА 150 ММ)", fill=(68, 64, 56, 230), font=sm_font)
    cd.line([(34, 92), (hw - 42, 92)], fill=(52, 48, 42, 210), width=2)

    # Precompute puddle water ripple indices if water_band_y is configured
    wy0 = int(round((meta.water_band_y[0] if meta.water_band_y else 0.74) * TARGET_H))
    wy1 = int(round((meta.water_band_y[1] if meta.water_band_y else 1.0) * TARGET_H))
    wx0 = int(round((meta.water_band_x[0] if meta.water_band_x else 0.22) * TARGET_W))
    wx1 = int(round((meta.water_band_x[1] if meta.water_band_x else 0.98) * TARGET_W))
    rows_w = np.arange(wy0, wy1, dtype=np.float32)
    fade_w = np.sin(np.linspace(0.0, math.pi, max(1, len(rows_w)), dtype=np.float32))
    x_grid_w = np.arange(wx0, wx1, dtype=np.int32)[None, :]

    def _draw(canvas_u8: np.ndarray, f_idx: int, t: float, prog: float) -> None:
        cur_d = start_d + (target_d - start_d) * min(1.0, prog * 1.15)
        is_vib = (start_d >= target_d - 0.1) or (prog > 0.62)

        # 1. Gentle swamp puddle water ripple around borehole casing
        if wy1 > wy0 + 4 and wx1 > wx0 + 8:
            dx = fade_w * (1.8 * np.sin(rows_w * 0.15 - t * 3.0) + 0.9 * np.sin(rows_w * 0.34 + t * 4.4))
            src_x = np.clip(x_grid_w - np.round(dx[:, None]).astype(np.int32), wx0, wx1 - 1)
            row_idx = np.arange(wy0, wy1, dtype=np.int32)[:, None]
            canvas_u8[wy0:wy1, wx0:wx1] = canvas_u8[row_idx, src_x]

        # 2. Concentric acoustic pulse rings radiating from pipe base (665, 915) when 28Hz hits
        if is_vib:
            pulse_cycle = (t * 0.85) % 1.0
            rx_c, ry_c = 665, 915
            rad_x = int(55 + pulse_cycle * 340)
            rad_y = int(18 + pulse_cycle * 105)
            alpha_p = int(165 * (1.0 - pulse_cycle))
            px0, py0 = max(0, rx_c - rad_x - 8), max(0, ry_c - rad_y - 8)
            px1, py1 = min(TARGET_W, rx_c + rad_x + 8), min(TARGET_H, ry_c + rad_y + 8)
            if px1 > px0 and py1 > py0:
                ov = Image.fromarray(canvas_u8[py0:py1, px0:px1]).convert("RGBA")
                od = ImageDraw.Draw(ov, "RGBA")
                ocx, ocy = rx_c - px0, ry_c - py0
                od.ellipse([ocx - rad_x, ocy - rad_y, ocx + rad_x, ocy + rad_y], outline=(210, 88, 62, alpha_p), width=3)
                canvas_u8[py0:py1, px0:px1] = np.asarray(ov.convert("RGB"), dtype=np.uint8)

        # 3. Aged Soviet archival field card
        if warper is not None:
            hud = card_bg.copy()
            d = ImageDraw.Draw(hud, "RGBA")
            tension = 4.2 + cur_d * 1.35 + (14.5 if is_vib else 0.0) + 0.18 * math.sin(t * 3.2)
            d.text((34, 108), "ГЛУБИНА ПОГРУЖЕНИЯ:", fill=(74, 70, 62, 225), font=sm_font)
            d.text((34, 134), f"{cur_d:.2f} М", fill=(32, 28, 24, 248), font=big_font)
            d.text((34, 200), f"НАТЯЖЕНИЕ ТРОСА: {tension:.1f} КГ", fill=(42, 38, 34, 235), font=md_font)
            st_lbl = "ИМПУЛЬС 28 ГЦ • УПОР" if is_vib else "ПЛАВНОЕ ПОГРУЖЕНИЕ"
            st_col = (168, 34, 28, 245) if is_vib else (46, 86, 48, 235)
            d.rectangle([34, 238, hw - 44, 276], outline=st_col, width=2)
            d.text((46, 247), st_lbl, fill=st_col, font=md_font)

            strata = [
                (0.0, "0.0 М • СФАГНУМ / МХОВИК"),
                (1.5, "1.5 М • НАСЫЩЕННЫЙ ТОРФ"),
                (3.2, "3.2 М • ДОННЫЙ САПРОПЕЛЬ"),
                (4.7, "4.7 М • КОРЕННАЯ ГЛИНА"),
            ]
            for idx, (depth_m, label) in enumerate(strata):
                y_row = 312 + idx * 66
                active = cur_d >= depth_m
                box_col = (162, 38, 30, 235) if active else (112, 106, 94, 175)
                txt_col = (28, 26, 24, 245) if active else (102, 98, 88, 195)
                d.rectangle([34, y_row + 5, 50, y_row + 21], fill=box_col if active else None, outline=box_col, width=2)
                d.text((64, y_row), label, fill=txt_col, font=sm_font)
            warper.composite(canvas_u8, hud)

    return _stream_photoreal_plate(output_path, plate_path, meta, duration, fps, _draw, drift_amp=0.025)


def _render_dossier_photoreal(
    output_path: Path,
    plate_path: Path,
    meta: PlateMeta,
    duration: float,
    fps: int,
    params: Dict[str, Any],
) -> Path:
    """Multiply-blends typed Soviet archival form, left-flap dossier card & schematic onto real folder photo."""
    doc_title = params.get("title", "ЦТРЭ • ФОРМА №3 • ВАХТЕННЫЙ ФОРМУЛЯР")
    doc_subtitle = params.get("subtitle", "СТАНЦИЯ НАБЛЮДЕНИЯ № 42 («СУХОЙ БУГОР»)")
    lines: List[str] = params.get("lines") or [
        "1. ОБЪЕКТ: РЕВИЗИОННЫЙ ЛЮК №1 (КУХНЯ, 80x80 СМ)",
        "2. ПОПЛАВКОВЫЙ УРОВНЕМЕР: ОТМЕТКА 3.80 М (НОРМА)",
        "3. РЕГЛАМЕНТ: ВЫХОД НА КОНТРОЛЬНЫЙ ШУРФ №7 (ПК 14+200)",
        "4. ЗАДАНИЕ: ЗАМЕР ПЛОТНОСТИ И ТЕМПЕРАТУРЫ ДОННОГО ИЛА",
    ]
    stamp_text = params.get("stamp", "ПРОТОКОЛ УЧТЁН")
    schematic = params.get("schematic", "hatch")
    highlight_idx = int(params.get("highlight_line", min(2, len(lines) - 1)))
    pw, ph = 640, 860
    warper = _LocalQuadWarper((pw, ph), meta.screen_quads["paper_sheet"]) if "paper_sheet" in meta.screen_quads else None
    left_warper = _LocalQuadWarper((520, 760), meta.screen_quads["left_flap"]) if "left_flap" in meta.screen_quads else None

    hdr_font = load_font("mono_bold", 16)
    sub_font = load_font("mono_bold", 14)
    body_font = load_font("mono", 14)
    sm_font = load_font("mono", 13)

    # Pre-bake static typed sheet once: keep top-right (x > 250, y < 225) COMPLETELY clear for pencil & paperclip!
    def _wrap_left(txt: str, max_ch: int) -> List[str]:
        words = txt.split()
        out_l, cur_l = [], ""
        for w_tok in words:
            cand = f"{cur_l} {w_tok}".strip()
            if len(cand) <= max_ch:
                cur_l = cand
            else:
                if cur_l:
                    out_l.append(cur_l)
                cur_l = w_tok[:max_ch]
        if cur_l:
            out_l.append(cur_l)
        return out_l[:2]

    base_doc = Image.new("RGBA", (pw, ph), (255, 255, 255, 0))
    dd = ImageDraw.Draw(base_doc, "RGBA")
    for ti, t_line in enumerate(_wrap_left(doc_title, 23)):
        dd.text((34, 40 + ti * 22), t_line, fill=(32, 28, 24, 240), font=hdr_font)
    for si, s_line in enumerate(_wrap_left(doc_subtitle, 27)):
        dd.text((34, 92 + si * 20), s_line, fill=(52, 48, 42, 230), font=sub_font)
    dd.line([(34, 142), (248, 142)], fill=(45, 40, 36, 210), width=2)
    dd.line([(34, 146), (248, 146)], fill=(45, 40, 36, 160), width=1)
    dd.text((34, 160), "ДАТА: 24.10.1994 • КВ. 47-14", fill=(58, 52, 46, 220), font=sm_font)
    dd.text((34, 182), "ИСПОЛН.: ИНЖ. РОМАНОВ А.В.", fill=(58, 52, 46, 220), font=sm_font)

    # Full-width ruled rows safely BELOW pencil/paperclip zone (y >= 240)
    row_top = 242
    row_pitch = 56
    wrapped_rows: List[bool] = []
    for y_idx in range(4):
        ry = row_top + y_idx * row_pitch
        dd.line([(34, ry + 38), (pw - 36, ry + 38)], fill=(120, 112, 98, 95), width=1)
    for idx, line in enumerate(lines[:4]):
        y_l = row_top + idx * row_pitch
        if len(line) > 54:
            split_at = line.rfind(" ", 0, 54)
            split_at = split_at if split_at > 20 else 54
            dd.text((38, y_l), line[:split_at], fill=(28, 25, 22, 240), font=body_font)
            dd.text((54, y_l + 18), line[split_at:].strip()[:52], fill=(28, 25, 22, 240), font=body_font)
            wrapped_rows.append(True)
        else:
            dd.text((38, y_l + 8), line, fill=(28, 25, 22, 240), font=body_font)
            wrapped_rows.append(False)

    # Detailed technical schematic diagram box in lower half
    bx0, by0, bx1, by1 = 34, 522, pw - 36, 804
    dd.rectangle([bx0, by0, bx1, by1], outline=(58, 52, 46, 210), width=2)
    if schematic == "methane_vs_impact":
        dd.text((bx0 + 14, by0 + 12), "СРАВНЕНИЕ: ГАЗОВЫЙ КАРМАН / МЕХАНИЧЕСКИЙ ИМПУЛЬС", fill=(42, 38, 34, 240), font=sm_font)
        m_pts = [(bx0 + 26 + k * 9, by0 + 148 - math.sin(k * 0.45) * 28 * math.exp(-k * 0.04) - (k % 3) * 4) for k in range(26)]
        dd.line(m_pts, fill=(52, 68, 76, 230), width=3)
        dd.text((bx0 + 24, by0 + 220), "А) МЕТАН: ХАОТИЧНЫЙ СПАД", fill=(52, 68, 76, 230), font=sm_font)
        rx_off = bx0 + 300
        i_pts = []
        for k in range(28):
            sp = -88 if k in (6, 14, 22) else 0
            i_pts.append((rx_off + k * 9, by0 + 178 + sp))
        dd.line(i_pts, fill=(158, 34, 28, 235), width=3)
        dd.text((rx_off, by0 + 220), "Б) ФАКТ: ПЕРИОД 240.0 С", fill=(158, 34, 28, 240), font=sm_font)
        dd.text((bx0 + 14, by1 - 26), "ВЫВОД: ПРИНУДИТЕЛЬНЫЙ МЕХАНИЧЕСКИЙ ЦИКЛ (T = 240.0 С)", fill=(56, 50, 44, 220), font=sm_font)
    else:
        dd.text((bx0 + 14, by0 + 12), "СХЕМА РЕВИЗИОННОГО КОЛОДЦА И УРОВНЕМЕРА (РАЗРЕЗ)", fill=(42, 38, 34, 240), font=sm_font)
        dd.rectangle([bx0 + 36, by0 + 74, bx0 + 184, by0 + 90], fill=(74, 62, 48, 220), outline=(38, 32, 26, 230))
        dd.rectangle([bx0 + 226, by0 + 74, bx0 + 374, by0 + 90], fill=(74, 62, 48, 220), outline=(38, 32, 26, 230))
        dd.line([(bx0 + 184, by0 + 90), (bx0 + 184, by0 + 228)], fill=(48, 44, 38, 220), width=2)
        dd.line([(bx0 + 226, by0 + 90), (bx0 + 226, by0 + 228)], fill=(48, 44, 38, 220), width=2)
        dd.line([(bx0 + 205, by0 + 80), (bx0 + 205, by0 + 188)], fill=(32, 30, 28, 240), width=3)
        dd.ellipse([bx0 + 193, by0 + 182, bx0 + 217, by0 + 204], fill=(152, 52, 32, 235), outline=(38, 24, 18, 240), width=2)
        for wx in range(bx0 + 36, bx0 + 370, 14):
            dd.line([(wx, by0 + 194), (wx + 8, by0 + 194)], fill=(54, 86, 102, 220), width=2)
        dd.text((bx0 + 392, by0 + 92), "• ПОЛ: 0.00 М", fill=(42, 38, 34, 230), font=sm_font)
        dd.text((bx0 + 392, by0 + 128), "• ВОДА: -3.80 М", fill=(42, 38, 34, 230), font=sm_font)
        dd.text((bx0 + 392, by0 + 164), "• ГЛИНА: -4.70 М", fill=(42, 38, 34, 230), font=sm_font)
        dd.text((bx0 + 392, by0 + 200), "• СТАТУС: НОРМА", fill=(44, 86, 48, 235), font=sm_font)
        dd.text((bx0 + 14, by1 - 26), "ОТМЕТКА: -3.80 М • ГРУНТ: КОРЕННАЯ ГЛИНА", fill=(56, 50, 44, 220), font=sm_font)

    stamp_layer = Image.new("RGBA", (246, 68), (255, 255, 255, 0))
    sd = ImageDraw.Draw(stamp_layer, "RGBA")
    sd.rectangle([4, 4, 241, 63], outline=(42, 68, 128, 225), width=3)
    sd.text((16, 20), stamp_text[:20], fill=(42, 68, 128, 230), font=sub_font)
    stamp_rot = stamp_layer.rotate(-6.0, expand=True, resample=Image.Resampling.BICUBIC)
    base_doc.alpha_composite(stamp_rot, (365, 444))
    base_doc = base_doc.filter(ImageFilter.GaussianBlur(0.35))

    def _prep_left_flap(base_arr: np.ndarray) -> None:
        if left_warper is None:
            return
        lf = Image.new("RGBA", (520, 760), (255, 255, 255, 0))
        ld = ImageDraw.Draw(lf, "RGBA")
        ld.rectangle([38, 48, 482, 712], outline=(44, 40, 34, 180), width=2)
        ld.text((60, 76), "АРХИВ ЦТРЭ • ДЕЛО № 42-М", fill=(36, 32, 28, 220), font=hdr_font)
        ld.text((60, 108), "МОЛОГО-ШЕКСНИНСКИЙ ЗАКАЗНИК", fill=(52, 48, 42, 205), font=sm_font)
        ld.line([(60, 140), (455, 140)], fill=(44, 40, 34, 190), width=2)
        ld.text((210, 168), "ОПИСЬ МАТЕРИАЛОВ", fill=(44, 40, 34, 210), font=sub_font)
        for r_i, item in enumerate([
            "01. КАРТА ГЕНШТАБА O-37-087-Б",
            "02. ЖУРНАЛ СТАНЦИИ №42 (1994)",
            "03. ЛЕНТА Н-349 (28 ГЦ ИМПУЛЬС)",
            "04. ПРОТОКОЛ ШУРФА №7 (ПК 14)",
            "05. ДЮКЕР В-3 (АКТ 1965 Г.)",
        ]):
            ry = 214 + r_i * 44
            ld.line([(60, ry + 26), (455, ry + 26)], fill=(68, 62, 54, 110), width=1)
            ld.text((64, ry), item, fill=(38, 34, 28, 210), font=sm_font)
        # Faded archival stamp on left flap
        ld.rectangle([240, 545, 452, 620], outline=(142, 42, 34, 185), width=3)
        ld.text((254, 566), "ДЛЯ СЛУЖЕБНОГО", fill=(142, 42, 34, 195), font=sm_font)
        ld.text((272, 588), "ПОЛЬЗОВАНИЯ", fill=(142, 42, 34, 195), font=sm_font)
        lf = lf.filter(ImageFilter.GaussianBlur(0.4))
        left_warper.composite(base_arr, lf)

    def _draw(canvas_u8: np.ndarray, f_idx: int, t: float, prog: float) -> None:
        if warper is None:
            return
        frame_doc = base_doc.copy()
        if prog > 0.20:
            u = min(1.0, (prog - 0.20) / 0.45)
            h_i = min(3, highlight_idx)
            hy = row_top + h_i * row_pitch + (37 if (h_i < len(wrapped_rows) and wrapped_rows[h_i]) else 28)
            # Organic hand-drawn red wax-pencil underline
            pts_u = []
            end_x = 38 + int(510 * u)
            for hx in range(38, max(42, end_x), 12):
                pts_u.append((hx, hy + math.sin(hx * 0.08) * 1.4))
            if len(pts_u) >= 2:
                ImageDraw.Draw(frame_doc, "RGBA").line(pts_u, fill=(176, 36, 28, 220), width=4)
        warper.composite(canvas_u8, frame_doc)

    return _stream_photoreal_plate(
        output_path, plate_path, meta, duration, fps, _draw, drift_amp=0.022, base_prep_fn=_prep_left_flap
    )


def render_instrument(
    output_path: Path,
    instrument_type: str,
    duration: float,
    params: Optional[Dict[str, Any]] = None,
    fps: int = DEFAULT_FPS,
    audio_path: Optional[Path] = None,
    audio_start: float = 0.0,
) -> Path:
    """Dispatches analog instrument rendering, preferring Tier-2 photographic hardware plates when present."""
    params = params or {}
    t_norm = instrument_type.strip().lower()
    proj_id = params.get("project_id")
    if proj_id:
        found = find_hardware_plate_and_meta(proj_id, t_norm)
        if found is not None:
            plate_path, meta = found
            if t_norm == "barograph":
                return _render_barograph_photoreal(output_path, plate_path, meta, duration, fps, params)
            if t_norm == "cassette_deck":
                return _render_cassette_deck_photoreal(output_path, plate_path, meta, duration, fps, params, audio_path=audio_path, audio_start=audio_start)
            if t_norm == "borehole_probe":
                return _render_borehole_photoreal(output_path, plate_path, meta, duration, fps, params)
            if t_norm == "stopwatch":
                return _render_stopwatch_photoreal(output_path, plate_path, meta, duration, fps, params)
            if t_norm in ("seismograph", "seismograph_n349"):
                return _render_seismograph_photoreal(output_path, plate_path, meta, duration, fps, params)

    if t_norm == "barograph":
        return _render_barograph(output_path, duration, fps, params)
    if t_norm == "cassette_deck":
        return _render_cassette_deck(output_path, duration, fps, params, audio_path=audio_path, audio_start=audio_start)
    if t_norm == "borehole_probe":
        return _render_borehole_probe(output_path, duration, fps, params)
    if t_norm == "stopwatch":
        return _render_stopwatch(output_path, duration, fps, params)
    if t_norm == "radio_transceiver":
        return _render_radio_transceiver(output_path, duration, fps, params, audio_path=audio_path, audio_start=audio_start)
    if t_norm in ("seismograph", "seismograph_n349"):
        return _render_seismograph_n349(output_path, duration, fps, params)
    raise ValueError(f"Unsupported instrument_type: {instrument_type}")


# -------------------------------------------------------------------------
# 3. ARCHIVAL DOSSIER & TECHNICAL SCHEMATIC RENDERER
# -------------------------------------------------------------------------

def render_dossier(
    output_path: Path,
    duration: float,
    params: Optional[Dict[str, Any]] = None,
    fps: int = DEFAULT_FPS,
) -> Path:
    """Renders an aged Soviet archival form/schematic on a wooden desk or real folder plate."""
    params = params or {}
    proj_id = params.get("project_id")
    if proj_id:
        found = find_hardware_plate_and_meta(proj_id, "dossier")
        if found is not None:
            return _render_dossier_photoreal(output_path, found[0], found[1], duration, fps, params)
    num_frames = max(1, int(round(duration * fps)))

    doc_title = params.get("title", "ЦТРЭ • ФОРМА №3 • ВАХТЕННЫЙ ФОРМУЛЯР")
    doc_subtitle = params.get("subtitle", "СТАНЦИЯ НАБЛЮДЕНИЯ № 42 («СУХОЙ БУГОР»)")
    lines: List[str] = params.get("lines") or [
        "1. ОБЪЕКТ: РЕВИЗИОННЫЙ ЛЮК №1 (КУХНЯ, 80x80 СМ)",
        "2. ПОПЛАВКОВЫЙ УРОВНЕМЕР: ОТМЕТКА 3.80 М (НОРМА)",
        "3. РЕГЛАМЕНТ: ВЫХОД НА КОНТРОЛЬНЫЙ ШУРФ №7 (ПК 14+200)",
        "4. ЗАДАНИЕ: ЗАМЕР ПЛОТНОСТИ И ТЕМПЕРАТУРЫ ДОННОГО ИЛА",
    ]
    highlight_idx = int(params.get("highlight_line", min(2, len(lines) - 1)))
    stamp_text = params.get("stamp", "ПРОТОКОЛ УЧТЁН")
    schematic = params.get("schematic", "hatch")  # "hatch" | "methane_vs_impact" | "none"

    hdr_font = load_font("mono_bold", 28)
    sub_font = load_font("mono_bold", 20)
    body_font = load_font("mono", 22)
    sm_font = load_font("mono", 17)

    # Textured wooden workbench desk background + cast shadow under folder
    bg = _build_wood_desk_base(TARGET_W, TARGET_H, seed=1994)
    shadow = Image.new("RGBA", (TARGET_W, TARGET_H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow, "RGBA")
    sd.rectangle([176, 82, 1770, 1024], fill=(8, 7, 5, 155))
    shadow = shadow.filter(ImageFilter.GaussianBlur(14))
    bg = Image.alpha_composite(bg.convert("RGBA"), shadow).convert("RGB")

    d = ImageDraw.Draw(bg)
    # Manilla folder backing
    d.rectangle([165, 70, 1755, 1010], fill=(154, 140, 108), outline=(85, 76, 58), width=3)

    # Aged cream paper canvas with natural fiber grain (rendered cleanly then tilted slightly)
    px0, py0, px1, py1 = 210, 95, 1710, 985
    pw, ph = px1 - px0, py1 - py0
    rng_p = np.random.default_rng(42)
    fiber = rng_p.normal(0.0, 3.0, (ph, pw, 1)).astype(np.float32)
    paper_arr = np.full((ph, pw, 3), [216.0, 208.0, 185.0], dtype=np.float32) + fiber
    paper = Image.fromarray(np.clip(paper_arr, 0, 255).astype(np.uint8))

    # Ink layer rendered on white for authentic multiply bleed into paper fibers
    ink_layer = Image.new("RGB", (pw, ph), (255, 255, 255))
    ik = ImageDraw.Draw(ink_layer)

    # Ledger baseline rules locked strictly to body_font baselines (64px pitch!)
    line_ys: List[int] = []
    for idx, line_txt in enumerate(lines):
        ly = 195 + idx * 64
        line_ys.append(py0 + ly)
        ik.line([(55, ly + 28), (pw - 55, ly + 28)], fill=(214, 210, 198), width=1)
        ik.text((75, ly), line_txt, fill=(30, 30, 28), font=body_font)

    # Double header rule
    ik.text((65, 48), doc_title, fill=(28, 28, 26), font=hdr_font)
    ik.text((65, 92), doc_subtitle, fill=(65, 62, 56), font=sub_font)
    ik.line([(65, 132), (pw - 65, 132)], fill=(45, 45, 42), width=3)
    ik.line([(65, 138), (pw - 65, 138)], fill=(45, 45, 42), width=1)

    if schematic == "hatch":
        bx0, by0, bx1, by1 = 75, 490, pw - 75, ph - 65
        ik.rectangle([bx0, by0, bx1, by1], fill=(242, 238, 228), outline=(65, 65, 58), width=2)
        ik.text((bx0 + 20, by0 + 14), "СХЕМА РЕВИЗИОННОГО КОЛОДЦА И УРОВНЕМЕРА (РАЗРЕЗ)", fill=(45, 45, 40), font=sm_font)
        ik.rectangle([bx0 + 60, by0 + 65, bx0 + 360, by0 + 82], fill=(110, 94, 72))
        ik.rectangle([bx0 + 480, by0 + 65, bx0 + 780, by0 + 82], fill=(110, 94, 72))
        ik.line([(bx0 + 420, by0 + 74), (bx0 + 420, by0 + 275)], fill=(35, 38, 42), width=3)
        ik.ellipse([bx0 + 402, by0 + 265, bx0 + 438, by0 + 295], fill=(158, 84, 52), outline=(45, 30, 22), width=2)
        ik.line([(bx0 + 60, by0 + 280), (bx0 + 780, by0 + 280)], fill=(72, 98, 108), width=3)
        ik.text((bx0 + 820, by0 + 100), "• ОТМЕТКА ПОЛА: 0.00 М", fill=(45, 45, 40), font=sm_font)
        ik.text((bx0 + 820, by0 + 140), "• ПОПЛАВОК: -3.80 М", fill=(45, 45, 40), font=sm_font)
        ik.text((bx0 + 820, by0 + 180), "• ГРУНТ: КОРЕННАЯ ГЛИНА", fill=(45, 45, 40), font=sm_font)
        ik.text((bx0 + 820, by0 + 220), "• СТАТУС: ЗАМЕР В НОРМЕ", fill=(45, 84, 45), font=sm_font)
    elif schematic == "methane_vs_impact":
        bx0, by0, bx1, by1 = 75, 490, pw - 75, ph - 65
        ik.rectangle([bx0, by0, bx1, by1], fill=(242, 238, 228), outline=(65, 65, 58), width=2)
        ik.text((bx0 + 20, by0 + 14), "СРАВНЕНИЕ ГИПОТЕЗ: ГАЗОВЫЙ КАРМАН vs МЕХАНИЧЕСКИЙ ИМПУЛЬС", fill=(45, 45, 40), font=sm_font)
        m_pts = [(bx0 + 40 + x * 12, by0 + 185 - math.sin(x * 0.4) * 28 * math.exp(-x * 0.03) - (x % 3) * 4) for x in range(42)]
        ik.line(m_pts, fill=(65, 78, 86), width=3)
        ik.text((bx0 + 45, by0 + 250), "А) ПРОРЫВ МЕТАНА: ХАОТИЧНОЕ СТРАВЛИВАНИЕ", fill=(65, 75, 82), font=sm_font)
        rx_off = bx0 + 690
        i_pts = []
        for x in range(44):
            spike = -115 if x in (10, 22, 34) else 0
            i_pts.append((rx_off + x * 12, by0 + 215 + spike))
        ik.line(i_pts, fill=(158, 36, 30), width=3)
        ik.text((rx_off, by0 + 250), "Б) ФАКТ (ШУРФ №7): СТРОГИЙ ПЕРИОД 240.0 С", fill=(158, 36, 30), font=sm_font)

    # Rotated purple wet-ink archive stamp (with ample margin so corners never clip)
    stamp_patch = Image.new("RGB", (296, 112), (255, 255, 255))
    st_d = ImageDraw.Draw(stamp_patch)
    st_d.rectangle([18, 18, 278, 94], outline=(62, 72, 138), width=3)
    st_d.text((38, 46), stamp_text, fill=(62, 72, 138), font=sm_font)
    stamp_rot = stamp_patch.rotate(4.2, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255))
    ink_layer.paste(stamp_rot, (pw - 335, 22))

    # Multiply-blend ink onto fibrous archival paper
    composed_paper = blend_multiply(np.asarray(paper, dtype=np.float32), np.asarray(ink_layer, dtype=np.float32))
    paper_img = Image.fromarray(composed_paper.astype(np.uint8))
    d_p = ImageDraw.Draw(paper_img)
    d_p.rectangle([0, 0, pw - 1, ph - 1], outline=(112, 104, 88), width=2)
    bg.paste(paper_img, (px0, py0))

    finish = get_live_film_finish(grain_strength=5.0, vignette_strength=0.38, warm_tungsten=True)

    drift_vf = _build_drift_vf(num_frames, drift_amp=0.045, w=TARGET_W, h=TARGET_H)
    with _FFmpegPipeWriter(output_path, TARGET_W, TARGET_H, fps, extra_vf=drift_vf) as writer:
        for f_idx in range(num_frames):
            prog = f_idx / max(1.0, float(num_frames - 1))
            frame_arr = np.asarray(bg, dtype=np.float32)

            # Progressive 2x AA red-pencil underline multiply-blended onto paper
            if 0 <= highlight_idx < len(line_ys):
                hl_prog = min(1.0, max(0.0, (prog - 0.15) / 0.45))
                if hl_prog > 0.0:
                    ly = line_ys[highlight_idx] + 31
                    ux0 = px0 + 72
                    ux1 = ux0 + int(980 * hl_prog)

                    def _draw_pencil(pd: ImageDraw.ImageDraw, sc: int) -> None:
                        pd.line([(0, 8 * sc), ((ux1 - ux0) * sc, 8 * sc)], fill=(178, 36, 30, 215), width=4 * sc)

                    pw_bar = max(12, ux1 - ux0 + 4)
                    bar_rgba = _render_2x_rgba((pw_bar, 16), _draw_pencil)
                    bar_arr = np.asarray(bar_rgba, dtype=np.float32)
                    alpha_m = (bar_arr[..., 3] / 255.0)
                    y0_b = max(0, ly - 8)
                    y1_b = min(TARGET_H, y0_b + 16)
                    x0_b = max(0, ux0)
                    x1_b = min(TARGET_W, x0_b + pw_bar)
                    bh, bw = y1_b - y0_b, x1_b - x0_b
                    if bh > 0 and bw > 0:
                        frame_arr[y0_b:y1_b, x0_b:x1_b] = blend_multiply(
                            frame_arr[y0_b:y1_b, x0_b:x1_b],
                            bar_arr[:bh, :bw, :3],
                            alpha_m[:bh, :bw],
                        )

            writer.write_raw(finish.apply_grain_u8(np.clip(frame_arr, 0, 255).astype(np.uint8), f_idx).tobytes())
    return output_path
