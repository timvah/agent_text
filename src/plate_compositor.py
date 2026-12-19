"""Photorealistic Plate Compositor & Perspective Telemetry Engine.

Provides data-driven compositing over real photographic/FLUX plates via per-plate
`*.plate_meta.json` sidecar files:
- Perspective homography warping (PIL Image.Transform.PERSPECTIVE) onto 4-point screen/paper quads
- Additive/screen phosphor glow and radial indicator lamp synthesis
- Multiply archival ink/document blending onto textured paper and desk surfaces
- Rolling 45-frame live Svema 35mm film grain + vignette finish applied last
"""

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

TARGET_W = 1920
TARGET_H = 1080


class QuadSpec(BaseModel):
    """4-point destination quad in 1920x1080 canvas coordinates (TL, TR, BR, BL)."""

    points: List[List[float]] = Field(..., min_length=4, max_length=4)
    opacity: float = Field(default=0.92, ge=0.0, le=1.0)
    blend_mode: str = Field(default="screen", description="screen | multiply | alpha")


class MeterSpec(BaseModel):
    """Analog needle meter overlay region inside a photographic hardware plate."""

    quad: List[List[float]] = Field(..., min_length=4, max_length=4)
    pivot_rel: Tuple[float, float] = (0.5, 0.90)
    needle_len_rel: float = 0.72
    min_deg: float = 222.0
    max_deg: float = 318.0
    backlight_color: Tuple[int, int, int] = (232, 196, 128)
    needle_color: Tuple[int, int, int] = (182, 36, 28)


class LampSpec(BaseModel):
    """Indicator lamp or warm practical light source inside a plate."""

    x: float
    y: float
    radius: float = 28.0
    color: Tuple[int, int, int] = (240, 80, 42)
    flicker_hz: float = 0.0
    flicker_amp: float = 0.0
    role: str = Field(default="ambient", description="tx | rx | dial | ambient")


class PlateMeta(BaseModel):
    """Per-plate sidecar metadata storing quads, lights, and atmospheric masks."""

    plate_name: str
    plate_type: str = "atmospheric"
    reference_resolution: Tuple[int, int] = (1920, 1080)
    screen_quads: Dict[str, QuadSpec] = Field(default_factory=dict)
    meters: Dict[str, MeterSpec] = Field(default_factory=dict)
    lamps: List[LampSpec] = Field(default_factory=list)
    water_band_y: Optional[Tuple[float, float]] = None
    water_band_x: Optional[Tuple[float, float]] = None
    mist_band_y: Optional[Tuple[float, float]] = None
    camera_crops: Dict[str, List[int]] = Field(
        default_factory=dict,
        description="Named framing crop boxes [x0, y0, x1, y1] for multi-angle coverage",
    )


def load_plate_meta(plate_path: Path) -> Optional[PlateMeta]:
    """Loads `<plate_stem>.plate_meta.json` or sibling `plate_meta.json` if present."""
    plate_path = Path(plate_path)
    candidates = [
        plate_path.with_suffix(".plate_meta.json"),
        plate_path.parent / f"{plate_path.stem}_meta.json",
        plate_path.parent / "plate_meta.json",
    ]
    for cand in candidates:
        if cand.exists():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                # Support either single PlateMeta or multi-plate dict keyed by stem
                if isinstance(data, dict) and plate_path.stem in data and "plate_name" not in data:
                    data = data[plate_path.stem]
                return PlateMeta.model_validate(data)
            except Exception as exc:
                logger.warning("Failed to parse plate metadata %s: %s", cand, exc)
    return None


def find_hardware_plate_and_meta(
    project_id: Optional[str],
    subtype: str,
) -> Optional[Tuple[Path, PlateMeta]]:
    """Searches project asset_bank for a photographic hardware/desk plate with sidecar metadata."""
    search_roots: List[Path] = []
    if project_id:
        bank = Path("data/projects") / project_id / "asset_bank"
        search_roots.extend([bank / "hardware", bank / "plates", bank / "documents"])

    aliases = {
        "radio_transceiver": ["angara_1_radio", "radio"],
        "dossier": ["archival_dossier_desk", "dossier_desk", "archival_desk"],
        "cassette_deck": ["cassette_deck_legenda", "cassette", "legenda"],
        "barograph": ["barograph_m22an", "barograph"],
        "stopwatch": ["stopwatch_komandirskie", "stopwatch"],
        "seismograph_n349": ["seismograph_n349", "seismograph"],
        "borehole_probe": ["borehole_winch_pit7", "borehole"],
    }
    tokens = aliases.get(subtype, [subtype])

    for root in search_roots:
        if not root.exists():
            continue
        for ext in (".jpg", ".jpeg", ".png"):
            for img_path in sorted(root.glob(f"*{ext}")):
                stem_l = img_path.stem.lower()
                if any(tok in stem_l for tok in tokens):
                    meta = load_plate_meta(img_path)
                    if meta is not None:
                        return img_path, meta
    return None


def compute_perspective_coeffs(
    src_size: Tuple[int, int],
    dst_quad: Sequence[Sequence[float]],
) -> Tuple[float, ...]:
    """Solves 8-parameter backward homography mapping dst_quad -> src rectangle for PIL PERSPECTIVE.

    PIL `Image.transform(..., Image.Transform.PERSPECTIVE, coeffs)` maps each destination (x, y)
    to source (u, v) = ((a*x + b*y + c)/(g*x + h*y + 1), (d*x + e*y + f)/(g*x + h*y + 1)).
    """
    sw, sh = float(src_size[0]), float(src_size[1])
    src_pts = [(0.0, 0.0), (sw, 0.0), (sw, sh), (0.0, sh)]
    if len(dst_quad) != 4:
        raise ValueError("dst_quad must contain exactly 4 points")

    matrix = []
    rhs = []
    for (u, v), (x, y) in zip(src_pts, dst_quad):
        matrix.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        rhs.append(u)
        matrix.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        rhs.append(v)

    a = np.asarray(matrix, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    coeffs = np.linalg.solve(a, b)
    return tuple(float(c) for c in coeffs)


def warp_image_to_quad(
    src_img: Image.Image,
    dst_quad: Sequence[Sequence[float]],
    canvas_size: Tuple[int, int] = (TARGET_W, TARGET_H),
) -> Image.Image:
    """Warps a source RGBA/RGB image into a 4-point quad on a transparent/black canvas."""
    coeffs = compute_perspective_coeffs(src_img.size, dst_quad)
    return src_img.transform(
        canvas_size,
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BICUBIC,
    )


def blend_screen(base_f: np.ndarray, overlay_f: np.ndarray, opacity: float = 1.0) -> np.ndarray:
    """Screen-blends linear/sRGB [0..255] float32 arrays (1 - (1-a)*(1-b))."""
    ov = np.clip(overlay_f * opacity, 0.0, 255.0) / 255.0
    bs = np.clip(base_f, 0.0, 255.0) / 255.0
    out = 1.0 - (1.0 - bs) * (1.0 - ov)
    return np.clip(out * 255.0, 0.0, 255.0)


def blend_multiply(
    base_f: np.ndarray,
    ink_f: np.ndarray,
    mask_alpha: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Multiply-blends ink/paper onto base_f so photographic grain/shadows show through."""
    bs = np.clip(base_f, 0.0, 255.0) / 255.0
    ik = np.clip(ink_f, 0.0, 255.0) / 255.0
    mult = bs * ik
    if mask_alpha is not None:
        a = np.clip(mask_alpha, 0.0, 1.0)
        if a.ndim == 2:
            a = a[..., np.newaxis]
        out = bs * (1.0 - a) + mult * a
    else:
        out = mult
    return np.clip(out * 255.0, 0.0, 255.0)


def draw_radial_glow(
    canvas_f: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    color: Tuple[int, int, int],
    intensity: float = 0.85,
) -> None:
    """Adds smooth radial tungsten/LED glow onto a float32 HxWx3 [0..255] buffer in-place."""
    if intensity <= 0.01 or radius <= 1.0:
        return
    h, w, _ = canvas_f.shape
    r_int = int(math.ceil(radius))
    x0 = max(0, int(cx) - r_int)
    x1 = min(w, int(cx) + r_int + 1)
    y0 = max(0, int(cy) - r_int)
    y1 = min(h, int(cy) + r_int + 1)
    if x1 <= x0 or y1 <= y0:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dist2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / max(1.0, radius * radius)
    falloff = np.exp(-dist2 * 3.2) * np.clip(1.0 - dist2, 0.0, 1.0)
    glow = falloff[..., np.newaxis] * np.array(color, dtype=np.float32)[None, None, :] * intensity

    patch = canvas_f[y0:y1, x0:x1]
    # Screen add inside local bounding box
    bs = patch / 255.0
    ov = np.clip(glow, 0.0, 255.0) / 255.0
    canvas_f[y0:y1, x0:x1] = (1.0 - (1.0 - bs) * (1.0 - ov)) * 255.0


class LiveFilmFinish:
    """Rolling 45-frame Svema 35mm live grain bank + radial tungsten vignette applied last."""

    def __init__(
        self,
        width: int = TARGET_W,
        height: int = TARGET_H,
        num_frames: int = 45,
        grain_strength: float = 5.5,
        vignette_strength: float = 0.38,
        warm_tungsten: bool = True,
    ):
        self.width = width
        self.height = height
        self.num_frames = num_frames

        rng = np.random.default_rng(1994)
        # Precompute 45 slightly correlated 2D film grain tiles (fast uint8/int16 lookup)
        self.grain_bank: List[np.ndarray] = []
        for _ in range(num_frames):
            # Subtle coarse + fine 35mm emulsion grain
            fine = rng.normal(0.0, grain_strength * 0.72, (height, width)).astype(np.float32)
            coarse_sm = rng.normal(0.0, grain_strength * 0.55, (height // 2, width // 2)).astype(np.float32)
            coarse = np.repeat(np.repeat(coarse_sm, 2, axis=0), 2, axis=1)[:height, :width]
            g = np.clip(np.round(fine + coarse), -28, 28).astype(np.int16)[..., np.newaxis]
            self.grain_bank.append(g)

        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        nx = (xx - width * 0.5) / (width * 0.5)
        ny = (yy - height * 0.5) / (height * 0.5)
        dist2 = nx * nx + ny * ny

        self.vig = np.clip(1.0 - vignette_strength * (dist2 ** 1.15), 0.28, 1.0)[..., np.newaxis].astype(np.float32)
        if warm_tungsten:
            center_glow = np.clip(1.0 - 0.65 * dist2, 0.0, 1.0)
            self.r_shift = (center_glow * 5.0).astype(np.float32)
            self.b_shift = (-(1.0 - center_glow) * 3.5).astype(np.float32)
        else:
            self.r_shift = None
            self.b_shift = None

    def apply(self, frame: Image.Image | np.ndarray, frame_idx: int) -> Image.Image:
        """Applies vignette + rolling temporal 35mm grain as the final compositing step."""
        if isinstance(frame, Image.Image):
            arr = np.asarray(frame, dtype=np.float32)
        else:
            arr = frame.astype(np.float32, copy=True)

        arr *= self.vig
        if self.r_shift is not None and self.b_shift is not None:
            arr[..., 0] += self.r_shift
            arr[..., 2] += self.b_shift

        grain = self.grain_bank[frame_idx % self.num_frames]
        arr += grain
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    def apply_grain_u8(self, frame_u8: np.ndarray, frame_idx: int) -> np.ndarray:
        """Applies rolling temporal 35mm grain directly on a uint8 HxWx3 buffer (fast path)."""
        grain = self.grain_bank[frame_idx % self.num_frames]
        out = frame_u8.astype(np.int16) + grain
        return np.clip(out, 0, 255).astype(np.uint8)


_FINISH_CACHE: Dict[Tuple[int, int, float, float, bool], LiveFilmFinish] = {}


def get_live_film_finish(
    width: int = TARGET_W,
    height: int = TARGET_H,
    grain_strength: float = 5.5,
    vignette_strength: float = 0.38,
    warm_tungsten: bool = True,
) -> LiveFilmFinish:
    """Returns cached LiveFilmFinish instance to avoid regenerating 45x 1080p grain frames per clip."""
    key = (width, height, round(grain_strength, 2), round(vignette_strength, 2), warm_tungsten)
    if key not in _FINISH_CACHE:
        _FINISH_CACHE[key] = LiveFilmFinish(
            width=width,
            height=height,
            grain_strength=grain_strength,
            vignette_strength=vignette_strength,
            warm_tungsten=warm_tungsten,
        )
    return _FINISH_CACHE[key]
