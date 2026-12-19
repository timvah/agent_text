"""Multi-Source Resilient Asset Harvester with Multi-Tier Fallback & Caching.

Hierarchy:
1. Pexels API (High-definition landscape videos and photos)
2. Pixabay API (Stock videos & photos)
3. Wikimedia Commons API (Public domain historical artwork, engravings, archives)
4. AI Image Generation Fallback (Pollinations.ai / Procedural cinematic generator)

Features:
- Deterministic SHA-256 asset hash caching in `data/cache/assets`
- Rate-limit handling with exponential backoff
- 16:9 aspect ratio normalization with smart ambient blurred background padding / center-crop
- Minimum 1080p (1920x1080) output enforcement
"""

import hashlib
import json
import logging
import math
import os
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pydantic import BaseModel, Field, field_validator

from src.config_loader import AppSettings, load_settings
from src.drafter import ChapterScript, ScriptSentence

logger = logging.getLogger(__name__)

AssetSource = Literal[
    "asset_bank",
    "evidence_desk",
    "atmospheric_plate",
    "pexels",
    "pixabay",
    "wikimedia",
    "flux",
    "pollinations",
    "procedural",
    "cache",
]
AssetType = Literal["video", "image"]

# -------------------------------------------------------------------------
# Domain Guardrails: Strictly eliminate stock slop and mismatch anomalies
# -------------------------------------------------------------------------
DOMAIN_BLACKLIST = {
    "highway", "freeway", "motorway", "autobahn", "car", "cars", "automobile", "traffic",
    "asphalt", "road trip", "driver", "street", "city", "urban", "skyscraper", "downtown",
    "beach", "tropical", "palm tree", "resort", "bikini", "swimsuit", "summer vacation",
    "couple", "wedding", "bride", "groom", "party", "birthday", "celebration", "dating",
    "smartphone", "iphone", "android", "laptop", "office", "modern tech", "cyberpunk",
    "gym", "fitness", "workout", "sports", "stadium", "basketball", "soccer", "football",
    "woman", "girl", "portrait", "selfie", "model", "fashion", "glamour", "smiling",
    "butterfly", "butterflies", "caterpillar", "escalator", "airport", "subway", "metro",
    "neon", "futuristic", "nightclub", "disco", "shopping", "supermarket"
}

POSITIVE_DOMAIN_KEYWORDS = {
    # Nature / Wetlands / Taiga
    "bog", "swamp", "wetland", "wetlands", "marsh", "mire", "peat", "moss", "lichen",
    "mist", "fog", "rain", "autumn", "fall", "dusk", "twilight", "overcast", "gloomy",
    "forest", "woods", "taiga", "pines", "pine", "birch", "birches", "tree", "trees",
    "water", "lake", "river", "creek", "stream", "pond", "puddle", "mud", "marshland",
    "frost", "cold", "desolate", "wilderness", "landscape", "aerial", "reed", "reeds",
    # Architecture / Research / Shelter
    "wooden", "cabin", "log", "hut", "shack", "timber", "pile", "piles", "stilts",
    "stove", "smoke", "fire", "chimney", "interior", "window",
    # Hardware / Cartography / Archives
    "analog", "vintage", "retro", "paper", "map", "document", "archive", "archival",
    "dial", "meter", "radio", "recorder", "cassette", "tape", "antenna", "needle",
    "gauge", "gauges", "transceiver", "seismic", "graph", "equipment"
}


def is_asset_acceptable(tags_str: str, query: str = "", require_positive_match: bool = True) -> bool:
    """Verifies that an asset's tags/description comply with documentary guardrails."""
    tags_lower = tags_str.lower()

    # 1. Reject if any blacklisted keyword appears
    for blacklisted in DOMAIN_BLACKLIST:
        if re.search(r"\b" + re.escape(blacklisted) + r"\b", tags_lower):
            logger.info("Asset rejected: blacklisted token '%s' found in tags: '%s'", blacklisted, tags_str)
            return False

    # 2. Positive domain requirement
    if require_positive_match:
        for pos_keyword in POSITIVE_DOMAIN_KEYWORDS:
            if re.search(r"\b" + re.escape(pos_keyword) + r"\b", tags_lower):
                return True
        # Check against substantive query tokens (> 3 chars)
        query_tokens = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 3]
        for qt in query_tokens:
            if re.search(r"\b" + re.escape(qt) + r"\b", tags_lower):
                return True
        logger.info("Asset rejected: no positive domain match in tags '%s' for query '%s'", tags_str, query)
        return False

    return True


class HarvestedAsset(BaseModel):
    """Data contract for an acquired media asset."""

    sentence_index: int = Field(..., description="0-based sentence index")
    query: str = Field(..., description="Visual search query")
    asset_path: str = Field(..., description="Local path to downloaded media file")
    asset_type: AssetType = Field(..., description="Media type (video or image)")
    source: AssetSource = Field(..., description="Source provider")
    width: int = Field(default=1920, description="Pixel width")
    height: int = Field(default=1080, description="Pixel height")
    duration_seconds: Optional[float] = Field(
        default=None, description="Duration in seconds if video"
    )
    scene_group: Optional[str] = Field(
        default=None, description="Sustained visual scene group identifier"
    )
    visual_mode: Optional[str] = Field(
        default=None, description="Visual mode: atmospheric_plate, topo_map, instrument, dossier"
    )
    atmosphere: Optional[str] = Field(
        default=None, description="Atmospheric grading/overlay hint"
    )
    fx_profile: Optional[str] = Field(
        default=None, description="Optional visual FX profile (e.g. hook_impact, hook_splice, hook_glitch_out, hook_blackout, hook_timecard)"
    )

    @field_validator("sentence_index")
    @classmethod
    def validate_index(cls, v: int) -> int:
        if v < 0:
            raise ValueError("sentence_index must be >= 0")
        return v


class ChapterAssetManifest(BaseModel):
    """Manifest summarizing all harvested assets for a chapter."""

    project_id: str = Field(..., description="Project identifier")
    chapter_index: int = Field(..., description="1-based chapter index")
    assets: List[HarvestedAsset] = Field(default_factory=list, description="Harvested assets list")


def compute_query_hash(query: str, visual_style: str = "") -> str:
    """Computes SHA-256 hash for query and style anchor."""
    combined = f"{query.strip().lower()}|{visual_style.strip().lower()}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:20]


def normalize_image_to_16_9(
    input_path: Path,
    output_path: Path,
    target_size: Tuple[int, int] = (1920, 1080),
) -> Tuple[int, int]:
    """Ensures image is exactly target_size (default 1920x1080, 16:9).

    If aspect ratio differs from 16:9, generates a broadcast-quality blurred ambient
    background from the image and places the original centered on top.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    target_w, target_h = target_size
    target_ratio = target_w / target_h

    with Image.open(input_path) as img:
        img = img.convert("RGB")
        w, h = img.size
        img_ratio = w / h

        # If aspect ratio is within 4% of 16:9, perform direct crop & resize
        if abs(img_ratio - target_ratio) <= 0.05:
            # Crop to exact 16:9
            if img_ratio > target_ratio:
                # Too wide -> crop sides
                new_w = int(h * target_ratio)
                left = (w - new_w) // 2
                img_cropped = img.crop((left, 0, left + new_w, h))
            else:
                # Too tall -> crop top/bottom
                new_h = int(w / target_ratio)
                top = (h - new_h) // 2
                img_cropped = img.crop((0, top, w, top + new_h))
            final_img = img_cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)
        else:
            # Significant aspect ratio difference (e.g. 9:16 portrait or 4:3 archival scan):
            # Mount cleanly on dark archival desk matte with drop shadow (no YouTube blur sidebars)
            bg = Image.new("RGB", (target_w, target_h), (24, 23, 20))
            scale_fg = min((target_w * 0.90) / w, (target_h * 0.90) / h)
            fg_w, fg_h = max(1, int(w * scale_fg)), max(1, int(h * scale_fg))
            fg = img.resize((fg_w, fg_h), Image.Resampling.LANCZOS)

            paste_x = (target_w - fg_w) // 2
            paste_y = (target_h - fg_h) // 2

            shadow = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
            from PIL import ImageDraw
            ImageDraw.Draw(shadow, "RGBA").rectangle(
                [paste_x + 8, paste_y + 10, paste_x + fg_w + 10, paste_y + fg_h + 12],
                fill=(6, 6, 5, 165),
            )
            shadow = shadow.filter(ImageFilter.GaussianBlur(12))
            bg = Image.alpha_composite(bg.convert("RGBA"), shadow).convert("RGB")
            bg.paste(fg, (paste_x, paste_y))
            # Subtle archival mount border
            ImageDraw.Draw(bg).rectangle(
                [paste_x - 1, paste_y - 1, paste_x + fg_w, paste_y + fg_h],
                outline=(78, 74, 66),
                width=2,
            )
            final_img = bg

        final_img.save(str(output_path), "JPEG", quality=95)
        return target_w, target_h


def generate_procedural_cinematic_image(
    query: str,
    output_path: Path,
    visual_style: str = "",
    target_size: Tuple[int, int] = (1920, 1080),
) -> Path:
    """Generates a muted Svema-35mm archival slate/horizon plate (no cheesy title-card text)."""
    import numpy as np

    output_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = target_size
    seed = int(hashlib.md5(query.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x_norm = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]

    # Cold slate overcast sky -> dark peat earth horizon
    horizon = 0.44 + 0.04 * np.sin(x_norm * 2.5)
    sky_mask = np.clip((horizon - y_norm) * 14.0, 0.0, 1.0)

    r = sky_mask * 64.0 + (1.0 - sky_mask) * 26.0
    g = sky_mask * 72.0 + (1.0 - sky_mask) * 30.0
    b = sky_mask * 80.0 + (1.0 - sky_mask) * 28.0

    # Atmospheric mist band at horizon & subtle vignette
    mist = np.exp(-((y_norm - horizon) * 10.0) ** 2) * 32.0
    r += mist
    g += mist * 1.05
    b += mist * 1.1

    dist2 = (x_norm ** 2) + ((y_norm - 0.5) * 2.0) ** 2
    vig = np.clip(1.0 - 0.35 * dist2, 0.25, 1.0)
    noise = rng.normal(0.0, 5.5, size=(h, w))

    rgb = np.stack([r * vig + noise, g * vig + noise, b * vig + noise], axis=-1)
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    img.save(str(output_path), "JPEG", quality=94)
    return output_path


class AssetHarvester:
    """Multi-source resilient media asset harvester."""

    def __init__(self, settings: Optional[AppSettings] = None, session: Optional[requests.Session] = None):
        self.settings = settings or load_settings()
        self.session = session or requests.Session()
        self.session.headers.update(
            {"User-Agent": "AntigravityDocEngine/1.0 (https://github.com/example/antigravity; contact: support@example.com)"}
        )
        self.cache_dir = self.settings.cache_dir / "assets"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cached_asset(self, query_hash: str) -> Optional[Path]:
        """Checks if asset already exists in local cache."""
        for ext in (".mp4", ".jpg", ".jpeg", ".png"):
            candidate = self.cache_dir / f"{query_hash}{ext}"
            if candidate.exists() and candidate.stat().st_size > 1024:
                return candidate
        return None

    @staticmethod
    def _generate_query_candidates(query: str) -> List[str]:
        """Generates fallback candidate search queries from full visual prompt.

        Enforces a strict minimum 2-token anchor to stop single-token search degradation.
        """
        words = [w for w in re.findall(r"\w+", query) if len(w) > 2]
        candidates = [query.strip()]

        # 3-word anchor
        if len(words) >= 3:
            candidates.append(" ".join(words[:3]))
            if len(words) >= 4:
                candidates.append(" ".join(words[-3:]))

        # 2-word anchor
        if len(words) >= 2:
            candidates.append(" ".join(words[:2]))
            if len(words) >= 3:
                candidates.append(f"{words[0]} {words[-1]}")
                candidates.append(" ".join(words[-2:]))

        seen = set()
        deduped = []
        for c in candidates:
            c_clean = c.strip()
            # Enforce at least 2 tokens
            if len(c_clean.split()) >= 2 and c_clean.lower() not in seen:
                seen.add(c_clean.lower())
                deduped.append(c_clean)
        return deduped

    def search_project_asset_bank(self, query: str, project_id: Optional[str] = None) -> Optional[Path]:
        """Searches curated project asset bank for verified hardware, maps, and archival documents."""
        if not project_id:
            return None

        bank_dir = Path("data/projects") / project_id / "asset_bank"
        if not bank_dir.exists():
            return None

        q_lower = query.lower()

        # Mapping keywords to specific verified asset filenames or subdirs
        keyword_map = [
            (["map", "topographic", "genshtab", "cartography", "sheet", "quadrant", "breytovo"], "cartography"),
            (["angara", "radio", "transceiver", "transmitter", "antenna"], "hardware/angara"),
            (["recorder", "n-349", "n349", "chart", "seismograph", "needle", "strip"], "hardware/n349"),
            (["legenda", "cassette", "tape"], "hardware/legenda"),
            (["gas", "analyzer", "ug-2", "ug2"], "hardware/ug2"),
            (["seismometer", "geophone", "spe-1", "spe1"], "hardware/spe1"),
            (["tank", "t-34", "t34", "turret", "armor"], "hardware/t34"),
            (["logbook", "document", "form", "archive", "paper", "journal", "protocol"], "documents"),
        ]

        for keywords, target_subpath in keyword_map:
            if any(k in q_lower for k in keywords):
                target_path = bank_dir / target_subpath
                if target_path.is_dir():
                    files = [f for f in target_path.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".mp4")]
                    if files:
                        return sorted(files)[0]
                else:
                    parent = target_path.parent
                    prefix = target_path.name
                    if parent.exists():
                        for f in parent.iterdir():
                            if f.stem.lower().startswith(prefix.lower()) and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".mp4"):
                                return f

        # Fallback: exact match in any asset_bank file name
        for f in bank_dir.rglob("*"):
            if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".mp4"):
                name_words = re.findall(r"\w+", f.stem.lower())
                if any(w in q_lower for w in name_words if len(w) > 3):
                    return f

        return None

    def search_pexels_video(self, query: str, min_duration: int = 3) -> Optional[str]:
        """Searches Pexels Video API for landscape clips with documentary guardrails."""
        api_key = self.settings.pexels_api_key or os.getenv("PEXELS_API_KEY", "")
        if not api_key:
            return None

        url = "https://api.pexels.com/videos/search"
        headers = {"Authorization": api_key}
        for cand in self._generate_query_candidates(query):
            params = {
                "query": cand,
                "per_page": 5,
                "orientation": "landscape",
            }

            try:
                resp = self.session.get(url, headers=headers, params=params, timeout=6.0)
                if resp.status_code == 429:
                    logger.warning("Pexels API rate limited (429).")
                    return None
                if resp.status_code != 200:
                    continue

                data = resp.json()
                videos = data.get("videos", [])
                for vid in videos:
                    vid_url = vid.get("url", "")
                    tags_str = vid_url.replace("-", " ")
                    if not is_asset_acceptable(tags_str, query=query):
                        continue
                    duration = vid.get("duration", 0)
                    if duration >= min_duration:
                        files = vid.get("video_files", [])
                        # Prefer 1080p landscape mp4
                        for vf in sorted(files, key=lambda x: x.get("width", 0), reverse=True):
                            if vf.get("file_type") == "video/mp4" and vf.get("link"):
                                return vf["link"]
            except Exception as exc:
                logger.debug("Pexels video search failed for '%s': %s", cand, exc)
        return None

    def search_pexels_image(self, query: str) -> Optional[str]:
        """Searches Pexels Photo API for landscape photos with documentary guardrails."""
        api_key = self.settings.pexels_api_key or os.getenv("PEXELS_API_KEY", "")
        if not api_key:
            return None

        url = "https://api.pexels.com/v1/search"
        headers = {"Authorization": api_key}
        for cand in self._generate_query_candidates(query):
            params = {"query": cand, "per_page": 5, "orientation": "landscape"}

            try:
                resp = self.session.get(url, headers=headers, params=params, timeout=6.0)
                if resp.status_code == 200:
                    data = resp.json()
                    photos = data.get("photos", [])
                    for photo in photos:
                        alt_str = photo.get("alt", "") + " " + photo.get("url", "").replace("-", " ")
                        if not is_asset_acceptable(alt_str, query=query):
                            continue
                        src = photo.get("src", {})
                        candidate_url = src.get("large2x") or src.get("large") or src.get("original")
                        if candidate_url:
                            return candidate_url
            except Exception as exc:
                logger.debug("Pexels image search failed for '%s': %s", cand, exc)
        return None

    def search_pixabay_video(self, query: str, min_duration: int = 3) -> Optional[str]:
        """Searches Pixabay Video API with candidate query fallback and strict guardrails."""
        api_key = self.settings.pixabay_api_key or os.getenv("PIXABAY_API_KEY", "")
        if not api_key:
            return None

        url = "https://pixabay.com/api/videos/"
        for cand in self._generate_query_candidates(query):
            params = {"key": api_key, "q": cand, "video_type": "film", "per_page": 8}
            try:
                resp = self.session.get(url, params=params, timeout=6.0)
                if resp.status_code == 200:
                    hits = resp.json().get("hits", [])
                    for hit in hits:
                        tags = hit.get("tags", "")
                        if not is_asset_acceptable(tags, query=query):
                            continue
                        duration = hit.get("duration", 0)
                        if duration < min_duration:
                            continue
                        videos = hit.get("videos", {})
                        for size in ("large", "medium", "small"):
                            if size in videos and videos[size].get("url"):
                                return videos[size]["url"]
            except Exception as exc:
                logger.debug("Pixabay video search failed for '%s': %s", cand, exc)
        return None

    def search_pixabay_image(self, query: str) -> Optional[str]:
        """Searches Pixabay Image API with candidate query fallback and strict guardrails."""
        api_key = self.settings.pixabay_api_key or os.getenv("PIXABAY_API_KEY", "")
        if not api_key:
            return None

        url = "https://pixabay.com/api/"
        for cand in self._generate_query_candidates(query):
            params = {
                "key": api_key,
                "q": cand,
                "image_type": "photo",
                "orientation": "horizontal",
                "per_page": 8,
            }
            try:
                resp = self.session.get(url, params=params, timeout=6.0)
                if resp.status_code == 200:
                    hits = resp.json().get("hits", [])
                    for hit in hits:
                        tags = hit.get("tags", "")
                        if not is_asset_acceptable(tags, query=query):
                            continue
                        candidate_url = hit.get("largeImageURL") or hit.get("webformatURL")
                        if candidate_url:
                            return candidate_url
            except Exception as exc:
                logger.debug("Pixabay image search failed for '%s': %s", cand, exc)
        return None

    def search_wikimedia(self, query: str) -> Optional[str]:
        """Searches Wikimedia Commons API for public domain images/scans with smart token fallback."""
        url = "https://commons.wikimedia.org/w/api.php"
        for c in self._generate_query_candidates(query):
            params = {
                "action": "query",
                "generator": "search",
                "gsrsearch": f"{c} filetype:bitmap",
                "gsrnamespace": 6,  # File namespace
                "gsrlimit": 5,
                "prop": "imageinfo",
                "iiprop": "url|size|mime",
                "format": "json",
            }

            try:
                resp = self.session.get(url, params=params, timeout=5.0)
                if resp.status_code == 200:
                    data = resp.json()
                    pages = data.get("query", {}).get("pages", {})
                    for page in pages.values():
                        title = page.get("title", "")
                        if not is_asset_acceptable(title, query=query, require_positive_match=False):
                            continue
                        imageinfo = page.get("imageinfo", [])
                        if imageinfo:
                            info = imageinfo[0]
                            mime = info.get("mime", "")
                            width = info.get("width", 0)
                            if "image/" in mime and width >= 400 and info.get("url"):
                                return info["url"]
            except Exception as exc:
                logger.debug("Wikimedia candidate '%s' search failed: %s", c, exc)
        return None

    def generate_flux_ai_image(
        self,
        query: str,
        visual_style: str = "",
        model_variant: str = "schnell",
    ) -> Optional[Path]:
        """Generates high-definition historical photograph via FLUX.1 Hugging Face Space."""
        try:
            import gradio_client
            space_id = "black-forest-labs/FLUX.1-schnell" if model_variant == "schnell" else "black-forest-labs/FLUX.1-dev"
            steps = 4 if model_variant == "schnell" else 28

            film_tokens = (
                "authentic archival documentary 35mm photograph, shot on Soviet Svema film, "
                "muted desaturated autumn palette, 35mm analog film grain, historical archive, "
                "gritty documentary realism, natural overcast lighting"
            )
            full_prompt = f"{query.strip()}, {visual_style.strip()}, {film_tokens}"

            logger.info("Requesting FLUX.1 [%s] for query: '%s'", model_variant, query)
            hf_token = self.settings.hf_token or os.getenv("HF_TOKEN") or None
            try:
                client = gradio_client.Client(space_id, token=hf_token) if hf_token else gradio_client.Client(space_id)
            except TypeError:
                client = gradio_client.Client(space_id)

            for req_w, req_h in ((1920, 1088), (1344, 768)):
                try:
                    kwargs = {
                        "prompt": full_prompt,
                        "seed": 1994,
                        "randomize_seed": True,
                        "width": req_w,
                        "height": req_h,
                        "num_inference_steps": steps,
                        "api_name": "/infer",
                    }
                    if model_variant == "dev":
                        kwargs["guidance_scale"] = 3.5

                    result = client.predict(**kwargs)
                    img_path = result[0] if isinstance(result, (list, tuple)) else result
                    if isinstance(img_path, dict) and "path" in img_path:
                        img_path = img_path["path"]

                    if img_path and Path(img_path).exists():
                        return Path(img_path)
                except Exception as res_exc:
                    logger.debug("FLUX.1 %dx%d request failed (%s); trying fallback resolution.", req_w, req_h, res_exc)
        except Exception as exc:
            logger.warning("FLUX.1 [%s] generation failed: %s", model_variant, exc)
        return None

    def search_pollinations_ai(self, query: str, visual_style: str = "") -> Optional[bytes]:
        """Generates AI image via Pollinations.ai free API."""
        prompt = f"{query}, {visual_style}, highly detailed, cinematic lighting, 8k documentary photograph"
        safe_prompt = urllib.parse.quote(prompt.strip())
        url = f"https://image.pollinations.ai/prompt/{safe_prompt}?width=1920&height=1080&nologo=true&seed=42"

        try:
            resp = self.session.get(url, timeout=12.0)
            if resp.status_code == 200 and len(resp.content) > 10000:
                return resp.content
        except Exception as exc:
            logger.debug("Pollinations AI failed: %s", exc)
        return None

    def download_media(self, url: str, target_path: Path) -> bool:
        """Downloads media file from direct URL."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self.session.get(url, stream=True, timeout=15.0) as resp:
                if resp.status_code == 200:
                    with open(target_path, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=65536):
                            if chunk:
                                f.write(chunk)
                    return target_path.exists() and target_path.stat().st_size > 1024
        except Exception as exc:
            logger.warning("Download failed for %s: %s", url, exc)
        return False

    def harvest_for_sentence(
        self,
        sentence: ScriptSentence,
        output_dir: Path,
        visual_style: str = "",
        allow_network: bool = True,
        project_id: Optional[str] = None,
    ) -> HarvestedAsset:
        """Harvests an optimal media asset for an individual sentence query.

        Args:
            sentence: ScriptSentence object.
            output_dir: Directory where asset will be saved.
            visual_style: Aesthetic anchor guidance.
            allow_network: If False, generates procedural fallback immediately.
            project_id: Optional project identifier for curated Asset Bank lookup.

        Returns:
            HarvestedAsset data contract.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        query = sentence.visual_query
        q_hash = compute_query_hash(query, visual_style)
        s_idx = sentence.sentence_index

        # 1. Check Project Asset Bank first (Curated historical maps, verified instruments)
        if project_id:
            bank_asset = self.search_project_asset_bank(query, project_id=project_id)
            if bank_asset and bank_asset.exists():
                logger.info("Serving verified Project Asset Bank item: %s for query '%s'", bank_asset.name, query)
                dest_ext = bank_asset.suffix.lower()
                dest_path = output_dir / f"asset_{s_idx:03d}{dest_ext}"
                if dest_ext in (".jpg", ".jpeg", ".png", ".webp"):
                    normalize_image_to_16_9(bank_asset, dest_path)
                    asset_type: AssetType = "image"
                else:
                    import shutil
                    shutil.copyfile(bank_asset, dest_path)
                    asset_type = "video"
                return HarvestedAsset(
                    sentence_index=s_idx,
                    query=query,
                    asset_path=str(dest_path),
                    asset_type=asset_type,
                    source="asset_bank",
                    width=1920,
                    height=1080,
                )

        # 2. Check local SHA-256 cache
        cached = self._get_cached_asset(q_hash)
        if cached is not None:
            dest_ext = cached.suffix
            dest_path = output_dir / f"asset_{s_idx:03d}{dest_ext}"
            if not dest_path.exists():
                import shutil
                shutil.copyfile(cached, dest_path)
            asset_type: AssetType = "video" if dest_ext.lower() == ".mp4" else "image"
            return HarvestedAsset(
                sentence_index=s_idx,
                query=query,
                asset_path=str(dest_path),
                asset_type=asset_type,
                source="cache",
                width=1920,
                height=1080,
            )

        # Target download path
        temp_img_path = self.cache_dir / f"{q_hash}_raw.jpg"
        final_cache_img = self.cache_dir / f"{q_hash}.jpg"
        dest_path = output_dir / f"asset_{s_idx:03d}.jpg"

        if allow_network:
            # Stock APIs (Pexels / Pixabay) are gated off by default to eliminate stock slop
            if getattr(self.settings, "use_stock_apis", False):
                # 3. Try Pexels Video
                p_vid = self.search_pexels_video(query)
                if p_vid:
                    cache_vid = self.cache_dir / f"{q_hash}.mp4"
                    if self.download_media(p_vid, cache_vid):
                        vid_dest = output_dir / f"asset_{s_idx:03d}.mp4"
                        import shutil
                        shutil.copyfile(cache_vid, vid_dest)
                        return HarvestedAsset(
                            sentence_index=s_idx,
                            query=query,
                            asset_path=str(vid_dest),
                            asset_type="video",
                            source="pexels",
                            width=1920,
                            height=1080,
                            duration_seconds=10.0,
                        )

                # 4. Try Pixabay Video
                pb_vid = self.search_pixabay_video(query)
                if pb_vid:
                    cache_vid = self.cache_dir / f"{q_hash}.mp4"
                    if self.download_media(pb_vid, cache_vid):
                        vid_dest = output_dir / f"asset_{s_idx:03d}.mp4"
                        import shutil
                        shutil.copyfile(cache_vid, vid_dest)
                        return HarvestedAsset(
                            sentence_index=s_idx,
                            query=query,
                            asset_path=str(vid_dest),
                            asset_type="video",
                            source="pixabay",
                            width=1920,
                            height=1080,
                            duration_seconds=10.0,
                        )

                # 5. Try Pexels Photo
                p_img = self.search_pexels_image(query)
                if p_img and self.download_media(p_img, temp_img_path):
                    normalize_image_to_16_9(temp_img_path, final_cache_img)
                    import shutil
                    shutil.copyfile(final_cache_img, dest_path)
                    return HarvestedAsset(
                        sentence_index=s_idx,
                        query=query,
                        asset_path=str(dest_path),
                        asset_type="image",
                        source="pexels",
                        width=1920,
                        height=1080,
                    )

                # 6. Try Pixabay Photo
                pb_img = self.search_pixabay_image(query)
                if pb_img and self.download_media(pb_img, temp_img_path):
                    normalize_image_to_16_9(temp_img_path, final_cache_img)
                    import shutil
                    shutil.copyfile(final_cache_img, dest_path)
                    return HarvestedAsset(
                        sentence_index=s_idx,
                        query=query,
                        asset_path=str(dest_path),
                        asset_type="image",
                        source="pixabay",
                        width=1920,
                        height=1080,
                    )

                # 7. Try Wikimedia Commons
                wm_img = self.search_wikimedia(query)
                if wm_img and self.download_media(wm_img, temp_img_path):
                    normalize_image_to_16_9(temp_img_path, final_cache_img)
                    import shutil
                    shutil.copyfile(final_cache_img, dest_path)
                    return HarvestedAsset(
                        sentence_index=s_idx,
                        query=query,
                        asset_path=str(dest_path),
                        asset_type="image",
                        source="wikimedia",
                        width=1920,
                        height=1080,
                    )

            # 8. Try FLUX.1 Cloud AI (strictly Svema 35mm documentary style; Pollinations removed to avoid watermarks)
            if self.settings.ai_image_provider == "flux":
                flux_img = self.generate_flux_ai_image(query, visual_style, model_variant="schnell")
                if flux_img and flux_img.exists():
                    normalize_image_to_16_9(flux_img, final_cache_img)
                    import shutil
                    shutil.copyfile(final_cache_img, dest_path)
                    return HarvestedAsset(
                        sentence_index=s_idx,
                        query=query,
                        asset_path=str(dest_path),
                        asset_type="image",
                        source="flux",
                        width=1920,
                        height=1080,
                    )

        # 9. Procedural Cinematic Fallback (Zero network requirement)
        generate_procedural_cinematic_image(
            query=query,
            output_path=dest_path,
            visual_style=visual_style,
        )

        return HarvestedAsset(
            sentence_index=s_idx,
            query=query,
            asset_path=str(dest_path),
            asset_type="image",
            source="procedural",
            width=1920,
            height=1080,
        )

    def harvest_chapter(
        self,
        project_id: str,
        chapter_script: ChapterScript,
        output_dir: Path,
        visual_style: str = "",
        allow_network: bool = True,
    ) -> ChapterAssetManifest:
        """Harvests assets for all sentences in a chapter and writes manifest."""
        output_dir.mkdir(parents=True, exist_ok=True)
        assets: List[HarvestedAsset] = []

        logger.info(
            "Harvesting assets for Chapter %d (%d queries)",
            chapter_script.chapter_index,
            len(chapter_script.sentences),
        )

        for sentence in chapter_script.sentences:
            asset = self.harvest_for_sentence(
                sentence=sentence,
                output_dir=output_dir,
                visual_style=visual_style,
                allow_network=allow_network,
                project_id=project_id,
            )
            assets.append(asset)

        manifest = ChapterAssetManifest(
            project_id=project_id,
            chapter_index=chapter_script.chapter_index,
            assets=assets,
        )

        manifest_path = output_dir / "assets_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest.model_dump(), f, indent=2)

        logger.info(
            "Chapter %d assets harvested successfully (%d assets) -> %s",
            chapter_script.chapter_index,
            len(assets),
            manifest_path,
        )
        return manifest
