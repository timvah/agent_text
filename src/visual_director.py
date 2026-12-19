"""Visual Director: Scene-Group Planning & Hybrid Evidence Desk Orchestrator.

Replaces chaotic 5-second stock-video cuts with sustained 15-45s documentary scenes:
1. Groups consecutive sentences into cohesive `VisualSceneBlock`s across 4 modes:
   - `atmospheric_plate`: Cohesive 1994 Soviet Svema 35mm plates with weather/film grading
   - `topo_map`: Animated Genstab-style topographic map (`evidence_renderer.render_topo_map`)
   - `instrument`: Animated analog instruments (`barograph`, `cassette_deck`, `borehole_probe`,
     `stopwatch`, `radio_transceiver`, `seismograph_n349`) synced to real audio/timestamps
   - `dossier`: Aged Soviet archival forms/schematics with progressive red-ink marks
2. Outputs standard `ChapterAssetManifest` enriched with `scene_group`, `visual_mode`,
   and `atmosphere` so `VideoEngine` renders continuous multi-sentence shots.
"""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import logging
import multiprocessing
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from src.asset_harvester import (
    AssetHarvester,
    ChapterAssetManifest,
    HarvestedAsset,
    normalize_image_to_16_9,
)
from src.config_loader import AppSettings, load_settings
from src.drafter import ChapterScript, ScriptSentence, is_character_speaker
from src.evidence_renderer import render_dossier, render_instrument, render_topo_map
from src.voice_engine import ChapterAudioManifest

logger = logging.getLogger(__name__)


class VisualSceneBlock(BaseModel):
    """A sustained multi-sentence visual scene (typically 15-45 seconds)."""

    scene_id: str = Field(..., description="Unique scene group ID within chapter")
    visual_mode: str = Field(..., description="atmospheric_plate | topo_map | instrument | dossier")
    subtype: str = Field(default="", description="Instrument type, plate key, or dossier schematic")
    atmosphere: str = Field(default="svema", description="Grading/overlay hint: mist, rain, night, frost, interior, svema")
    sentence_indices: List[int] = Field(default_factory=list)
    start_time: float = Field(default=0.0)
    duration: float = Field(default=10.0)
    params: Dict[str, Any] = Field(default_factory=dict)


def _derive_plate_key(query: str, text: str) -> Tuple[str, str]:
    """Derives biome-agnostic (plate_subtype, atmosphere) from visual_query and prose semantics."""
    q = (query or "").lower()
    txt = (text or "").lower()
    combined = f"{q} {txt}"

    # 1. Explicit curated wetland/outpost archetypes if matched
    if "romanov" in combined and any(k in combined for k in ("radio", "transceiver", "радио", "ангара")):
        return "romanov_radio_watch", "interior"
    if "romanov" in combined and any(k in combined for k in ("probe", "pipe", "borehole", "шурф", "зонд")):
        return "romanov_pit7_probe", "mist"
    if "romanov" in combined and any(k in combined for k in ("walk", "ski", "лыж", "болот", "bog", "forest")):
        return "romanov_bog_walk", "mist"
    if "romanov" in combined and any(k in combined for k in ("cabin", "desk", "interior", "bulb", "logbook", "chart")):
        return "romanov_cabin_interior", "interior"
    if any(k in combined for k in ("dawn", "sunrise", "frost", "rime", "завтра утром", "чугунный")):
        return "dawn_frost_bog", "frost"
    if any(k in combined for k in ("pipe", "асбоцементн", "шурф", "reeds", "камыш", "ripples", "подошвы", "болото вокруг")) and "регламент" not in txt:
        return "pit7_reeds", "mist"
    if any(k in combined for k in ("ноч", "night", "мгла", "heavy rain", "поспешил", "следам", "distant dark")) and "простирались" not in txt and "барак" not in txt:
        return "night_bog_return", "rain"
    if any(k in combined for k in ("wooden cabin", "сваях", "станци", "барак", "сухого бугра")):
        if any(k in combined for k in ("interior", "bulb", "stove", "агрегат", "потолком", "печи", "вахту")):
            return "cabin_interior", "interior"
        return "station_stilts", "mist"
    if any(k in combined for k in ("interior", "cabin", "bulb", "stove", "чайник", "потолком", "треск поленьев", "desk", "room")):
        return "cabin_interior", "interior"
    if any(k in combined for k in ("bog", "swamp", "peat", "wetland", "marsh", "топи", "болот", "торф")):
        return "bog_dusk", "rain"

    # 2. Biome-agnostic fallback for other story bibles (highways, taiga, archives, etc.)
    atmo = "svema"
    if any(k in combined for k in ("frost", "snow", "winter", "blizzard", "ice", "мороз", "снег")):
        atmo = "frost"
    elif any(k in combined for k in ("rain", "storm", "downpour", "дожд", "ливень")):
        atmo = "rain"
    elif any(k in combined for k in ("mist", "fog", "haze", "туман", "дымк")):
        atmo = "mist"
    elif any(k in combined for k in ("interior", "room", "corridor", "archive", "bunker", "кабинет", "комнат", "архив")):
        atmo = "interior"

    tokens = [w for w in re.findall(r"[a-z0-9]+", q) if len(w) > 2][:3]
    subtype = "_".join(tokens) if tokens else "atmospheric_scene"
    return subtype, atmo


def _infer_visual_from_text(sent: ScriptSentence) -> Tuple[str, str, str]:
    """Bilingual keyword inference for (visual_mode, subtype, atmosphere)."""
    q = (sent.visual_query or "").lower()
    txt = (sent.raw_text or "").lower()
    combined = f"{q} {txt}"

    # 1. Radio transceiver exchange (speaker tag or bilingual shortwave hardware cues)
    if sent.speaker in ("radio", "character_radio") or any(
        k in combined
        for k in (
            "ангара-1", "радиостанц", "тангент", "север-четыре", "север-4",
            "маяк-сорок", "radio transmitter", "radio speaker", "radio switch",
            "microphone tangent", "radio dispatcher", "shortwave", "transceiver", "3185",
            "radio", "ангара", "диспетчер", "эфир",
        )
    ):
        return "instrument", "radio_transceiver", "interior"

    # 2. Seismograph / strip chart recorder
    if any(
        k in combined
        for k in (
            "н-349", "самописец", "регистратор", "сейсмограф", "сейсмоприем",
            "seismogram", "seismograph", "galvanometer", "geophone", "спэ-1",
            "connecting wires", "chart recorder", "лент", "амплитуда", "сейсмо",
        )
    ):
        return "instrument", "seismograph_n349", "interior"

    # 3. Barograph / barometric drum
    if any(k in combined for k in ("барограф", "barograph", "часовым анкером", "clockwork mechanism", "давление пада")):
        return "instrument", "barograph", "interior"

    # 4. Cassette recorder / dictaphone
    if any(k in combined for k in ("cassette recorder", "легенда", "диктофон", "tape reels", "cassette deck", "магнитофон", "кассет", "контрольный осмотр")):
        return "instrument", "cassette_deck", "interior"

    # 5. Stopwatch / mechanical timing
    if any(
        k in combined
        for k in (
            "wristwatch", "stop watch", "stopwatch", "секундную стрелку",
            "отсчитала шестьдесят", "двести сорок секунд", "три минуты сорок пять",
            "периодичность ровно четыре", "chronometer", "часы", "секунд", "минут",
        )
    ):
        return "instrument", "stopwatch", "svema"

    # 6. Borehole probe & cable tension
    if any(
        k in combined
        for k in (
            "brass cylinder", "латунный цилиндр", "measuring wire",
            "глубина четыре", "кабель в пальцах", "taut wire",
            "analog gauge", "струйки бурой пены", "вибрировал с частотой",
            "опускаю латунн", "borehole probe", "термозонд", "кабель", "трос", "шурф", "глубин",
        )
    ):
        return "instrument", "borehole_probe", "mist"

    # 7. Topographic map & compass navigation
    if any(
        k in combined
        for k in (
            "topographical map", "topographic map", "military compass", "по компасу", "азимут",
            "координат", "шестьсот метров на восток", "сопоставлен", "bearing", "карт",
        )
    ) or ("квадрат" in txt and "жилым объектом" not in txt and "люк" not in txt):
        return "topo_map", "genshtab", "svema"

    # 8. Archival dossiers, schematics & logbooks
    if any(
        k in combined
        for k in (
            "trapdoor", "ревизионный люк", "поплавок", "depth meter",
            "technical documentation", "регламент требовал",
            "technical handbook", "метановом пузыре", "газовый карман",
            "fountain pen", "вахтенном журнале", "logbook", "dossier",
            "typewritten report", "official act", "archival form",
        )
    ) and "датчик" not in txt:
        schematic = "methane_vs_impact" if ("метан" in txt or "газов" in txt) else "hatch"
        return "dossier", schematic, "interior"

    plate_subtype, atmo = _derive_plate_key(sent.visual_query, sent.raw_text)
    return "atmospheric_plate", plate_subtype, atmo


def _classify_sentence_visual(sent: ScriptSentence) -> Tuple[str, str, str]:
    """Determines (visual_mode, subtype, atmosphere) with schema-first priority and bilingual fallback."""
    if sent.visual_mode:
        mode = sent.visual_mode.strip().lower()
        params = sent.visual_params or {}
        subtype = str(params.get("subtype", "")).strip()
        atmo = str(params.get("atmosphere", "")).strip()

        if not subtype:
            if mode == "atmospheric_plate":
                subtype, inferred_atmo = _derive_plate_key(sent.visual_query, sent.raw_text)
                if not atmo:
                    atmo = inferred_atmo
            elif mode == "topo_map":
                subtype = "genshtab"
            elif mode == "dossier":
                inf_mode, inf_sub, inf_atmo = _infer_visual_from_text(sent)
                subtype = inf_sub if inf_mode == "dossier" else (
                    "methane_vs_impact" if ("метан" in (sent.raw_text or "").lower() or "газов" in (sent.raw_text or "").lower()) else "hatch"
                )
                if not atmo:
                    atmo = inf_atmo
            elif mode == "instrument":
                inf_mode, inf_sub, inf_atmo = _infer_visual_from_text(sent)
                subtype = inf_sub if inf_mode == "instrument" else "barograph"
                if not atmo:
                    atmo = inf_atmo

        return mode, subtype, (atmo or "svema")

    return _infer_visual_from_text(sent)


def _split_long_group(
    grp: Dict[str, Any],
    timings: Dict[int, Tuple[float, float]],
    max_scene_duration: float,
) -> List[Dict[str, Any]]:
    """Splits groups exceeding max_scene_duration into multi-angle sub-blocks on sentence bounds."""
    s_list: List[ScriptSentence] = grp["sentences"]
    total_dur = sum(timings[s.sentence_index][1] for s in s_list)
    if total_dur <= max_scene_duration or len(s_list) <= 1:
        return [grp]

    chunks: List[List[ScriptSentence]] = []
    cur: List[ScriptSentence] = []
    cur_dur = 0.0
    for s in s_list:
        sdur = timings[s.sentence_index][1]
        if cur and (cur_dur + sdur) > max_scene_duration:
            chunks.append(cur)
            cur = [s]
            cur_dur = sdur
        else:
            cur.append(s)
            cur_dur += sdur
    if cur:
        chunks.append(cur)

    # If the tail split is a tiny <7s fragment, balance with the prior chunk when feasible
    if len(chunks) >= 2:
        last_dur = sum(timings[s.sentence_index][1] for s in chunks[-1])
        if last_dur < 7.0 and len(chunks[-2]) >= 2:
            moved = chunks[-2].pop()
            chunks[-1].insert(0, moved)

    radio_angles = ["wide_desk", "closeup_radio", "closeup_scope"]
    out: List[Dict[str, Any]] = []
    for idx, ch_sents in enumerate(chunks):
        sub_grp = {
            "key": f"{grp['key']}_p{idx}",
            "mode": grp["mode"],
            "subtype": grp["subtype"],
            "atmo": grp["atmo"],
            "sentences": ch_sents,
            "split_index": idx,
        }
        if grp["mode"] == "instrument" and grp["subtype"] == "radio_transceiver":
            sub_grp["camera_angle"] = radio_angles[idx % len(radio_angles)]
        out.append(sub_grp)
    return out


def build_scene_plan(
    chapter_script: ChapterScript,
    audio_manifest: Optional[ChapterAudioManifest] = None,
    max_scene_duration: float = 32.0,
) -> List[VisualSceneBlock]:
    """Groups chapter sentences into sustained VisualSceneBlocks capped at max_scene_duration."""
    clips_by_idx = (
        {c.sentence_index: c for c in audio_manifest.clips}
        if audio_manifest
        else {}
    )

    # Compute exact sentence timings
    timings: Dict[int, Tuple[float, float]] = {}
    cur_t = 0.0
    for sent in chapter_script.sentences:
        clip = clips_by_idx.get(sent.sentence_index)
        if clip:
            dur = clip.duration_seconds + clip.pause_after_seconds
        else:
            dur = max(2.0, len(sent.spoken_text.split()) * 0.42 + sent.pause_after_seconds)
        timings[sent.sentence_index] = (cur_t, dur)
        cur_t += dur

    # Initial grouping by consecutive matching (scene_group or mode+subtype)
    raw_groups: List[Dict[str, Any]] = []
    for sent in chapter_script.sentences:
        mode, subtype, atmo = _classify_sentence_visual(sent)
        explicit_group = sent.scene_group
        group_key = explicit_group or f"{mode}:{subtype}"

        # Keep dialogue exchanges & continuous seismograph monitoring unified before multi-angle split
        if raw_groups and not explicit_group:
            prev = raw_groups[-1]
            if prev["subtype"] == "radio_transceiver" and (
                sent.speaker == "radio"
                or is_character_speaker(sent.speaker)
                or "тангент" in sent.raw_text.lower()
                or "динамик" in sent.raw_text.lower()
            ):
                group_key = prev["key"]
            elif prev["subtype"] == "seismograph_n349" and (
                "минуты" in sent.raw_text.lower() or "тишина" in sent.raw_text.lower() or "внимание" in sent.raw_text.lower() or "датчик" in sent.raw_text.lower()
            ):
                group_key = prev["key"]

        if raw_groups and raw_groups[-1]["key"] == group_key:
            raw_groups[-1]["sentences"].append(sent)
        else:
            raw_groups.append({
                "key": group_key,
                "mode": mode,
                "subtype": subtype,
                "atmo": atmo,
                "sentences": [sent],
            })

    # Smooth out tiny <10s atmospheric orphan groups by merging into adjacent atmospheric scene
    # (never merge explicit *_hook_* cold-open shots or differing explicit subtypes)
    smoothed: List[Dict[str, Any]] = []
    for grp in raw_groups:
        s_indices = [s.sentence_index for s in grp["sentences"]]
        dur = sum(timings[idx][1] for idx in s_indices)
        is_hook = "_hook_" in str(grp["key"]) or (
            smoothed and "_hook_" in str(smoothed[-1]["key"])
        )
        same_subtype = bool(smoothed and grp["subtype"] == smoothed[-1]["subtype"])
        if (
            smoothed
            and dur < 10.0
            and not is_hook
            and same_subtype
            and grp["mode"] == "atmospheric_plate"
            and smoothed[-1]["mode"] == "atmospheric_plate"
        ):
            smoothed[-1]["sentences"].extend(grp["sentences"])
        else:
            smoothed.append(grp)

    # Enforce max_scene_duration <= 32s via multi-angle splits
    split_groups: List[Dict[str, Any]] = []
    for grp in smoothed:
        split_groups.extend(_split_long_group(grp, timings, max_scene_duration=max_scene_duration))

    # Break up long consecutive identical-instrument runs (> 28s total) with atmospheric cutaways
    balanced_groups: List[Dict[str, Any]] = []
    consec_inst_dur = 0.0
    consec_inst_subtype: Optional[str] = None
    consec_inst_count = 0
    for grp in split_groups:
        s_indices = [s.sentence_index for s in grp["sentences"]]
        grp_dur = sum(timings[idx][1] for idx in s_indices)
        is_hook_grp = "_hook_" in str(grp["key"])
        if grp["mode"] == "instrument" and grp["subtype"] == consec_inst_subtype and not is_hook_grp:
            consec_inst_dur += grp_dur
            consec_inst_count += 1
            if consec_inst_dur >= 50.0 and consec_inst_count % 2 == 0:
                cutaway_sub = "romanov_radio_watch" if grp["subtype"] == "radio_transceiver" else "romanov_cabin_interior"
                grp = dict(grp)
                grp["mode"] = "atmospheric_plate"
                grp["subtype"] = cutaway_sub
                grp["atmo"] = "interior"
        else:
            if grp["mode"] == "instrument" and not is_hook_grp:
                consec_inst_subtype = grp["subtype"]
                consec_inst_dur = grp_dur
                consec_inst_count = 0
            else:
                consec_inst_subtype = None
                consec_inst_dur = 0.0
                consec_inst_count = 0
        balanced_groups.append(grp)

    # Convert to VisualSceneBlocks with rich, context-aware parameters
    blocks: List[VisualSceneBlock] = []
    seen_subtypes = set()
    radio_angle_counter = 0
    radio_angles = ["wide_desk", "closeup_radio", "closeup_scope"]
    for b_idx, grp in enumerate(balanced_groups):
        s_list: List[ScriptSentence] = grp["sentences"]
        s_indices = [s.sentence_index for s in s_list]
        start_t = timings[s_indices[0]][0]
        total_dur = sum(timings[idx][1] for idx in s_indices)
        scene_id = f"ch{chapter_script.chapter_index:02d}_sc{b_idx:02d}_{grp['subtype'] or grp['mode']}"

        params: Dict[str, Any] = {}
        for s in s_list:
            if s.visual_params:
                for k, v in s.visual_params.items():
                    # Do not let later merged sentences overwrite the primary block subtype
                    if k == "subtype" and "subtype" in params:
                        continue
                    params[k] = v
        if grp["subtype"]:
            params["subtype"] = grp["subtype"]

        # Propagate or infer hook fx_profile for *_hook_* cold-open shots
        if "_hook_" in str(grp["key"]) and "fx_profile" not in params:
            key_l = str(grp["key"]).lower()
            sub_l = str(grp["subtype"] or "").lower()
            if "blackout" in key_l or "blackout" in sub_l:
                params["fx_profile"] = "hook_blackout"
            elif "timecard" in key_l or "timecard" in sub_l:
                params["fx_profile"] = "hook_timecard"
            elif b_idx == 0 or "probe" in key_l:
                params["fx_profile"] = "hook_impact"
            elif "dusk" in key_l or "glitch" in key_l or "warning" in key_l:
                params["fx_profile"] = "hook_glitch_out"
            else:
                params["fx_profile"] = "hook_splice"

        if "camera_angle" in grp:
            params.setdefault("camera_angle", grp["camera_angle"])
        elif grp["mode"] == "instrument" and grp["subtype"] == "radio_transceiver":
            params.setdefault("camera_angle", radio_angles[radio_angle_counter % len(radio_angles)])
            radio_angle_counter += 1
        if "split_index" in grp:
            params.setdefault("plate_variant", grp["split_index"])

        speaker_spans = []
        for s in s_list:
            st0, sdur = timings[s.sentence_index]
            speaker_spans.append((round(st0 - start_t, 3), round(st0 - start_t + sdur, 3), s.speaker))
        params["speaker_spans"] = speaker_spans

        # Dynamic dossier defaults if dossier
        if grp["mode"] == "dossier":
            if grp["subtype"] == "methane_vs_impact":
                params.setdefault("title", "ЗАПИСЬ ГИДРОЛОГА • АНАЛИЗ ГИПОТЕЗЫ")
                params.setdefault("subtitle", "ШУРФ №7 • ПРОВЕРКА ГАЗОВОЙ ВЕРСИИ")
                params.setdefault("schematic", "methane_vs_impact")
                params.setdefault("stamp", "ВЕРСИЯ ОТКЛОНЕНА")
                params.setdefault("lines", [
                    "1. ГИПОТЕЗА: ПРОРЫВ БОЛОТНОГО МЕТАНА ЧЕРЕЗ ПОРИСТЫЙ ТОРФ",
                    "2. ФИЗИКА: ГАЗОВЫЙ КАРМАН СТРАВЛИВАЕТ ДАВЛЕНИЕ НЕПРЕРЫВНО",
                    "3. НАБЛЮДЕНИЕ: СТРОГИЙ ИНТЕРВАЛ 240 СЕК (ПОГРЕШНОСТЬ < 1 С)",
                    "4. ВЫВОД: ПРОЦЕСС НОСИТ МЕХАНИЧЕСКИЙ, НЕ ГАЗОВЫЙ ХАРАКТЕР",
                ])
                params.setdefault("highlight_line", 3)
            else:
                params.setdefault("schematic", grp["subtype"] or "hatch")

        # Dynamic seismograph spike timing synced to sentence with spike keywords
        if grp["mode"] == "instrument" and grp["subtype"] == "seismograph_n349":
            spike_frac = 0.65
            for s in s_list:
                if any(w in s.raw_text.lower() for w in ("взметнул", "щелчк", "двести сорок", "зашкалива", "spike", "impulse")):
                    st0, _ = timings[s.sentence_index]
                    spike_frac = max(0.25, min(0.74, (st0 - start_t) / max(1.0, total_dur)))
                    break
            params.setdefault("spike_frac", round(spike_frac, 3))

        # Dynamic stopwatch 240s climax timing synced to narration
        if grp["mode"] == "instrument" and grp["subtype"] == "stopwatch":
            pulse_frac = 0.52
            for s in s_list:
                if any(w in s.raw_text.lower() for w in ("двести сорок", "240", "повторил", "щелч", "удар")):
                    st0, _ = timings[s.sentence_index]
                    pulse_frac = max(0.30, min(0.75, (st0 - start_t) / max(1.0, total_dur)))
                    break
            params.setdefault("pulse_frac", round(pulse_frac, 3))

        # Keep borehole probe at resting depth on subsequent re-cuts (don't re-drop from surface)
        if grp["mode"] == "instrument" and grp["subtype"] == "borehole_probe":
            if "borehole_probe" in seen_subtypes or "stopwatch" in seen_subtypes:
                params.setdefault("start_depth", 4.70)

        # Route topo_map dynamically when narration points west toward Duker V-3
        if grp["mode"] == "topo_map":
            combined_txt = " ".join(s.raw_text.lower() for s in s_list)
            if any(k in combined_txt for k in ("в-3", "дюкер", "запад", "west")):
                params.setdefault("route_to_idx", 2)
                params.setdefault("bearing_deg", 260.0)
                params.setdefault("route_label", "АЗИМУТ 260° • ДИСТАНЦИЯ 1.4 КМ")
                params.setdefault("legend_route", "● СБРОСНОЙ ДЮКЕР В-3 / АЗИМУТ 260°")

        seen_subtypes.add(grp["subtype"])
        blocks.append(
            VisualSceneBlock(
                scene_id=scene_id,
                visual_mode=grp["mode"],
                subtype=grp["subtype"],
                atmosphere=grp["atmo"],
                sentence_indices=s_indices,
                start_time=round(start_t, 3),
                duration=round(total_dur, 3),
                params=params,
            )
        )

    return blocks


def _ensure_derived_frost_plate(plates_dir: Path, dst_path: Path) -> Optional[Path]:
    """Creates an austere frosted-morning variant from bog_dusk plate if needed."""
    import numpy as np
    from PIL import Image, ImageFilter

    src = plates_dir / "plate_01_bog_dusk.jpg"
    if not src.exists():
        return None
    with Image.open(src) as im:
        im = im.convert("RGB")
        # Crop slightly zoomed right-horizon region for distinct framing
        w, h = im.size
        crop = im.crop((int(w * 0.14), int(h * 0.08), w, int(h * 0.94))).resize((1920, 1080), Image.Resampling.LANCZOS)
        arr = np.asarray(crop, dtype=np.float32)
        # Cold rime-frost desaturation & silver highlight lift
        gray = np.mean(arr, axis=2, keepdims=True)
        arr = arr * 0.32 + gray * 0.68
        arr[..., 0] = np.clip(arr[..., 0] * 0.94 + 8.0, 0, 255)
        arr[..., 1] = np.clip(arr[..., 1] * 0.98 + 12.0, 0, 255)
        arr[..., 2] = np.clip(arr[..., 2] * 1.06 + 18.0, 0, 255)
        out = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        # Subtle horizon mist band
        mist = Image.new("RGB", (1920, 1080), (185, 194, 200))
        mask_arr = np.zeros((1080, 1920), dtype=np.float32)
        yy = np.linspace(0, 1, 1080, dtype=np.float32)[:, None]
        mask_arr[:] = np.exp(-((yy - 0.44) * 7.0) ** 2) * 72.0
        mask = Image.fromarray(mask_arr.astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(12))
        out = Image.composite(mist, out, mask)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        out.save(str(dst_path), "JPEG", quality=95)
    return dst_path


EVIDENCE_CACHE_VERSION = "v6_photoreal_fast"


def _render_evidence_worker(
    args: Tuple[str, str, Path, float, Dict[str, Any], int, Optional[Path], float, Optional[Path]]
) -> Path:
    """Top-level picklable worker rendering a single evidence/instrument scene MP4."""
    visual_mode, subtype, vid_path, duration, render_params, target_fps, audio_file, start_time, mech_cache_dst = args
    if visual_mode == "topo_map":
        render_topo_map(vid_path, duration=duration, params=render_params, fps=target_fps)
    elif visual_mode == "instrument":
        render_instrument(
            vid_path,
            instrument_type=subtype,
            duration=duration,
            params=render_params,
            fps=target_fps,
            audio_path=audio_file,
            audio_start=start_time,
        )
    else:
        render_dossier(vid_path, duration=duration, params=render_params, fps=target_fps)
    if mech_cache_dst is not None and vid_path.exists():
        mech_cache_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(vid_path, mech_cache_dst)
    return vid_path


def _render_hook_card_image(
    dest_path: Path,
    fx_profile: str,
    params: Optional[Dict[str, Any]] = None,
) -> Path:
    """Renders a 1920x1080 pure #000000 blackout frame or 1994 Soviet OSD timecard."""
    from PIL import Image, ImageDraw, ImageFont

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1920, 1080), (0, 0, 0))

    if fx_profile == "hook_timecard":
        draw = ImageDraw.Draw(img)
        p = params or {}
        headline = str(p.get("timecard_text", "24 ОКТЯБРЯ 1994  •  ЗА 4 ЧАСА ДО ЭТОГО"))
        subline = str(p.get("timecard_sub", "ПОСТ ГИДРОЛОГИЧЕСКОГО КОНТРОЛЯ №42  •  ШУРФ №7"))

        win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        font_paths = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            str(win_fonts / "consolab.ttf"),
            str(win_fonts / "courbd.ttf"),
            str(win_fonts / "arialbd.ttf"),
        ]
        font_main = None
        font_sub = None
        for fp in font_paths:
            if Path(fp).exists():
                font_main = ImageFont.truetype(fp, 44)
                font_sub = ImageFont.truetype(fp, 24)
                break
        if font_main is None:
            font_main = ImageFont.load_default()
            font_sub = ImageFont.load_default()

        # Subtle camcorder/OSD corner brackets
        bracket_c = (150, 160, 148)
        m = 120
        bl = 42
        for x0, y0, dx, dy in [
            (m, m, 1, 1),
            (1920 - m, m, -1, 1),
            (m, 1080 - m, 1, -1),
            (1920 - m, 1080 - m, -1, -1),
        ]:
            draw.line([(x0, y0), (x0 + dx * bl, y0)], fill=bracket_c, width=2)
            draw.line([(x0, y0), (x0, y0 + dy * bl)], fill=bracket_c, width=2)

        bbox = draw.textbbox((0, 0), headline, font=font_main)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((1920 - tw) // 2, 480 - th // 2), headline, fill=(228, 232, 220), font=font_main)

        sbbox = draw.textbbox((0, 0), subline, font=font_sub)
        sw, sh = sbbox[2] - sbbox[0], sbbox[3] - sbbox[1]
        draw.text(((1920 - sw) // 2, 565 - sh // 2), subline, fill=(148, 162, 145), font=font_sub)

    img.save(str(dest_path), format="PNG")
    return dest_path


class VisualDirector:
    """Orchestrates Hybrid Evidence Desk + Svema 1994 Atmospheric Plate resolution."""

    def __init__(self, settings: Optional[AppSettings] = None):
        self.settings = settings or load_settings()
        self.harvester = AssetHarvester(settings=self.settings)

    def _resolve_atmospheric_plate(
        self,
        project_id: str,
        block: VisualSceneBlock,
        plates_out_dir: Path,
        visual_style: str = "",
        allow_network: bool = True,
        rep_query: str = "",
    ) -> Tuple[Path, str]:
        """Finds curated project plate variant (rotating across 3-4 plates) or generates native 1080p FLUX plate."""
        import shutil

        plates_dir = self.settings.output_dir / project_id / "asset_bank" / "plates"
        plates_dir.mkdir(parents=True, exist_ok=True)

        subtype = block.subtype or "bog_dusk"
        candidates = sorted(plates_dir.glob(f"*{subtype}*.jpg")) + sorted(plates_dir.glob(f"*{subtype}*.png"))

        # Prefer generating an authentic plate via FLUX.1 (if allowed) before offline frost cloning
        if not candidates and not (allow_network and self.settings.ai_image_provider == "flux"):
            if subtype == "dawn_frost_bog":
                derived = _ensure_derived_frost_plate(plates_dir, plates_dir / "plate_06_dawn_frost_bog.jpg")
                if derived:
                    candidates = [derived]

        if not candidates and not allow_network:
            all_plates = sorted(list(plates_dir.glob("*.jpg")) + list(plates_dir.glob("*.png")))
            if all_plates:
                candidates = all_plates

        if candidates:
            variant_idx = int(block.params.get("plate_variant", 0)) % len(candidates)
            chosen = candidates[variant_idx]
            dest = plates_out_dir / f"{block.scene_id}.jpg"
            normalize_image_to_16_9(chosen, dest)
            # Propagate plate_meta sidecar so VideoEngine Living Stills uses water/mist/lamp masks
            meta_src = chosen.with_suffix(".plate_meta.json")
            if meta_src.exists():
                shutil.copyfile(meta_src, dest.with_suffix(".plate_meta.json"))
            return dest, "atmospheric_plate"

        # Generate native 1920x1088 FLUX.1 plate (or procedural archival fallback)
        query_str = rep_query or f"{subtype.replace('_', ' ')} desolate wilderness 1994 no people"
        rep_sentence = ScriptSentence(
            sentence_index=block.sentence_indices[0],
            raw_text="",
            spoken_text="",
            visual_query=query_str,
        )
        harvested = self.harvester.harvest_for_sentence(
            sentence=rep_sentence,
            output_dir=plates_out_dir,
            visual_style=visual_style or "1994 Soviet Svema 35mm film desaturated cold slate",
            allow_network=allow_network,
            project_id=project_id,
        )
        return Path(harvested.asset_path), harvested.source

    def produce_chapter_visuals(
        self,
        project_id: str,
        chapter_script: ChapterScript,
        output_dir: Path,
        audio_manifest: Optional[ChapterAudioManifest] = None,
        visual_style: str = "",
        allow_network: bool = True,
    ) -> ChapterAssetManifest:
        """Plans sustained visual scenes and generates Evidence Desk + Plate assets."""
        output_dir.mkdir(parents=True, exist_ok=True)
        scenes_dir = output_dir / "scenes"
        scenes_dir.mkdir(parents=True, exist_ok=True)

        blocks = build_scene_plan(chapter_script, audio_manifest=audio_manifest)
        # Always drive reactive instruments/meters from the pure voice stem (audio_mastered.wav),
        # never the ambient/Foley-mixed track so meters don't jump to background rain or footsteps.
        audio_file = Path(audio_manifest.audio_file) if audio_manifest and audio_manifest.audio_file else None
        if audio_file:
            stem_speech = audio_file.parent / "stems" / "stem_speech.wav"
            clean_master = audio_file.with_name("audio_mastered.wav")
            if clean_master.exists():
                audio_file = clean_master
            elif stem_speech.exists():
                audio_file = stem_speech

        logger.info(
            "VisualDirector planned %d sustained scenes for Chapter %d (%d sentences).",
            len(blocks),
            chapter_script.chapter_index,
            len(chapter_script.sentences),
        )

        # Save scene plan alongside manifest for transparency & debugging
        scene_plan_path = output_dir / "scene_plan.json"
        with open(scene_plan_path, "w", encoding="utf-8") as f:
            json.dump([b.model_dump() for b in blocks], f, indent=2, ensure_ascii=False)

        assets_by_idx: Dict[int, HarvestedAsset] = {}
        sents_by_idx = {s.sentence_index: s for s in chapter_script.sentences}

        target_fps = self.settings.default_fps
        mech_cache_dir = self.settings.cache_dir / "mechanical_loops"
        evidence_jobs: List[Tuple[str, str, Path, float, Dict[str, Any], int, Optional[Path], float, Optional[Path]]] = []
        block_outputs: List[Tuple[VisualSceneBlock, str, str, str]] = []

        for block in blocks:
            render_params = {**block.params, "project_id": project_id}
            fx_profile = block.params.get("fx_profile")
            if fx_profile in ("hook_blackout", "hook_timecard"):
                card_path = _render_hook_card_image(
                    scenes_dir / f"{block.scene_id}.png",
                    fx_profile=fx_profile,
                    params=block.params,
                )
                block_outputs.append((block, str(card_path), "image", "procedural"))
            elif block.visual_mode in ("topo_map", "instrument", "dossier"):
                vid_path = scenes_dir / f"{block.scene_id}.mp4"
                subtype = block.subtype or "barograph"
                mech_cache_dst: Optional[Path] = None
                cached_hit = False
                if block.visual_mode in ("topo_map", "dossier") or (
                    block.visual_mode == "instrument"
                    and subtype in ("barograph", "cassette_deck", "borehole_probe", "stopwatch", "seismograph_n349")
                ):
                    cache_tag = subtype if block.visual_mode == "instrument" else block.visual_mode
                    mech_key = hashlib.sha256(
                        f"{EVIDENCE_CACHE_VERSION}|{block.visual_mode}|{subtype}|{round(block.duration, 2)}|{target_fps}|{json.dumps(render_params, sort_keys=True)}".encode("utf-8")
                    ).hexdigest()[:14]
                    cached_mech = mech_cache_dir / f"{cache_tag}_{mech_key}.mp4"
                    if cached_mech.exists() and cached_mech.stat().st_size > 4096:
                        shutil.copy2(cached_mech, vid_path)
                        cached_hit = True
                    else:
                        mech_cache_dst = cached_mech

                if not cached_hit:
                    evidence_jobs.append(
                        (
                            block.visual_mode,
                            subtype,
                            vid_path,
                            block.duration,
                            render_params,
                            target_fps,
                            audio_file,
                            block.start_time,
                            mech_cache_dst,
                        )
                    )
                block_outputs.append((block, str(vid_path), "video", "evidence_desk"))
            else:
                rep_q = sents_by_idx[block.sentence_indices[0]].visual_query
                plate_path, source = self._resolve_atmospheric_plate(
                    project_id=project_id,
                    block=block,
                    plates_out_dir=scenes_dir,
                    visual_style=visual_style,
                    allow_network=allow_network,
                    rep_query=rep_q,
                )
                block_outputs.append((block, str(plate_path), "image", source))

        if len(evidence_jobs) > 1:
            workers = min(4, max(2, (os.cpu_count() or 4) // 2), len(evidence_jobs))
            logger.info("Rendering %d evidence/instrument scenes across %d parallel workers...", len(evidence_jobs), workers)
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                list(pool.map(_render_evidence_worker, evidence_jobs))
        elif len(evidence_jobs) == 1:
            _render_evidence_worker(evidence_jobs[0])

        for block, asset_path_str, asset_type, source in block_outputs:

            for s_idx in block.sentence_indices:
                sent = sents_by_idx[s_idx]
                assets_by_idx[s_idx] = HarvestedAsset(
                    sentence_index=s_idx,
                    query=sent.visual_query,
                    asset_path=asset_path_str,
                    asset_type=asset_type,
                    source=source,  # type: ignore[arg-type]
                    width=1920,
                    height=1080,
                    duration_seconds=block.duration if asset_type == "video" else None,
                    scene_group=block.scene_id,
                    visual_mode=block.visual_mode,
                    atmosphere=block.atmosphere,
                    fx_profile=block.params.get("fx_profile"),
                )

        ordered_assets = [assets_by_idx[s.sentence_index] for s in chapter_script.sentences]
        manifest = ChapterAssetManifest(
            project_id=project_id,
            chapter_index=chapter_script.chapter_index,
            assets=ordered_assets,
        )

        manifest_path = output_dir / "assets_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest.model_dump(), f, indent=2, ensure_ascii=False)

        logger.info("Chapter %d Hybrid Visuals ready (%d scenes -> %d sentences) -> %s",
                    chapter_script.chapter_index, len(blocks), len(ordered_assets), manifest_path)
        return manifest
