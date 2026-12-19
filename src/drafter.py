"""Narrative Drafter & Visual Query Generator using DeepSeek-V3.

Expands chapter narrative plans into structured sentence units with:
- Rich, documentary-grade prose
- Deterministic text normalization for TTS (num2words, regnal numbers, currency)
- Concrete visual search queries optimized for stock footage and historical assets
- Dynamic camera motion directions (zoom_in, zoom_out, pan_left_to_right, pan_right_to_left)
"""

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator

from src.config_loader import AppSettings, load_settings
from src.planner import ChapterPlan, ProjectPlan, get_deepseek_client
from src.text_normalizer import normalize_for_tts, split_into_sentences

logger = logging.getLogger(__name__)

MotionType = Literal["zoom_in", "zoom_out", "pan_left_to_right", "pan_right_to_left"]

VALID_MOTIONS: List[MotionType] = [
    "zoom_in",
    "zoom_out",
    "pan_left_to_right",
    "pan_right_to_left",
]

MOTION_NORMALIZATION_MAP = {
    "zoom": "zoom_in",
    "zoomin": "zoom_in",
    "zoom_in": "zoom_in",
    "zoomout": "zoom_out",
    "zoom_out": "zoom_out",
    "pan_left": "pan_right_to_left",
    "pan_right": "pan_left_to_right",
    "pan_l_to_r": "pan_left_to_right",
    "pan_r_to_l": "pan_right_to_left",
    "pan_left_to_right": "pan_left_to_right",
    "pan_right_to_left": "pan_right_to_left",
    "pan_left2right": "pan_left_to_right",
    "pan_right2left": "pan_right_to_left",
}


CHARACTER_SPEAKERS: Tuple[str, ...] = (
    "character",
    "character_weary",
    "character_shock",
    "character_radio",
)
VALID_SPEAKERS: Tuple[str, ...] = ("narrator", "radio", *CHARACTER_SPEAKERS)

_CHARACTER_ALIASES: Tuple[str, ...] = (
    *CHARACTER_SPEAKERS,
    "character_male",
    "character_tense",
    "engineer",
    "engineer_shock",
    "engineer_weary",
    "romanov",
    "witness",
    "recorder",
)


def is_character_speaker(speaker: Optional[str]) -> bool:
    """Returns True for any protagonist/field-engineer speaker register."""
    return (speaker or "").strip().lower() in _CHARACTER_ALIASES


def normalize_speaker(speaker: Optional[str]) -> str:
    """Normalizes a raw speaker role string into one of VALID_SPEAKERS."""
    role = (speaker or "narrator").strip().lower()
    if role in VALID_SPEAKERS:
        return role
    alias_map = {
        "character_male": "character",
        "engineer": "character",
        "romanov": "character",
        "witness": "character",
        "recorder": "character",
        "engineer_shock": "character_shock",
        "engineer_weary": "character_weary",
        "character_tense": "character_weary",
        "dispatcher": "radio",
        "dispatcher_female": "radio",
        "archivist": "radio",
        "station": "radio",
    }
    return alias_map.get(role, "narrator")


def normalize_motion_type(val: str, index: int = 0) -> MotionType:
    """Normalizes an arbitrary camera motion string to one of the 4 supported motions."""
    if not val:
        return VALID_MOTIONS[index % len(VALID_MOTIONS)]
    cleaned = val.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in MOTION_NORMALIZATION_MAP:
        return MOTION_NORMALIZATION_MAP[cleaned]
    # Fallback to cycling supported motions
    return VALID_MOTIONS[index % len(VALID_MOTIONS)]


def sanitize_visual_query(query: str) -> str:
    """Sanitizes visual search query, stripping quotes, punctuation, and filler words."""
    query = re.sub(r'["\'\.,!?;:]', "", query)
    query = re.sub(r"\s+", " ", query).strip().lower()
    return query


class ScriptSentence(BaseModel):
    """Data contract for an individual narrative beat sentence."""

    sentence_index: int = Field(..., description="0-based sequential sentence index")
    raw_text: str = Field(..., description="Original rich narrative sentence")
    spoken_text: str = Field(
        ..., description="Phonetically and numerically normalized spoken text"
    )
    visual_query: str = Field(
        default="", description="Optional visual plate/scene anchor query (grouped via scene_group)"
    )
    motion_type: MotionType = Field(
        default="zoom_in", description="Designated camera motion direction"
    )
    pause_after_seconds: float = Field(
        default=0.4, description="Silence pause after sentence in seconds"
    )
    speaker: str = Field(
        default="narrator",
        description=(
            "Speaker persona: narrator, radio, character, character_weary, "
            "character_shock, or character_radio"
        ),
    )
    visual_mode: Optional[str] = Field(
        default=None,
        description="Visual mode: atmospheric_plate, topo_map, instrument, or dossier",
    )
    scene_group: Optional[str] = Field(
        default=None,
        description="Identifier grouping consecutive sentences into one sustained visual scene (15-35s)",
    )
    visual_params: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional structured parameters for procedural evidence/instrument rendering",
    )

    @field_validator("sentence_index")
    @classmethod
    def validate_sentence_index(cls, v: int) -> int:
        if v < 0:
            raise ValueError("sentence_index must be >= 0")
        return v

    @field_validator("pause_after_seconds")
    @classmethod
    def validate_pause(cls, v: float) -> float:
        # Clamp pause between 0.1 and 2.0 seconds
        return max(0.1, min(2.0, float(v)))


class ChapterScript(BaseModel):
    """Data contract for a complete chapter script (Stage 2 output)."""

    chapter_index: int = Field(..., description="1-based index matching ChapterPlan")
    chapter_title: str = Field(..., description="Chapter title")
    sentences: List[ScriptSentence] = Field(..., description="List of script sentences")

    @field_validator("sentences")
    @classmethod
    def validate_sentences(cls, v: List[ScriptSentence]) -> List[ScriptSentence]:
        if not v:
            raise ValueError("ChapterScript must contain at least one sentence")
        return v


DRAFTER_SYSTEM_PROMPT = """You are a master historical documentary scriptwriter and visual director.
Your role is to expand chapter narrative beats into rich, immersive, documentary-grade narration.

Narrative & Visual Guidelines:
- High-register, engaging prose with varied documentary rhythm: mix short punchy lines (5-8 words) on action/tension, medium lines (9-13 words) for facts, and occasional flowing sentences (14-17 words) for landscape/atmosphere. Keep one clear thought per item (avoid >18-word multi-clause tangles, two sentences in one item, or modern conversational clichés).
- Craft self-contained sentences that build tension and physical realism.
- Assign each sentence a `speaker` role strictly from narrative context (never force lines into another role just to hit a quota):
  - "narrator": objective documentary investigator (default for all third-person description, physics, scene-setting, and analytical deduction)
  - "character": calm/dry first-person field engineer speech into the Legenda-404 tape recorder (routine measurements, wry understatement, sensory friction — NEVER robotic manual-reading like "I am now lowering the probe"; use natural spoken phrasing, self-corrections, and physical detail)
  - "character_weary": quiet, cold, sleep-deprived late-night cabin confession or exhausted muttering into the tape (strictly max 3-6 lines per chapter)
  - "character_shock": breathless alarm, sudden adrenaline, or sharp realization on physical spikes/discoveries (strictly max 2-4 lines per chapter; keep panic anchored in physical reality, never horror clichés; use short fragmented phrasing with 0.15-0.30s pauses)
  - "character_radio": protagonist speaking into the Angara-1 shortwave microphone during exchanges with Base Sever-4
  - "radio": incoming shortwave base dispatcher or archival transmission
- Direct cohesive visual scenes lasting 12-32 seconds by grouping 2-6 consecutive sentences under a shared `scene_group` slug and assigning `visual_mode` from:
  - "atmospheric_plate": environmental 35mm photography (landscape, exterior outpost, cabin interior)
  - "topo_map": Genstab topographic map with bearings/coordinates
  - "instrument": animated analog hardware ("barograph", "cassette_deck", "borehole_probe", "stopwatch", "radio_transceiver", "seismograph_n349")
  - "dossier": archival logbook/form/schematic
- You do NOT need a separate visual per sentence; keep `scene_group`, `visual_mode`, and `visual_params` consistent across all sentences in the same shot.
- Cold-Open Hook (`*_hook_*`, first 15-20s): split urgent opening lines into short 1-4 word atomic `character_shock` / `narrator` beats with `0.10-0.25s` pauses, distinct `chXX_hook_*` `scene_group`s, and `visual_params.fx_profile` (`"hook_impact"`, `"hook_splice"`, `"hook_glitch_out"`), ending on a silent `0.7s` `"hook_blackout"` beat and a `2.2s` `"hook_timecard"` beat before the chapter's main timeline.
- Provide:
  1. `motion_type`: cycle across 'zoom_in', 'pan_left_to_right', 'zoom_out', 'pan_right_to_left' per scene_group.
  2. `visual_params`: optional dict with `"subtype"` and `"atmosphere"` ("rain", "mist", "frost", "interior", "svema").
  3. `visual_query`: optional short English anchor phrase only when starting a new scene_group.
  4. `pause_after_seconds`: 0.3 to 0.7 seconds.

Strict Requirement:
Return ONLY a valid JSON object matching the requested schema. Do NOT include markdown code blocks, explanatory prose, or commentary.
"""

DRAFTER_USER_PROMPT_TEMPLATE = """Write the complete documentary narration script for Chapter {chapter_index}: "{chapter_title}".

Context & Constraints:
- Overall Visual Style Anchor: {visual_style_anchor}
- Visual Palette: {visual_palette}
- Voice Tone: {voice_tone}
- Core Tension: {core_tension}
- Target Word Count: ~{target_word_count} words
- Target Duration: ~{target_duration_seconds} seconds
- Narrative Beats to cover:
{narrative_beats}
{prior_context_block}

Return a JSON object with this exact structure:
{{
  "chapter_index": {chapter_index},
  "chapter_title": "{chapter_title}",
  "sentences": [
    {{
      "sentence_index": 0,
      "speaker": "narrator",
      "raw_text": "<rich narrative sentence>",
      "visual_mode": "atmospheric_plate",
      "scene_group": "ch01_opening_landscape",
      "visual_query": "<concrete 3-6 word English visual query>",
      "visual_params": {{"subtype": "", "atmosphere": "mist"}},
      "motion_type": "zoom_in",
      "pause_after_seconds": 0.4
    }}
  ]
}}
"""


def _clean_json_response(raw_text: str) -> str:
    """Strips markdown code fences and whitespace from LLM output."""
    raw_text = raw_text.strip()
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
        raw_text = re.sub(r"\s*```$", "", raw_text)
    return raw_text.strip()


def draft_mock_chapter_script(
    chapter: ChapterPlan,
    visual_style: Optional[str] = None,
) -> ChapterScript:
    """Generates synthetic chapter script sentences for testing and offline execution."""
    sentences: List[ScriptSentence] = []
    motions: List[MotionType] = ["zoom_in", "pan_left_to_right", "zoom_out", "pan_right_to_left"]
    palette_queries = chapter.visual_palette or ["historical scene", "archival texture"]
    modes = ["atmospheric_plate", "topo_map", "instrument", "dossier"]
    speakers = ["narrator", "character", "radio"]

    for idx, beat in enumerate(chapter.narrative_beats):
        raw_text = f"In {chapter.title}, {beat.rstrip('.')}."
        spoken = normalize_for_tts(raw_text)
        query = f"{palette_queries[idx % len(palette_queries)]} {chapter.title}".strip()
        motion = motions[idx % len(motions)]
        v_mode = modes[idx % len(modes)]
        v_params: Dict[str, Any] = {"atmosphere": "svema"}
        if v_mode == "instrument":
            v_params["subtype"] = "radio_transceiver" if idx % 2 == 0 else "barograph"
        elif v_mode == "dossier":
            v_params["subtype"] = "hatch"
        sentences.append(
            ScriptSentence(
                sentence_index=idx,
                raw_text=raw_text,
                spoken_text=spoken,
                visual_query=sanitize_visual_query(query),
                motion_type=motion,
                pause_after_seconds=0.4,
                speaker=speakers[idx % len(speakers)],
                visual_mode=v_mode,
                scene_group=f"ch{chapter.chapter_index:02d}_mock_grp_{idx // 2}",
                visual_params=v_params,
            )
        )

    # Ensure at least 2 sentences
    if len(sentences) < 2:
        sentences.append(
            ScriptSentence(
                sentence_index=len(sentences),
                raw_text=f"The story of {chapter.title} continues to echo through history.",
                spoken_text=f"The story of {chapter.title} continues to echo through history.",
                visual_query=f"{chapter.title} historical archive",
                motion_type="zoom_out",
                pause_after_seconds=0.5,
                speaker="narrator",
                visual_mode="atmospheric_plate",
                scene_group=f"ch{chapter.chapter_index:02d}_mock_grp_0",
                visual_params={"atmosphere": "svema"},
            )
        )

    return ChapterScript(
        chapter_index=chapter.chapter_index,
        chapter_title=chapter.title,
        sentences=sentences,
    )


def draft_chapter_script(
    chapter: ChapterPlan,
    visual_style: str,
    prior_summary: str = "",
    settings: Optional[AppSettings] = None,
    client: Optional[OpenAI] = None,
    prior_chapter_summary: Optional[str] = None,
    mock: bool = False,
) -> ChapterScript:
    """Drafts narration and visual queries for a single chapter.

    Args:
        chapter: The ChapterPlan containing narrative beats and targets.
        visual_style: Master visual style anchor string.
        prior_summary: Optional summary of prior chapters for narrative continuity.
        settings: Application settings.
        client: Pre-configured OpenAI/DeepSeek client.
        prior_chapter_summary: Alias for prior_summary.
        mock: If True, generates synthetic mock sentences without API calls.

    Returns:
        Validated ChapterScript with deterministic text normalization applied.
    """
    if prior_chapter_summary is not None:
        prior_summary = prior_chapter_summary
    if mock:
        return draft_mock_chapter_script(chapter=chapter, visual_style=visual_style)
    settings = settings or load_settings()

    beats_formatted = "\n".join(f"- {b}" for b in chapter.narrative_beats)
    prior_context_block = (
        f"- Prior Chapter Summary (for continuity):\n{prior_summary}"
        if prior_summary
        else ""
    )

    user_prompt = DRAFTER_USER_PROMPT_TEMPLATE.format(
        chapter_index=chapter.chapter_index,
        chapter_title=chapter.title,
        visual_style_anchor=visual_style,
        visual_palette=", ".join(chapter.visual_palette),
        voice_tone=chapter.voice_tone,
        core_tension=chapter.core_tension,
        target_word_count=chapter.target_word_count,
        target_duration_seconds=chapter.target_duration_seconds,
        narrative_beats=beats_formatted,
        prior_context_block=prior_context_block,
    )

    if client is None:
        client = get_deepseek_client(settings)

    logger.info(
        f"Calling DeepSeek API to draft Chapter {chapter.chapter_index}: '{chapter.title}'..."
    )

    response = client.chat.completions.create(
        model=settings.deepseek_model,
        messages=[
            {"role": "system", "content": DRAFTER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.7,
    )

    content = response.choices[0].message.content or ""
    cleaned_json = _clean_json_response(content)

    try:
        raw_dict = json.loads(cleaned_json)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to decode DeepSeek drafter JSON: {content}")
        raise ValueError(f"DeepSeek returned invalid JSON for drafter: {e}") from e

    raw_sentences = raw_dict.get("sentences", [])
    if not isinstance(raw_sentences, list) or len(raw_sentences) == 0:
        raise ValueError(f"Drafter output contains no sentences: {cleaned_json}")

    processed_sentences: List[ScriptSentence] = []
    for idx, item in enumerate(raw_sentences):
        if not isinstance(item, dict):
            continue

        raw_text = item.get("raw_text", "").strip()
        if not raw_text:
            continue

        # Deterministic phonetic and numerical normalization pass
        spoken_text = normalize_for_tts(raw_text)

        # Sanitize visual query
        visual_q = sanitize_visual_query(item.get("visual_query", ""))
        if not visual_q:
            # Fallback visual query from visual palette or chapter title
            visual_q = (
                sanitize_visual_query(chapter.visual_palette[0])
                if chapter.visual_palette
                else sanitize_visual_query(chapter.title)
            )

        # Normalize camera motion
        motion = normalize_motion_type(item.get("motion_type", ""), index=idx)

        # Pause after seconds
        pause = float(item.get("pause_after_seconds", settings.tts_pause_seconds))

        # Preserve speaker registers & visual direction fields from LLM output
        speaker = normalize_speaker(item.get("speaker", "narrator"))

        raw_mode = item.get("visual_mode")
        visual_mode = (
            str(raw_mode).strip().lower()
            if raw_mode and str(raw_mode).strip().lower() in ("atmospheric_plate", "topo_map", "instrument", "dossier")
            else None
        )
        scene_group = str(item.get("scene_group")).strip() if item.get("scene_group") else None
        raw_params = item.get("visual_params")
        visual_params = raw_params if isinstance(raw_params, dict) else None

        sentence_obj = ScriptSentence(
            sentence_index=len(processed_sentences),
            raw_text=raw_text,
            spoken_text=spoken_text,
            visual_query=visual_q,
            motion_type=motion,
            pause_after_seconds=pause,
            speaker=speaker,
            visual_mode=visual_mode,
            scene_group=scene_group,
            visual_params=visual_params,
        )
        processed_sentences.append(sentence_obj)

    if not processed_sentences:
        raise ValueError(
            f"No valid sentences could be extracted for Chapter {chapter.chapter_index}"
        )

    script = ChapterScript(
        chapter_index=chapter.chapter_index,
        chapter_title=chapter.title,
        sentences=processed_sentences,
    )

    logger.info(
        f"Drafted Chapter {script.chapter_index} with {len(script.sentences)} sentences."
    )
    return script


def draft_all_chapters(
    plan: ProjectPlan,
    settings: Optional[AppSettings] = None,
    client: Optional[OpenAI] = None,
) -> List[ChapterScript]:
    """Sequentially drafts all chapters in a ProjectPlan, carrying narrative context forward.

    Args:
        plan: The ProjectPlan object.
        settings: Application settings.
        client: Pre-configured OpenAI/DeepSeek client.

    Returns:
        List of ChapterScript objects in sequential order.
    """
    settings = settings or load_settings()
    scripts: List[ChapterScript] = []
    running_summaries: List[str] = []

    for chapter in plan.chapters:
        prior_context = " ".join(running_summaries[-2:]) if running_summaries else ""
        script = draft_chapter_script(
            chapter=chapter,
            visual_style=plan.visual_style_anchor,
            prior_summary=prior_context,
            settings=settings,
            client=client,
        )
        scripts.append(script)

        # Record brief chapter takeaway for context continuity
        first_sentence = script.sentences[0].raw_text if script.sentences else ""
        last_sentence = script.sentences[-1].raw_text if script.sentences else ""
        running_summaries.append(
            f"Chapter {chapter.chapter_index} ({chapter.title}): {first_sentence} ... {last_sentence}"
        )

    return scripts


def save_chapter_script(script: ChapterScript, output_path: Path | str) -> Path:
    """Saves ChapterScript to JSON file with indentation."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(script.model_dump_json(indent=2))
    logger.info(f"Saved chapter script to {path}")
    return path


def load_chapter_script(input_path: Path | str) -> ChapterScript:
    """Loads and validates ChapterScript from a JSON file."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Chapter script file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return ChapterScript.model_validate(data)
