# Production & Pipeline Plan: Mologa Wetlands 1994 (60-Minute Engine)

This plan captures the next high-leverage improvements based on Chapter 1 audio, pacing, visual, and render-speed diagnostics.

---

## Phase 1: 2010s YouTube Mystery Cold-Open Hook (`0:00 – 0:20`)
* **Fast-cut cliffhanger structure (`1.5–2.5s` per shot):**
  * Exempt `*_hook_*` `scene_group`s from the `< 10s` merge in [`src/visual_director.py`](src/visual_director.py) (`build_scene_plan`) so shots snap rapidly (`probe` → `seismograph spike` → `topo map` → `Romanov in dark cabin` → **hard cut to black**).
  * Escalate *in media res* using `character_shock` (*"Слышишь?! Это не вода — там внизу что-то работает!"*) into a tight 3-beat mystery build, ending on a hard **cliffhanger cut to black (`0.6s` dead silence)** before rewinding to *"За четыре часа до этого..."*.
* **2010s YouTube Special Effects (hook-only FFmpeg filter pass in [`src/video_engine.py`](src/video_engine.py)):**
  * **Impact camera punch / micro-shake** (`crop`/scale jitter for 6–8 frames) on the opening beat and cliffhanger hit.
  * **Film-flash / VHS static transition frames** (2–3 frame exposure flash / noise burst on hook cuts) + brief chromatic split / heavy vignette pulse.
* **Synced Hook Audio & SFX (`0:00` stingers in [`src/sound_library.py`](src/sound_library.py)):**
  * Bypass `tts_tempo` (`0.93x`) on hook lines (`1.0x` urgent pacing) with `0.15–0.25s` tight gaps.
  * Trigger `subterranean/hydro_impact_sub_pulse.wav` at `0.0s`, layer `radio_fx/radio_squelch_burst.wav` / `foley/geiger_click_cluster.wav` on the rapid cuts, and hard-mute ambient/SFX for the `0.6s` blackout cliffhanger.

---

## Phase 2: Character Emotional Range (`character_shock`)
* **Add an expressive Vysotsky reference:**
  Promote one of the validated shock/urgent takes (e.g. `vysotsky_orig_ref_B.mp3`) into `config/voices/engineer_shock.wav` + `config/voices/engineer_shock.txt`.
* **Wire `character_shock` into the triad:**
  * Map `"character_shock"` → `"engineer_shock"` in [`src/voice_engine.py`](src/voice_engine.py) (`resolve_speaker_voice`).
  * Route `"character_shock"` through `apply_cassette_tape_filter` in [`src/sound_library.py`](src/sound_library.py) (`AcousticFilterEngine.apply_speaker_filter`).
  * Allow `"character_shock"` in [`src/drafter.py`](src/drafter.py) (`draft_chapter_script` and `DRAFTER_SYSTEM_PROMPT`) strictly for high-stress/panic beats (e.g. `#0` hook, *"Что за чертовщина!"*, *"Амплитуда зашкаливает!"*), keeping routine logs on calm `engineer.wav`.

---

## Phase 3: Clip-Level TTS Caching & Render Speedups
* **Content-hashed clip reuse in [`src/voice_engine.py`](src/voice_engine.py) (`VoiceEngine.synthesize_chapter`):**
  Hash `(spoken_text, speaker, ref_audio_mtime, tts_tempo)` per clip into a sidecar/cache key. Editing 4 hook lines or 3 `character_shock` lines will only re-synthesize those 7 clips instead of all 90 (`~1 min` instead of `12 min`).
* **Faster CPU `libx264` encoding in [`src/video_engine.py`](src/video_engine.py):**
  Switch intermediate segment renders and `.ass` subtitle burn-in from `-preset fast` to `-preset veryfast` (~35–40% faster CPU encoding, saving `~2–3 min` per chapter with negligible difference under 1994 Svema film grain).
* **Keep `use_whisper: false` & `burn_subtitles: true`:**
  Already configured in [`config/settings.yaml`](config/settings.yaml) (Stage 5 runs in `< 1s`).

---

## Phase 4: Visual Variety & Asset Bank Expansion (Chapters 2–8)
* **Break up long instrument runs automatically in [`src/visual_director.py`](src/visual_director.py) (`build_scene_plan`):**
  Never hold the same `instrument` subtype (`radio_transceiver`, `seismograph_n349`) for 55–93s straight — cap consecutive identical-instrument blocks at ~25–30s and auto-interleave `romanov_*`, `cabin_interior`, `topo_map`, or `dossier` cutaways.
* **Clean up minor plate details & expand `asset_bank/plates/`:**
  * Optionally regenerate `data/projects/mologa_wetlands_1994/asset_bank/plates/plate_07_romanov_cabin_interior.jpg` without snow in the window for autumn chapters (keep current one for later frost/winter chapters).
  * Generate ~8–10 additional 1994 Svema plates (culvert/drainage valve `Луганск-1965`, archival table with 1942 papers/kerosene lamp, misty forest clearing, frozen reeds, close-up stove/boots) so Chapters 2–8 have rich variety while still reusing `data/cache/living_loops/`.

---

## Phase 5: Full 60-Minute Production (Chapters 2–8)
1. Draft Chapters 2–8 in `data/projects/mologa_wetlands_1994/chapters/ch02`–`ch08` following [`.agents/skills/narration-drafter/SKILL.md`](.agents/skills/narration-drafter/SKILL.md) (varied 5–17 word rhythm, strict context-based `narrator` / `character` / `character_shock` / `radio` tagging, and `scene_group` direction).
2. Audit each chapter with [`.agents/skills/anti-slop-auditor/SKILL.md`](.agents/skills/anti-slop-auditor/SKILL.md).
3. Run autonomous batch render:
   ```bash
   PATH="$HOME/.local/bin:$PATH" PYTHONPATH=. /home/timur/projects/tts/qwen-tts/.env/bin/python \
     src/pipeline.py --project-id mologa_wetlands_1994 --resume-from voice --offline-assets
   ```
