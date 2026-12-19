# Cold-Open Hook Overhaul Plan (`0:00 – 0:18`)

> Deferred implementation blueprint for replacing the current weak Chapter 1 opening (`0:00 – 0:26`) with a high-retention, broadcast-grade 1994 Soviet analog mystery cold-open.

---

## 1. Root-Cause Diagnosis of the Current Hook (`0:00 – 0:26`)

Verified against `data/projects/mologa_wetlands_1994/chapters/ch01/render/chapter_01.mp4`, `scene_plan.json`, `alignment.json`, and `project_plan.json`:

1. **Accidental 14-Second Static Merge (`src/visual_director.py`):**
   * `chapter_script.json` defines 4 separate hook shots (`ch01_hook_probe`, `ch01_hook_cabin`, `ch01_hook_map`, `ch01_hook_dusk`).
   * `build_scene_plan()` merges any `< 10s` `atmospheric_plate` into the preceding `atmospheric_plate`, collapsing sentences `0` and `1` into one **13.965s** block (`ch01_sc00_romanov_pit7_probe`) while overwriting `params.subtype` to `"romanov_cabin_interior"`. The viewer stares at the exact same probe plate for the first 14 seconds.
2. **Sluggish Pacing & Stretched Monologue (`config/settings.yaml`, `clip_durations.json`):**
   * `tts_tempo: 0.93` slows every line down; sentence `0` (*"Слышишь? Это не вода. Там внизу что-то работает."*) is synthesized as one `5.67s` clip + `0.85s` trailing pause.
   * All 4 hook sentences stretch across **26.15s** with `0.80–1.25s` gaps.
3. **Zero Hook Sound Design (`meta/project_plan.json`, `assets/sfx/transition/`):**
   * The first `foley_cues` trigger in `project_plan.json` is `trigger_after_sentence: 17`. From `0:00` to `0:26` there is no hydro impact, no tape click, no radio burst, no tension riser, and no silence drop — only `-24 dB` rain ducked to `-30 dB`.
   * `assets/sfx/transition/` is currently empty.
4. **No Hook VFX & No Rewind Boundary (`src/video_engine.py`, `src/aligner.py`):**
   * Every shot uses the same slow `1.0x → 1.10x` Ken Burns and `0.14s` boundary fade, then transitions directly into *"Двадцать четвёртого октября..."* with no blackout or timecard separating the flash-forward from the main timeline.
5. **Calm Vocal Delivery (`config/voices/`):**
   * `character` routes to calm `config/voices/engineer.wav`; `config/voices/engineer_shock.wav` does not exist yet. Qwen3-TTS-12Hz-0.6B-Base clones cadence/emotion directly from its reference audio, so calm reference audio yields calm delivery even on exclamation marks.

---

## 2. Target Hook Architecture (`0:00 – 0:18`, 7–8 Rapid Beats)

Cut at `1.0s – 2.5s` per shot, mixing photorealistic plates with live reactive hardware from `src/evidence_renderer.py`:

| Time | Beat | Visual Source | Audio / SFX Layer | VFX Treatment |
| :--- | :--- | :--- | :--- | :--- |
| `0.0s – 1.8s` | **Cold Hit** (*"Слышишь?!"*) | Tight crop on `plate_09_romanov_pit7_probe.jpg` | `cassette_recorder_click` + `hydro_impact_sub_pulse` (`t=0.0s`), rising `50hz_hum` + `deep_borehole_resonance` | Damped spring punch-in (`1.08x → 1.02x`) + 8-frame micro-shake |
| `1.8s – 3.6s` | **Needle Spike** (*"Это не вода!"*) | `_render_seismograph_photoreal` (`seismograph_n349.jpg`) | Sharp spike thump + accelerating `geiger_click_cluster` / clockwork ticks | 2-frame 35mm exposure flash splice on cut |
| `3.6s – 5.8s` | **Live Signal** (*"Там внизу что-то работает!"*) | `_render_radio_transceiver_photoreal` or `_render_stopwatch_photoreal` (CRT scope kicking to speech PCM) | Hot cassette-filtered `character_shock` + subtle `radio_static` edge | Tighter framing + warm phosphor bloom pulse |
| `5.8s – 9.2s` | **Outpost / Rhythm** | Tight punch-in on `plate_07_romanov_cabin_interior.jpg` (flickering tungsten bulb) | Sub-bass tension riser sweep building under narrator | Hand-held jitter + Svema grain boost |
| `9.2s – 12.6s` | **Bearing Lock** | `render_topo_map` (fast snap-zoom onto `ШУРФ №7` / `КВ. 48-16` red pulse) | `radio_squelch_burst` + telemetry CW pulse (`morse_code_faint_cw`) | 2-frame splice flash + dark vignette pulse |
| `12.6s – 14.8s` | **Final Warning** (*"И в ту ночь оно впервые подало сигнал."*) | `plate_10_romanov_radio_watch.jpg` or `plate_01_bog_dusk.jpg` push-in | Sub-riser peak + `hydro_impact_sub_pulse` hit | Escalating VHS scanline jitter + RGB chromatic split (`3–6px`) |
| `14.8s – 15.5s` | **Cliffhanger Blackout** (`0.7s`) | Pure `#000000` black frame (CRT horizontal collapse at entry) | **Hard-mute ALL stems (`0.0` dead digital silence)** + `crt_power_drop` transient at entry | Clean blackout; no subtitles |
| `15.5s – 18.0s` | **Diegetic Timecard → Rewind** | Soviet OSD / typewriter card: `24 ОКТЯБРЯ 1994 • ЗА 4 ЧАСА ДО ЭТОГО` | `tape_rewind_burst` + `cassette_recorder_click`, then fade-in `swamp_autumn_rain_loop` | Film gate weave into Chapter 1 opening (`Двадцать четвёртого октября...`) |

---

## 3. Module-by-Module Implementation Checklist

### A. Script & Atomic Hook Beats (`chapter_script.json`, `src/drafter.py`)
* Split sentence `0` into 3 short atomic lines (*"Слышишь?"* / *"Это не вода!"* / *"Там внизу что-то работает!"*) so Qwen-TTS produces sharp bursts instead of a 5.7s stretch.
* Use explicit `*_hook_*` `scene_group` slugs and `0.10–0.20s` `pause_after_seconds` inside the hook.
* Add support for `"character_shock"` in `DRAFTER_SYSTEM_PROMPT` strictly for panic/discovery beats (`#0–2`, *"Что за чертовщина!"*, *"Амплитуда зашкаливает!"*).

### B. Visual Director Fixes (`src/visual_director.py`)
* **Exempt `*_hook_*` from the `< 10s` merge** in `build_scene_plan()` so every hook beat stays an independent `VisualSceneBlock`.
* **Fix metadata overwrite on merged blocks:** ensure merged non-hook scenes do not overwrite `params["subtype"]` from a later sentence if keeping the first block's plate.
* Pass `fx_profile` (e.g., `"hook_impact"`, `"hook_glitch_out"`, `"hook_timecard"`) in `VisualSceneBlock.params` and propagate it into `AlignedSegment` / `assets_manifest.json`.

### C. Hook-Only VFX & Timecard Renderer (`src/video_engine.py`, `src/plate_compositor.py`)
* Add a frame-level hook VFX pass (in raw `float32` frame space / FFmpeg filtergraph):
  * **Impact punch + damped spring shake:** `1.08x → 1.00x` exponential decay + `6–10px` subpixel jitter over 8–10 frames on beat `0` and spike hits.
  * **35mm splice flash:** 2–3 frame warm exposure bloom + edge halation on rapid hook cuts.
  * **VHS / analog tape tear:** horizontal row-displacement jitter + `3–6px` RGB split over the final 8–12 frames before blackout, ending in a 2-frame CRT horizontal collapse.
  * **Blackout + Timecard generator:** render `0.7s` pure `#000000` blackout and a crisp 1994 Soviet typewriter/camcorder timecard (`24 ОКТЯБРЯ 1994 • ЗА 4 ЧАСА ДО ЭТОГО`).
* **Cache safety:** include `fx_profile` (and bump `RENDER_CACHE_VERSION`) in `compute_segment_cache_hash()` so cached standard segments never collide with hook-FX segments.

### D. Multi-Layered Hook Audio & Transition SFX (`src/sound_library.py`)
* Add procedural 48 kHz generators to `ProceduralAudioGenerator` and populate `assets/sfx/transition/`:
  * `transition/tape_rewind_burst.wav` (high-speed cassette motor + pitched tape flutter)
  * `transition/sub_riser_sweep.wav` (exponential 28 Hz → 95 Hz pressure swell + filtered noise)
  * `transition/film_splice_pop.wav` (tight optical/magnetic splice transient)
  * `transition/crt_power_drop.wav` (short descending flyback whine + mechanical switch clack)
* Extend `AudioMixer.mix_chapter_audio()` (or add a chapter-prefix hook mixer) to support:
  * **`t = 0.0s` simultaneous triggers** (not only `trigger_after_sentence`).
  * **Custom hook tension bed** (`sub_drone_50hz_hum` + `deep_borehole_resonance` + rising sweep) replacing calm rain during `0:00 – 0:15`.
  * **Silence gate intervals (`mute_windows`):** force `speech + ambient + foley = 0.0` during the `0.7s` cliffhanger blackout, then fade in the chapter's ambient rain bed after the timecard.

### E. Voice Pacing & `character_shock` (`src/voice_engine.py`, `config/voices/`)
* Bypass `tts_tempo: 0.93` on hook / `character_shock` sentences (`1.04–1.08x` urgent cadence).
* Map `"character_shock"` → `"engineer_shock"` in `resolve_speaker_voice()` and route through a punchier tape/proximity chain in `AcousticFilterEngine.apply_speaker_filter()`.
* **Required voice asset (manual/audition step):** promote a genuinely tense, urgent/shouted 5–15s Russian reference clip into `config/voices/engineer_shock.wav` + `config/voices/engineer_shock.txt` (Qwen3-TTS 0.6B clones emotional delivery from the reference clip itself, so calm `engineer.wav` limits vocal intensity even with strong SFX/VFX).
* *(Optional speedup from `future_plan.md`)* Add content-hashed TTS clip caching so iterating on hook lines takes seconds instead of re-synthesizing all ~90 chapter clips.

### F. Subtitles & Zero-Drift Sync (`src/aligner.py`)
* Ensure `align_chapter()` accounts for any dedicated blackout/timecard beat in `alignment.json` so audio stems, video frames, and `.ass` cues stay locked at zero drift.
* Suppress `.ass` subtitles during the `0.7s` blackout and timecard segments (and optionally apply a clean uppercase/archival tape look to hook lines).

---

## 4. Fast Verification Workflow (Before Full Chapter Rebuild)

1. Add a lightweight `--hook-preview` mode (or `scripts/render_hook_preview.py`) that synthesizes/mixes/renders **only sentences `0..N` + blackout + timecard** (~18–22s output into `renders/hook_preview.mp4`) in `< 60s`.
2. Inspect extracted frames around cuts, splice flashes, VHS glitch, blackout (`#000000`), and timecard, and verify audio loudness/silence gate on the blackout window.
3. Add unit tests for `build_scene_plan()` hook-merge exemption, `compute_segment_cache_hash()` with `fx_profile`, and `AudioMixer` silence-gate windows.
4. Once approved, apply across Chapter 1 rebuild and Chapters 2–8 cold-opens.
