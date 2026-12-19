"""Script to generate the canonical 8-chapter project plan for mologa_wetlands_1994.
Grounded strictly in ideas/bibles/bible_wetlands_mologa_1990s.md.
"""

import json
from pathlib import Path
from src.planner import ChapterPlan, ProjectPlan
from src.utils import create_project_scaffolding

def main():
    project_id = "mologa_wetlands_1994"
    scaffolding = create_project_scaffolding(project_id, base_dir=Path("data/projects"))
    meta_dir = scaffolding["meta_dir"]

    chapters = [
        ChapterPlan(
            chapter_index=1,
            title="Глава 1: Станция номер сорок два",
            target_word_count=920,
            target_duration_seconds=450,
            core_tension="Рутинная вахта на метеопосту нарушается подземным ритмичным ударом с периодичностью один раз в четыре минуты.",
            narrative_beats=[
                "Сухой Бугор, барак ЦТРЭ на лиственничных сваях, октябрь 1994 года.",
                "Инженер Романов ведет регламентные замеры: барограф М-22АН, поплавковый уровнемер в полу кухни.",
                "Выход к шурфу номер семь на пикете четырнадцать: латунный зонд ТХА-0186 упирается в плотную массу.",
                "Фиксация первого низкочастотного гидроудара в 28 Герц, отдающего в подошвы болотных лыж.",
                "Сеанс радиосвязи на частоте 3185 кГц: диспетчер базы Север-4 списывает толчки на сезонную осадку торфяника.",
            ],
            visual_palette=[
                "autumn peat bog dense mist",
                "wooden meteorological outpost dusk",
                "vintage analog seismograph needle paper",
                "brass temperature probe swamp soil",
            ],
            voice_tone="documentary, deliberate, slow tempo",
            ambient_bed={
                "track": "assets/sfx/ambient/swamp_autumn_rain_loop.wav",
                "volume_db": -24.0,
                "ducking_depth_db": -6.0,
            },
            foley_cues=[
                {"trigger_sentence_index": 8, "sample": "assets/sfx/foley/creak_floorboard_heavy.wav", "delay_after_speech_ms": 200},
                {"trigger_sentence_index": 22, "sample": "assets/sfx/subterranean/hydro_impact_sub_pulse.wav", "delay_after_speech_ms": 300},
                {"trigger_sentence_index": 45, "sample": "assets/sfx/foley/radio_tangent_click.wav", "delay_after_speech_ms": 150},
            ],
        ),
        ChapterPlan(
            chapter_index=2,
            title="Глава 2: Проверка дюкера",
            target_word_count=930,
            target_duration_seconds=450,
            core_tension="Проверка гипотезы о гидравлическом ударе в мелиоративной системе терпит полный крах: задвижка намертво забита песком.",
            narrative_beats=[
                "Романов формулирует рациональную версию: скопление болотного метана или гидроудар в коллекторе В-3.",
                "Переход 1.4 км на запад по азимуту 260 градусов с газоанализатором УГ-2 и шахтным фонарем СГД-5.",
                "Вскрытие чугунного колодца Луганск-1965: труба сухая, дренаж перекрыт два десятка лет назад.",
                "Сейсмоприемник СПЭ-1 фиксирует источник ударов глубже коренных глин, на отметке минус восемь метров.",
                "Связь с базой подтверждает: в радиусе семидесяти километров нет работающей тяжелой техники.",
            ],
            visual_palette=[
                "rusted iron drainage valve swamp",
                "gas analyzer needle gauge analog",
                "bare birch trees stagnant water",
                "night fog flashlight beam peat",
            ],
            voice_tone="investigative, cold, skeptical",
            ambient_bed={
                "track": "assets/sfx/ambient/swamp_autumn_rain_loop.wav",
                "volume_db": -24.0,
                "ducking_depth_db": -6.0,
            },
            foley_cues=[
                {"trigger_sentence_index": 12, "sample": "assets/sfx/foley/metal_door_heavy_latch.wav", "delay_after_speech_ms": 250},
                {"trigger_sentence_index": 30, "sample": "assets/sfx/foley/cassette_recorder_click.wav", "delay_after_speech_ms": 200},
            ],
        ),
        ChapterPlan(
            chapter_index=3,
            title="Глава 3: Архив сорок второго года",
            target_word_count=910,
            target_duration_seconds=450,
            core_tension="В старых планах землеустройства обнаруживается след военной катастрофы ноября 1942 года на просеке Смертная.",
            narrative_beats=[
                "Ночь в бараке: Романов разбирает планшеты мензульной съемки и рукописные формуляры 1942 года.",
                "Телеграмма Брейтовской комендатуры: прорыв танковой роты 112-го завода «Красное Сормово» через бревенчатую гать.",
                "Сводка потерь: танк Т-34-76 с бортовым номером 112-4290 провалился в трясину на глубину более восьми метров.",
                "Сопоставление координат: точка затопления совпадает с азимутом распространения подземного ритма.",
                "Вопрос, не имеющий рационального ответа: почему механизм пятидесятилетней давности подает механические импульсы сейчас?",
            ],
            visual_palette=[
                "old yellowed soviet military map",
                "kerosene lamp wooden table papers",
                "black and white tank archive 1942",
                "typewritten report red seal stamp",
            ],
            voice_tone="historical, reflective, ominous",
            ambient_bed={
                "track": "assets/sfx/ambient/soviet_archive_room_tone.wav",
                "volume_db": -23.0,
                "ducking_depth_db": -5.0,
            },
            foley_cues=[
                {"trigger_sentence_index": 10, "sample": "assets/sfx/foley/paper_document_turn.wav", "delay_after_speech_ms": 150},
                {"trigger_sentence_index": 28, "sample": "assets/sfx/foley/barograph_drum_clockwork_tick.wav", "delay_after_speech_ms": 200},
            ],
        ),
        ChapterPlan(
            chapter_index=4,
            title="Глава 4: Пикет четырнадцать",
            target_word_count=940,
            target_duration_seconds=450,
            core_tension="Грунтовые пласты вокруг станции приходят в движение: геодезические реперы показывают сдвиг сапропеля против течения.",
            narrative_beats=[
                "Утро пятого дня: самописец Н-349 чертит ломаную синусоиду, амплитуда колебаний выросла втрое.",
                "Выход на просеку: геодезические реперы смещены на сорок сантиметров к северо-западу.",
                "Аномалия в шурфе номер семь: вода ушла на глубину, а из асбоцементной трубы поднимается теплый влажный воздух.",
                "Замер температуры торфяной жижи: плюс восемь градусов при температуре воздуха минус два.",
                "Радиостанция «Ангара-1» принимает на фоне шума морзянку с неразборчивым старым пятизначным кодом.",
            ],
            visual_palette=[
                "frost covered reeds morning swamp",
                "analog chart recorder pen drawing",
                "broken geodetic measuring tape mud",
                "cold autumn mist river bend",
            ],
            voice_tone="tense, factual, measuring",
            ambient_bed={
                "track": "assets/sfx/ambient/freezing_wind_reeds_loop.wav",
                "volume_db": -24.0,
                "ducking_depth_db": -6.0,
            },
            foley_cues=[
                {"trigger_sentence_index": 15, "sample": "assets/sfx/foley/morse_code_faint_cw.wav", "delay_after_speech_ms": 200},
                {"trigger_sentence_index": 35, "sample": "assets/sfx/subterranean/deep_borehole_resonance.wav", "delay_after_speech_ms": 300},
            ],
        ),
        ChapterPlan(
            chapter_index=5,
            title="Глава 5: Урочище Железное",
            target_word_count=950,
            target_duration_seconds=450,
            core_tension="Полевой рейд к эпицентру аномалии: Романов находит выступающую из трясины башню Т-34 и фиксирует внутреннее движение.",
            narrative_beats=[
                "Рейд 3.8 км по азимуту 285 градусов: три часа перехода на мокроступах по тонкому льду Чёрного Ручья.",
                "Обнаружение объекта: заклиненная литая башня сормовского танка с маской 76-мм пушки выступает из черной жижи под углом 35 градусов.",
                "Тактильный замер: броня башни сухая и теплая, вибрация передается через рукоять геологического молотка.",
                "Через смотровой прибор командирского люка виден слабый фосфоресцирующий след на казеннике орудия.",
                "Ритм ударов резко учащается: пауза сокращается с четырех минут до девяноста секунд.",
            ],
            visual_palette=[
                "rusted tank turret submerged swamp",
                "frozen black bog water close",
                "heavy winter gloves touching metal",
                "dark forest edge dusk mist",
            ],
            voice_tone="intimate, heavy, near-field suspense",
            ambient_bed={
                "track": "assets/sfx/ambient/freezing_wind_reeds_loop.wav",
                "volume_db": -24.0,
                "ducking_depth_db": -6.0,
            },
            foley_cues=[
                {"trigger_sentence_index": 18, "sample": "assets/sfx/foley/ice_cracking_under_boot.wav", "delay_after_speech_ms": 250},
                {"trigger_sentence_index": 38, "sample": "assets/sfx/subterranean/seismic_sub_rumble.wav", "delay_after_speech_ms": 300},
            ],
        ),
        ChapterPlan(
            chapter_index=6,
            title="Глава 6: Ответный дрейф",
            target_word_count=920,
            target_duration_seconds=450,
            core_tension="Аномалия меняет пассивный статус: источник вибрации начинает физическое движение по дну болота навстречу наблюдателю.",
            narrative_beats=[
                "Возвращение в барак при свете шахтного фонаря СГД-5: аккумулятора остается на четыре часа.",
                "Ночные замеры поплавковым датчиком: уровень жижи под полом кухни колеблется с частотой дыхания.",
                "Расчет триангуляции: подземная масса продвинулась на 300 метров в сторону Сухого Бугра против уклона пласта.",
                "Разрыв полевого телефонного провода П-274М, натянутого к пикету четырнадцать.",
                "База «Север-4» передает экстренное предписание о немедленной консервации поста и эвакуации.",
            ],
            visual_palette=[
                "lantern light dark wooden cabin",
                "vibrating water glass surface ripples",
                "swamp map with red compass markings",
                "radio transmitter glowing dial night",
            ],
            voice_tone="urgent, technical, isolated",
            ambient_bed={
                "track": "assets/sfx/ambient/night_highway_distant_rumble.wav",
                "volume_db": -25.0,
                "ducking_depth_db": -6.0,
            },
            foley_cues=[
                {"trigger_sentence_index": 14, "sample": "assets/sfx/foley/heavy_parka_frost_crunch.wav", "delay_after_speech_ms": 150},
                {"trigger_sentence_index": 32, "sample": "assets/sfx/radio_fx/radio_squelch_burst.wav", "delay_after_speech_ms": 200},
            ],
        ),
        ChapterPlan(
            chapter_index=7,
            title="Глава 7: Сжатие периметра",
            target_word_count=930,
            target_duration_seconds=450,
            core_tension="Полная изоляция: отказ генератора, обрыв радиомачты и резонанс инфразвука в ревизионном люке прямо под жилой комнатой.",
            narrative_beats=[
                "Внезапный обрыв дипольной антенны «Ангара-1»: оцинкованные растяжки срезаны смещением грунта.",
                "Дизель-генератор АБ-2 глохнет из-за насыщения воздуха метаном и бескислородной смесью.",
                "Романов остается в бараке с керосиновой лампой и диктофоном «Легенда-404».",
                "Ревизионный люк в полу кухни вибрирует: чугунные гири поплавкового уровнемера раскачиваются с амплитудой двадцать сантиметров.",
                "Звук удара доносится снизу без задержки: эпицентр находится непосредственно под фундаментными сваями барака.",
            ],
            visual_palette=[
                "flickering kerosene lamp shadows wall",
                "cassette tape reels turning dark",
                "trapdoor wooden floor iron latch",
                "frost forming window glass inside",
            ],
            voice_tone="claustrophobic, breathless, raw diary",
            ambient_bed={
                "track": "assets/sfx/ambient/sub_drone_50hz_hum.wav",
                "volume_db": -24.0,
                "ducking_depth_db": -6.0,
            },
            foley_cues=[
                {"trigger_sentence_index": 10, "sample": "assets/sfx/foley/cassette_recorder_click.wav", "delay_after_speech_ms": 200},
                {"trigger_sentence_index": 26, "sample": "assets/sfx/subterranean/hydro_impact_sub_pulse.wav", "delay_after_speech_ms": 300},
                {"trigger_sentence_index": 48, "sample": "assets/sfx/foley/creak_floorboard_heavy.wav", "delay_after_speech_ms": 250},
            ],
        ),
        ChapterPlan(
            chapter_index=8,
            title="Глава 8: Акт консервации",
            target_word_count=910,
            target_duration_seconds=450,
            core_tension="Сухой официальный финал: прибытие поисковой партии, пустая станция, опечатанные приборы и закрытие района в архивный спецхран.",
            narrative_beats=[
                "Утро четвертого ноября 1994 года: прибытие вездехода ГТ-СМ поисковой группы ЦТРЭ.",
                "Осмотр барака: дверь заперта на внутренний засов, печь остыла трое суток назад, следов борьбы нет.",
                "На столе обнаружена кассета МК-60 со стертым магнитным слоем и рулон самописца Н-349 с прямой нулевой линией.",
                "Ревизионный люк в полу залит застывшим донным илом до уровня чистых половых досок.",
                "Акт консервации объекта номер сорок два: признание района непригодным для дальнейших изысканий и передача дел в архив.",
            ],
            visual_palette=[
                "soviet tracked all-terrain vehicle snow",
                "abandoned wooden cabin empty interior",
                "typewriter typing final official act",
                "aerial view vast frozen russian bog",
            ],
            voice_tone="impersonal, documentary, forensic, final",
            ambient_bed={
                "track": "assets/sfx/ambient/freezing_wind_reeds_loop.wav",
                "volume_db": -25.0,
                "ducking_depth_db": -5.0,
            },
            foley_cues=[
                {"trigger_sentence_index": 12, "sample": "assets/sfx/foley/metal_door_heavy_latch.wav", "delay_after_speech_ms": 200},
                {"trigger_sentence_index": 34, "sample": "assets/sfx/foley/paper_document_turn.wav", "delay_after_speech_ms": 150},
            ],
        ),
    ]

    project_plan = ProjectPlan(
        project_id=project_id,
        topic="Слухач торфяных болот: Аномалия станции сорок два",
        target_duration_minutes=60,
        visual_style_anchor="1990s documentary cinema, Soviet archival realism, peat bog wilderness, analog instruments",
        bgm_mood="cold, desolate, technical suspense, sub-bass pressure",
        chapters=chapters,
    )

    plan_path = meta_dir / "project_plan.json"
    plan_path.write_text(json.dumps(project_plan.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Project plan generated successfully at {plan_path}")

if __name__ == "__main__":
    main()
