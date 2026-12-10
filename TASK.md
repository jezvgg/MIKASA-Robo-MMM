# TASK

## Что это за работа

Рефакторинг и слияние трёх линий работы над сбором данных MIKASA:

- `wt/takeitwithhead-worktree-20260921` — текущая рабочая линия задач;
- `origin/train/vla` — линия, на которой записаны опубликованные датасеты;
- эта ветка, `tmp/season-dish-consolidation`, — место, где слияние и чистка
  выполняются.

**Основной метод — удаление кода.** Планировщики и Oracle-модули
(`planners/`, `planners/oracle/`) накопили несколько поколений ветвей: fallback'и
на случай, которого не бывает, повторные реализации одного примитива в разных
задачах, CLI-утилиты, которыми никто не пользуется, и тесты, дублирующие друг
друга. Задача — оставить один экземпляр каждого поведения, подтверждённого
прогонами, и удалить остальное, а не «улучшать» планировщик.

Границы правки: `my_scenes/`, `planners/`, `utils/`, `robots/fetch/`, `scripts/`,
`tests/`. Upstream ManiSkill — read-only. `README.md`, `BIBLE.md`,
`DATASET_CHECKLIST.md` не менялись.

## Что уже сделано

### Слияние планировщиков SeasonDish

`planners/season_dish_{candidates,paths,transfer,stance}.py` слиты в
`planners/season_dish_planner.py` (1851 строка). Удалены stance-scan
(`planners/oracle/stance_scan.py`), его CLI (`scripts/dr_stance_scan.py`),
флаг `--stance-scan` в `scripts/collection_episode.py` и тесты
(`utils/mikasa/test_stance_scan.py`).

### Разделение `planners/oracle`

Общие примитивы, нужные более чем одной задаче:

- `oracle_common.py` — статусный контракт (`say`, `fail`, `stopped_by_horizon`),
  `plan_joints`, `arm_move`, contact/keep-out, планировочный бюджет;
- `paths.py` — `straight_plan`, `execute_straight`, `curved_rest`,
  `drive_rounded_route`, `RollPathPlanner`, `ReleaseSettling`, `reference_goals`;
- `collection_solver.py` — `CollectionMotionPlanner` (13-мерный контракт,
  чётные шаги гриппера, roll-окно);
- `head_tracking.py`, `ik_chain.py`.

По-задачные модули (каждый — только своя задача):

- `oracle_same_drawer.py`, `oracle_season_dish.py`, `oracle_depth_recall.py`,
  `oracle_cabinet_retrieval.py`, `oracle_water_plants.py`, `oracle_takeitback.py`.

Удалены как невызываемые: `door_swing.py`, `path_clearance.py`, `rest_paths.py`,
`roll_paths.py`, `search_budget.py`, `settling.py`, `smooth_base.py`,
`straight_paths.py`, `upright_payload.py`, `cabinet_place.py`,
`upright_cone.py`. Всё, что нужно одному планировщику, лежит в его oracle-модуле:
налив сезонного блюда — в `planners/oracle/oracle_season_dish.py`, лестница захвата
чашки TakeIt/TakeItBack — в `planners/oracle/oracle_takeitback.py`.

### Удалённые тесты и документация

Слиты в шесть модулей под `utils/collection/`: `test_collection_data.py`,
`test_motion_execution.py`, `test_motion_planning.py`, `test_oracle_depth_recall.py`,
`test_task_motion.py`, `test_task_scenes.py`. Удалены ~40 узких тест-файлов
(`test_roll_paths.py`, `test_rest_paths.py`, `test_smooth_base.py`,
`test_wrist_pour.py`, `test_search_budget.py` и т.д.), qualification-хелперы
(`qualify_*.py`), `audit.py`, `render_condiment_pictures.py`, `merge_replays.py`,
`utils/mikasa/point_cloud.py` и Markdown-файлы, которые они обслуживали
(`utils/DATA_CONTRACT.md`, `utils/collection/*.md`, `utils/mikasa/*.md`,
`planners/oracle/CHAIN_AND_STANCE.md`, `planners/DEPTH_RECALL_CHECKLIST.md`).

### Перенос из `origin/train/vla` (0864fb12)

Без этого валидационные сиды датасета не воспроизводятся: профили записаны с
прямым приводом «рука → объект», а не с прокси.

- `utils/mikasa/assisted_grasp.py` — прокси-драйв, `AssistedGraspConfig.hand_collides`;
- профили: `same_drawer_profile.json` 21, `depth_recall_profile.json` 6,
  `season_dish_profile.json` 26 (с тех пор перенесён на 28, см. ниже),
  `cabinet_search5_profile.json` 7 (профиль 19 четырёхотсечной задачи и её
  датасет `cabinetsearch-ag-1000ep` сняты, см. ниже);
- `my_scenes/depth_recall_v1.py` — `INSTRUCTION_VERSIONS` и `instruction_version`;
- `my_scenes/cabinet_search.py` — пятиотсечная `MikasaCabinetSearch5-v0`,
  коврик вместо диска (`my_scenes/assets/home_rug/`);
- `utils/collection/profile.py` — запись `cabinet_search5` в `TASKS` и
  `profile_instructions()` с учётом версии инструкции.

### Восстановленные guard'ы и fallback'и

- `planners/season_dish_planner.py` — проверки отказа/горизонта после планирования
  и исполнения подхода, захвата, подъёма, загрузки и док-драйва; физический промах
  возвращает Gym-кортеж, а не `-1`;
- `planners/depth_recall_v1_planner.py` — те же проверки в `grasp_ladder`,
  `release_and_clear`, `extract_one`, `restore_one`, `_solve`;
- `planners/oracle/oracle_common.py` — `plan_joints(..., line_only=...)`,
  RRT-fallback и `tries`;
- `planners/cabinet_search_planner.py` — `_opening_turn` не падает на `-1`,
  fallback `lower_the_hand`, отказ tuck/nudge завершает эпизод как missed,
  `retrace_the_door`, вернувший `None`, отдаёт закрытие «лестнице»;
- `planners/cabinet_door_bimbo.py` — восстановлена `lower_the_hand`.

### SeasonDish: число на карточке и встряхивания (profile 28)

Задача переопределена в `origin/train/vla` и перенесена сюда точечно, без слияния
её планировщика (там всё ещё `season_dish_{candidates,paths,transfer,stance}.py`):

- `my_scenes/season_dish.py` — карточка с числом 1–9 рядом с картинкой
  кондимента, счётчик встряхиваний в `evaluate`, `hold_steps` для финального
  удержания, `INSTRUCTION_VERSIONS` 1/2/3 (по умолчанию 3);
- `my_scenes/assets/season_dish/digit_1..9.png` + `tools/make_digit_cards.py` —
  сама карточка и генератор её текстур;
- `utils/mikasa/shake_counter.py` — `step_shakes`, `lean_from_down_deg`,
  `step_upright_hold`: встряхивание считается, когда шейкер вернулся к наклону
  `<= shake_return_deg`;
- `planners/oracle/oracle_season_dish.py` — налив и встряхивание: `pour_targets`,
  `preview_pour`, `plan_shakes` (четыре ноги `in/out/back/home`,
  все планируются до первого движения) и `pour_and_shake`; из одного и того же
  модуля наш `preview_pour` берёт окно, которое обязан оставить hover;
- `utils/collection/season_dish_profile.json` 28 (`horizon 2000`, `cue_steps 50`,
  `hold_steps 10`, `shake_*`, `digit_card_*`), `utils/collection/checklist.py`
  (50-шаговый cue и исключение финального удержания), `utils/fridge_picture.py`
  (`z_offset`, `name` — вторая группа картинок на двери),
  `utils/collection/test_season_shakes.py`;
- `planners/season_dish_planner.py` — `preview_pour` через
  `oracle_season_dish.plan_shakes`, число встряхиваний из `info["num_shakes"]`, финал -
  `pour_and_shake`; `pour_with_wrist` и `tilt_angles` удалены вместе с тестами
  one-tip-наклона: остался один путь налива.

### Снята четырёхотсечная задача cabinet search

Канон — пятиотсечная `MikasaCabinetSearch5-v0` (профиль 7, датасет
`cabinetsearch5-ag-1000ep`, пересобран 20/20 идентично); четырёхотсечная
(`MikasaCabinetSearch-v0`, профиль 19, датасет `cabinetsearch-ag-1000ep`)
снята как superseded (владелец зафиксировал пять отсеков 2026-10-25):

- `my_scenes/cabinet_search.py` — с `CabinetSearchTask` снят
  `@register_env("MikasaCabinetSearch-v0", ...)`; класс остался общим телом
  для `CabinetSearch5Task`, `CabinetSearchConfig` — базой
  `CabinetSearch5Config`;
- `utils/collection/profile.py` — из `TASKS` убрана запись `cabinet_search`,
  `load_profile()` по умолчанию грузит `cabinet_search5`, `PROFILE`
  указывает на `cabinet_search5_profile.json`;
- удалён `utils/collection/cabinet_search_profile.json`;
- `utils/collection/pipeline.py` (`--profile` по умолчанию), тесты
  (`test_collection_data.py`, `test_task_scenes.py`), `utils/mikasa/preflight.py`,
  `utils/mikasa/test_assisted_grasp.py` (пять листьев вместо четырёх),
  `utils/validate_seeded_replay.py`, `README.md` — переведены на
  `cabinet_search5`;
- `tools/collection_gangway/driver/*` не тронуты: это архив кампании на H100
  (пути `~/sd-collect/repo-cab`), он описывает снятый датасет, а не запускает env.

### Ветки сведены: обучение, RoboMME и legacy-планировщики

Ветка `tmp/season-dish-consolidation` теперь содержит и то, что осталось
в `origin/train/vla` (`c6a429d`), и то, что наработано на
`origin/wt/takeitwithhead-worktree-20260921`. Сливалось точечно, по файлам,
чтобы не воскресить код, удалённый на этой ветке.

Взято из `origin/train/vla` (`f46cedd`, `ed9c668`): `vla/memer`,
`vla/memoryvla`, `vla/TRAINING_DEVIATIONS.md`,
`vla/mem_guard.py`, `vla/mem_log.py`, `vla/debug_4gpu.sh`, новые
`vla/pi05_first_frame/src/mikasa_pi05/{configs,dataset,provenance,transforms}.py`,
`third_party/` (только gitlink'и: `memer` `fb6dbd0`, `Qwen3-VL` `9658872`,
`MemoryVLA` `082ce25` branch `mikasa-robo`, `openpi` `215abfb`, `robomme`
`ecf086c`, `hamlet` `63b4055`; файлов чужих репозиториев в дереве нет),
`utils/policies/{pi05,memer,hamlet,memory}_runtime.py` — по одному кадру на
политику,
`my_scenes/my_robocasa_takeit.py`, `MyRoboCasaSceneTakeItBack`/
`MyRoboCasaFridgeVeggies` на общем миксине `AssistedGraspTask`,
`planners/oracle/head_tracking.py` с `aim_one_eye`, `utils/target_visibility.py`,
`utils/tray_episode_checkers.py`, `utils/collection/test_one_branch_profiles.py`,
`tools/` целиком.

Взято из `origin/wt/takeitwithhead-worktree-20260921` (`6b09933`):
`utils/policies/` (RoboMME-слой и `recipes/author_recipes.json`), `research/`,
`OPENPI.md`, `utils/openpi_*`, `utils/serve_openpi.py`, `utils/evaluate_*`,
`utils/trajectory_metadata.py`, `utils/combine_lerobot_stream.py`,
`utils/merge_replays.py`, `robots/fetch/forward_rrt.py`,
`planners/myrobocasa_takeit_planner.py`, `planners/oracle/oracle_takeitback.py`,
`scripts/collect_tray_{dataset,demos}.py`, `tests/*` (14 файлов) и версии
`planners/myrobocasa_{fridge_veggies,takeitback}_planner.py`, к которым эти
тесты написаны.

Не взято: `pyproject.toml`, `uv.lock` (наш lock новее и проверен прогоном),
`BIBLE.md`, `DATASET_CHECKLIST.md`, `README.md` (наш уже упоминает
`MikasaCabinetSearch5-v0`), `utils/convert_to_lerobot_stream.py` (наш пишет
потоком с постоянной памятью), `utils/mikasa/preflight.py`,
`utils/validate_seeded_replay.py`, `planners/cabinet_door_fist.py` (вторая
копия кулачковых тактик, которые уже внутри `cabinet_search_planner.py`),
`robots/fetch/{extand,utils}.py` целиком (наш IK-бэкенд новее — порт только
нужных методов), а также 88 файлов, которые `train/vla` влила бы заново из
числа удалённых здесь (пять `season_dish_*`, три `same_drawer_*`,
`depth_recall_v1_perception.py`, 15 oracle-модулей, `season_{salad,postures}.py`,
`qualify_*.py`, `audit.py`, `merge_replays.py`, `point_cloud.py`, ~40 узких
тестов, пять одноразовых скриптов).

Три переноса не файлами: `SapienPlannerV2.pad_move_group_qpos` расширяет по
индексу сустава, а не по префиксу (Fetch чередует головные суставы, и
префиксный паддинг сдвигал их — тест падал на 7 из 11 значений);
`solver.set_execution_noise_seed`/`_apply_execution_noise` (нужны legacy
планировщикам, которые задают шум сами; при `action_noise = 0.0` это
тождество, покрытые профилями задачи не меняются); обсерверы шага в
`utils/logging_utils.py`.

Снято как лишнее: `tests/test_lerobot_quantiles.py` (импортирует
`vector_quantiles` старого конвертера) и `tests/test_assisted_grasp.py`
(ждёт `AssistedGrasp(task, objs)` без `AssistedGraspConfig`; покрытие даёт
`utils/mikasa/test_assisted_grasp.py`). `tests/test_fridge_veggies_closings.py`
переписан под то, что осталось от закрывания: раньше он проверял перебор
нескольких направлений схвата по длине винтового пути, теперь — измерение
узкой оси по мешу (`_narrow_closing_axis`).

Сабмодули: для `openpi` gitlink'а достаточно (`vla/pi05_first_frame/scripts/
setup_server.sh` клонирует его в `$OPENPI_DIR` и ставит отдельный venv,
`third_party/openpi` в `train/vla` никем не читается), а `memer`,
`Qwen3-VL` и `MemoryVLA` их же setup-скрипты **патчат и ставят `-e`** из
`third_party/`, поэтому для обучения нужен `git submodule update --init`.
В основном venv нет `jax`, `flax`, `openpi.shared`, `mme_vla_suite` —
тесты `utils/policies` проходят не импортируя их на верхнем уровне.

### Зависимости: ManiSkill из PyPI, без соседнего клона

`pyproject.toml` и `uv.lock` взяты из `origin/wt/takeitwithhead-worktree-20260921`
(коммиты `174db21` и `dc48eed`): `mani_skill==3.0.0b22` и `mplib==0.2.1`
(`override-dependencies`, потому что ManiSkill объявляет `mplib==0.1.1`), плюс
группа `openpi-eval = ["openpi-client"]` с путём
`third_party/openpi/packages/openpi-client` (ставится только при явном
запросе группы). До этого в ветке жил `[tool.uv.sources] mani_skill = { path =
"../ManiSkill", editable = true }` со времён миграции (`b2c098f`), из-за него
установка требовала соседний клон ManiSkill.

`uv sync --frozen` по этому локу ставит `mani-skill 3.0.0b22` колесом (97 MB)
и ровно те версии, что запинены в профилях: gymnasium 0.29.1, sapien 3.0.3,
torch 2.14.0, numpy 1.26.4, h5py 3.16.0, mplib 0.2.1. `load_profile()`
проходит для всех четырёх профилей, `423 passed, 6 skipped`, эпизод
`depth_recall 7` — `verdict=success steps=2742`. Соседний клон
`../ManiSkill` больше не нужен: ни один файл репозитория на него не ссылается.

## Исходный код воспроизводит сиды; наша ветка — нет

Проверено прогонами на исходных деревьях, а не рассуждением.

**TakeItBack и Veggie.** В опубликованных `collection_provenance.json` записан
sha256 каждого файла кода. Единственный коммит истории, где совпадают
проверенные хэши, — `4119aa4` («Preserve assisted Fetch scene and planner
baseline»); на нём же `planners/myrobocasa_takeit_planner.py` уже содержит
`body_hold`, то есть линия сбора расходится с нами не по API. Прогон 200
валидационных сидов на дереве `4119aa4` (`utils.test_planner -n 1
--assisted-grasp --control-mode pd_joint_pos --sim-backend physx_cpu
--obs-mode state --log-dir …`, 28 воркеров): **TakeItBack 99/100** (не прошёл
100046), **Veggie 100/100**.

**Четыре задачи из профилей.** На `origin/train/vla` (`c6a429d`) прогнаны все 400
валидационных сидов: **SameDrawer 100/100, DepthRecall 100/100, CabinetSearch5
100/100, SeasonDish 99/100** (единственный отказ — 6280092, `no_plan`). Отдельно
проверены восемь сидов, которые падают у нас: все восемь на исходной линии
проходят (SameDrawer 8250025 — 23.7 с, 8250096 — 20.1 с; CabinetSearch5 7847060 —
42.5 с; SeasonDish 6280002 — 53.8 с, 6280020 — 46.8 с, 6280092 — 32.5 с,
6280095 — 49.1 с, 6280118 — 57.9 с).

Итог по трём деревьям (одни и те же сиды, один и тот же harness):

| дерево | четыре задачи из профилей | TakeItBack + Veggie |
|---|---|---|
| `origin/train/vla` (`c6a429d`) | 399/400 | — (проверялась линия коллекции) |
| `4119aa4` (коммит коллекции legacy) | — | 199/200 |
| наша ветка | 391/400 | 172/200 (93 + 79 из 88) |
| наша ветка + 4 файла из `4119aa4` | — | 196/200 (96 + 100) |

**Что это значит.** Те же 200 legacy-сидов на нашей ветке — TakeItBack 93/100,
Veggie 79/88; с четырьмя файлами из `4119aa4` (`robots/fetch/extand.py`,
`robots/fetch/base_yaw.py`, `robots/fetch/utils.py`,
`utils/mikasa/assisted_grasp.py`) — TakeItBack 96/100, Veggie 100/100. Значит
расхождение создано нашим слиянием, а не данными, и исходными файлами оно
снимается. Принять их целиком нельзя: наши `utils/collection/test_task_scenes.py`
и IK-бэкенд в `robots/fetch/utils.py` описывают более новое поведение, и три
теста падают на старом `assisted_grasp`.

Как воспроизвести на исходном коде:

```bash
git worktree add ../seeds-legacy 4119aa4             # TakeItBack + Veggie
git worktree add ../seeds-mikasa origin/train/vla     # четыре задачи из профилей
```

## Результаты на валидационных сидах (oracle-фаза, 100 сидов)

Сиды 0–99, `MIKASA_IK_BACKEND=mplib`, восемь параллельных процессов.

| Задача | success | missed | no_plan | error | baseline (индекс до рефакторинга) |
|---|---|---|---|---|---|
| SameDrawer 21 | 97 (99 сидов) | 1 | 1 | 0 | 79 / 2 / 19 / 0 на `origin/train/vla` (`c6a429d`) |
| DepthRecall 6 | 100 | 0 | 0 | 0 | 98 / 1 / 1 / 0 на `origin/train/vla`, те же сиды |
| SeasonDish 26 (repo v2) | 83 | 1 | 16 | 0 | 83 / 0 / 17 / 0 |
| SeasonDish 28 (карточка+встряхивания) | 95 (99 сидов) | 0 | 4 | 0 | 91 / 0 / 9 / 0 на `origin/train/vla` (`c6a429d`), те же сиды |
| CabinetSearch5 7 | 99 | 1 | 0 | 0 | 100 / 0 / 0 / 0 на `origin/train/vla` (`c6a429d`), те же сиды |
| TakeItBack (`utils.test_planner`) | 93 | 7 | 0 | 0 | сиды HF-датасета, `MIKASA_AG_LEGACY_DRIVE=1` |
| Veggie (`utils.test_planner`) | 79 (88 сидов) | 9 | 0 | 0 | сиды HF-датасета, тот же флаг |

Числа выше — прогон 2026-10-31 по сидам из HF-датасета (`<task>/validation_seeds.json`,
правило `first_100_successful_scene_seeds_in_ascending_order`): samedrawer 8 250 000+,
depthrecall 7 965 000+, seasondish 6 280 000+, cabinetsearch5 7 847 000+, по 100 сидов
на задачу, 32 воркера, `MIKASA_IK_BACKEND=mplib`. Ранее опубликованные здесь числа
(91/98/83/91/100) сняты на сидах 0–99 и больше не действуют: HF-сиды — те, на которых
собирались датасеты.

Почему остаток не нулевой — измерено, а не предположено:

- Прогон одного и того же набора из 19 сидов три раза подряд даёт **ноль
  расхождений**: при фиксированном коде симуляция и планировщик детерминированы
  (mplib сидируется через `utils/mikasa/seeding.py`).
- Между версиями кода сиды «плавают»: восстановление суб-`1e-6` базовых
  скоростей и парковки головы в `robots/fetch/extand.py` (коммиты `ec025ac`,
  `448ed17`, затем откат `ffc8c09`/`180e655`) вернуло 12 из 19 ранее падавших
  сидов, но уронило примерно столько же ранее проходивших — суммарно стало хуже
  (TakeItBack 92→91, Veggie 89→83 на полных сотнях), поэтому откат и оставлен.
  Это же объясняет SeasonDish 95 против 96 с восстановлениями: сдвиг на
  микрон в записи действия меняет остаточный наклон бутылки в захвате на градусы.
- Вывод: воспроизводимость здесь **по версии кода**, а не по поведению. Полные
  100 % возможны только на том коммите, которым собирался датасет; сравнение
  имеет смысл по агрегату (±3–5 сидов), а не по отдельным сидам.

CabinetSearch5 до порта потерянных тактик давал 83/17/0/0: 17 сидов падали
`cube nudge refused` (не было подготовительной стадии «ready arm за 0.10 м до
дока, затем roll in» и ветки кулака по линии «стойка → куб») либо
`the door did not close` (`close_and_verify` не возвращал успех после удачной
попытки, а закрытие ручкой оставляло кисть на штанге, из-за чего латч
`is_open` не снимался). Остались были 2 сида — 39 и 74 (диагноз снят по трассировке
`is_open`/`closed_count`): закрытие ручкой оставляет кисть на штанге, кисть
при отходе распахивает створку до **0.54 рад** (больше `theta_closed`, меньше
`theta_count`: нового `rising` нет, `reopened` тоже False), поэтому
`closed_count` компартмента так и остаётся нулём, `is_open` не снимается, а
следующий круг открывает вторую дверь — `two_open` + `skipped_home` = провал.
Обходы, которые не работают: отъезд базой по курсу (1.01 рад), отъезд по
нормали панели (1.07), подъём на 0.18 м (через раз), вытягивание руки на
0.20 м (планировщик отказывает).

Решение — «уводить кисть вдоль створки»: сила вдоль плоскости закрытой
створки не даёт момента относительно вертикальной петли (плечо и сила
параллельны), поэтому кисть сначала едет вдоль панели к петле
(`BAR_SLIDE_M = 0.20`) и сходит со штанги, потом выдерживается dwell и латч
снимается; после этого кисть опускается под нижнюю кромку створки
(`BAR_CLEAR_DROP_M = 0.35`) — снова вдоль плоскости, — чтобы следующий круг не
проносил её сквозь створку (`rotation sweep hits
...ds_fetch_r_gripper_finger_link<->...cab_main_main_group_0_hingerightdoor`,
сид 74). Итог: 100/100 на сидах 0–99, 99/100 на HF-сидах (остаётся 7 847 060,
где створка встаёт на 0.022 рад при `theta_closed = 0.01`).

Вывод: регрессий нет. Там, где строки расходятся с baseline, виноват не
рефакторинг, а потерянная тактика, и она возвращена: SameDrawer — 14 сидов
(`DRAWER_CLOSE_STARTS` с `close_starts`/`reference_ik_starts` вокруг
`approach_for_contact`, `contact_context`/`_drawer_initial_wrist_budget` как в
upstream, `move(..., contact=, contact_stretch=)`, fallback «align with apple»,
`try_grasp(..., resync_before_grasp/close_on_contact/approach_by_line)`);
CabinetSearch — порт `nudge_the_cube`, `if closed: return res, True` в
`close_and_verify`, поворот кисти под кулак и свободная ось проката.

Остающиеся отказы SameDrawer на HF-сидах: 8 250 025 (`no_plan`: после
отпускания яблока ни один из трёх кандидатов уборки открытой кисти не
планируется) и 8 250 096 (`missed`: `wait for final drawer hold waited_steps=20
reached=False`). На сидах 0–99 отказов девять (22, 30, 43, 52, 60, 64, 66, 72,
78) — строгое подмножество отказов `origin/train/vla`, где их 21.

TakeItBack и Veggie: collection-профиля нет ни в одной ветке, поэтому
эталон — команда из `collection_provenance.json` датасета
(`python -m utils.test_planner -n 1 --assisted-grasp --control-mode pd_joint_pos
--sim-backend physx_cpu`) плюс `MIKASA_AG_LEGACY_DRIVE=1`. После двух
восстановлений выше из 19 ранее падавших HF-сидов проходят 12: TakeItBack
92→96 из 100 (остаются 100006, 100098 — планировщик доходит до тарелки, но
`returned_to_initial` у сцены требует возврата чашки), Veggie 89→93 из 100
(остаются 100050, 100079, 100111, 100128, 100145 — объект доведён до тарелки
позиционно, `xy_error 0.0003`, но вращается в assisted-grasp захвате,
`dbg_av ≈ 10`, и не становится статичным).

Отказы SeasonDish 28 (9 `no_plan`): 5 — `no checked loaded route with a
complete bowl pour` (сиды 21, 60, 76, 94, 99), 3 — `bounded horizontal
grasp/lift/continuation refused` (41, 42, 71), 1 — сид 86 (эпизод кончился без
сообщения об отказе на 790-м шаге). Тот же набор отказов у `origin/train/vla`:
при переносе мы временно потеряли 6 сидов (11, 37, 44, 78, 79, 98) вместе с
fallback'ом hover'а `more=True` (`EXTRA_SPINS` и `rest_shifts`), он восстановлен.
Ни один отказ не вызван `preview_pour`.

Отказы SeasonDish 28 на HF-сидах (6280002, 6280020, 6280092, 6280095) — упор в
геометрию, а не в поиск пути: позы встряхивания требуют, чтобы ось запястья
была не дальше `90 - lean/2` от горизонтали, то есть при `shake_return_deg 10`
и `SHAKE_LEAN_MARGIN_DEG 3` — не дальше 3.5°. Замер на 6280002: наш захват
даёт 6.1°, `origin/train/vla` — 3.1°; при 6.1° `rest_angles` возвращает пустой
список и задача невыполнима ни при каком пути (проверено численно,
`planners/oracle/oracle_season_dish.py:rest_angles`). Это же объясняет, почему такие
сиды «плавают» между прогонами: сдвиг на микрон в записи меняет остаточный
наклон бутылки в захвате на градусы.

## Проверки

- `423 passed, 6 skipped` — весь `tests/` и `utils/collection` вместе,
  `-m "not gpu_sim"` (из них 266/4 — focused-набор `utils/collection/test_*.py`);
- `git diff --check` чистый;
- эпизод вручную: `scripts/collection_episode.py season_dish 435` ->
  `verdict=success steps=791` (`shake_count=2`, `pour_hold=12`);
- инвентарь `scripts/tree_loc.py`: 75 файлов / 39 077 строк в `my_scenes` +
  `planners` + `robots` (было 164 файла / 30 909 строк production-кода в
  начале работы; +2 650 строк добавили legacy-планировщики и сцены из
  `takeitwithhead`).

## Инструменты

`scripts/tree_loc.py` — дерево проекта с LOC:

```bash
python3 scripts/tree_loc.py                      # my_scenes planners robots
python3 scripts/tree_loc.py --git planners       # с пометками git status
python3 scripts/tree_loc.py --assets robots      # с бинарными ассетами
```

## Как продолжать

1. Не менять upstream ManiSkill и не трогать `README.md`/`BIBLE.md`/
   `DATASET_CHECKLIST.md` без отдельного решения.
2. Любое удаление подтверждать прогоном или ссылкой на baseline: код, который
   не исполнялся ни в одном профиле, удаляется; код, который исполнялся, — нет.
3. Проверять регрессии только сравнением с baseline на одних и тех же сидах,
   а не по абсолютному числу успехов.
4. Запускать через `uv`, окружение `.venv-sim`, `MS_ASSET_DIR=$PWD/.venv-sim/maniskill-assets`,
   `OMP_NUM_THREADS=1`, все `MIKASA_*` сбрасывать перед прогоном.

## Воспроизводимость: замороженный стек legacy и шум параллельного пула (2026-10-31)

Сиды TakeItBack и Veggie воспроизводятся на модулях, записанных в датасет:
`robots/fetch/extand_legacy.py` и `robots/fetch/utils_legacy.py`, а
`planners/myrobocasa_takeit_planner.py` и
`planners/myrobocasa_fridge_veggies_planner.py` восстановлены из `4119aa4`
целиком, с заменой только двух строк импорта (`extand` → `extand_legacy`,
`utils` → `utils_legacy`). Сцена `my_scenes/my_robocasa_takeitback.py` — тоже
побайтно из `4119aa4` (`16ec7d07`); `my_robocasa_fridge_veggies.py` больше нет
(2026-11-06, ниже). Копия `utils/mikasa/assisted_grasp_legacy.py` (470 строк)
удалена: импортёров у неё не было ни одного — записанные сцены зовут
`utils.mikasa.assisted_grasp` с `MIKASA_AG_LEGACY_DRIVE=1`.

Только `extand` заморожен **наследником, а не копией** (`61a5936`): от
`4119aa4` отличаются ровно семь кусков — `move_to_pose_with_RRTConnect` (маска
подъёмного сустава), `_compose` и `_from_abs` (обнуление суб-`1e-6` базовых
скоростей), `_hold_targets` (парковка головы), `turn_in_place` (выбор
эквивалентного угла в пределах лимитов), `_plan_base_yaw` (проверка лимитов
`root_z_rotation_joint`) и `follow_forward_path_w_refinement` (гейт
`control_mode in COMPOSE_MODES`, без которого `pd_joint_pos` шёл другим путём) —
489 строк вместо 3 039. Остальные расхождения — новые необязательные аргументы
с дефолтами, сохраняющими старое поведение (`drive_straight(hold_pose=...,
v_floor=..., v_end=...)`, атрибуты шума в `__init__`) и правка докстринга
`hold_head`, поэтому они наследуются. Эквивалентность мерилась на одних и тех
же 40 сидах: наследник 37/40, полная копия 36/40, расходится **один** сид
(takeitback 100046 — тот самый, что падал и на `4119aa4`), то есть разница
внутри шума параллельного пула.

Три прогона 100 сидов TakeItBack пулом на 28 воркеров: наша ветка 98, 97, 97;
исходное дерево `4119aa4` — 99, 97, 98. Серией (по одному процессу) все три
сида, которые падали в пуле (100010, 100034, 100046), проходят **на обоих
деревьях**. То есть остаточное расхождение — это разброс от параллельного
запуска (резьба PhysX на CPU), а не код: сид, падающий в пуле, проходит в
одиночном прогоне и на записанном дереве тоже.

Четыре задачи из профилей на этом дереве: SameDrawer 98/100, DepthRecall
100/100, CabinetSearch5 99/100, SeasonDish 95/100 — против 100/100/100/99 на
`origin/train/vla` (`c6a429d`). Их остаток описан выше (геометрия оси запястья
6.1° против 3.5°, уборка кисти после отпускания, створка на 0.022 рад).

### Известное остаточное расхождение по сидам (зафиксировано 2026-10-31)

Восемь сидов из шестисот на этой ветке не воспроизводятся, и это **принято как
известное расхождение**, а не как открытый баг: по каждому измерена причина.

| задача | сиды | класс |
|---|---|---|
| SeasonDish | 6280002, 6280092, 6280095 (`no_plan`), 2 `failed` | ось запястья 6.1° против предела 3.5° |
| SameDrawer | 8250025 (`no_plan`), 8250096 (`missed`) | иная ветвь руки / уборка открытой кисти |
| CabinetSearch5 | 7847060 (`missed`) | створка встаёт на 0.022 рад при `theta_closed = 0.01` |

Механизм одинаковый, и он измерен, а не выведен: на сиде 6280002 поза бутылки и
поза захвата **побайтно совпадают** с `origin/train/vla`, обе ветки принимают
кандидата №1, а расходится только ветвь руки, на которой планировщик приезжает
к захвату — у нас ось запястья наклонена на 6.1°, у апстрима на 3.1°. Из двух
равноценных решений IK выбирается другое, потому что отличается поток случайных
чисел: при консолидации из `grasp_chain` убраны ветви `grasp_continuation` и
`chain_contact_path`, а также часть журналирования, которое двигало счётчики.
Вернуть 1:1 можно только восстановив точный порядок вызовов апстрима; это
дорогая и хрупкая работа, поэтому решение владельца (2026-10-31) — остановиться
на текущих числах и записать расхождение здесь.

## Сняты tray-задача и младшая TakeIt-сцена (2026-11-05)

Даёт данные для HF-папки `takeitback` ровно одна пара: сцена `MyRoboCasa_TakeItBack-v1`
и планировщик `planners.myrobocasa_takeit_planner` с `pd_joint_pos` и `--assisted-grasp`.
Так записано в `takeitback/collection_provenance.json` (`config.scene`,
`config.planner`, `attempts[*].command`), оттуда же 1 184 успешных эпизода из 1 319.

Удалено как дубли и неиспользуемый код:

- `my_scenes/my_robocasa_takeitback_tray.py` (`MyRoboCasa_TakeItBackTray-v1`) и
  `planners/myrobocasa_takeitback_tray_planner.py` — ранний вариант той же задачи:
  критерий успеха грубее (`xy ≤ half + 0.05`, `z ≤ 0.10`, без проверки контакта),
  планировщик — форк без стадии возврата, без записи `sim_backend` в траекторию и с
  ослабленной проверкой нагрузки при захвате;
- `my_scenes/my_robocasa_takeit.py` (`MyRoboCasa_TakeIt-v1`) — младшая сцена той же
  задачи, в провенансе датасета не встречается ни разу;
- `planners/myrobocasa_takeitback_planner.py` — второй планировщик той же сцены,
  в записи не участвовал;
- `scripts/collect_tray_{demos,dataset}.py` — обёртки сбора, нацеленные на снятую сцену.

`MyRoboCasa_TakeItBack-v1` + `myrobocasa_takeit_planner` переехали в таблицу README и в
`PLANNER_CASES` (`utils/validate_seeded_replay.py`); `utils/evaluate_{dummy_policy,openpi}.py`
переведены на эту же пару.

## Одна картинка-подсказка: Veggies переведён на общий `FridgePictures` (2026-11-06)

До этого карточка на холодильнике жила в трёх местах: общий helper
`utils/fridge_picture.py` (SeasonDish), сцена-обёртка
`my_scenes/my_robocasa_fridge_picture.py` и свой `_build_picture` внутри Veggies.
Удалено: `my_scenes/my_robocasa_fridge_picture.py` (131 строка, `MyRoboCasa_FridgePicture-v1`
зарегистрированным env не был) и `_build_picture` (38 строк) в Veggies.
`my_scenes/my_robocasa_fridge_veggies.py` теперь `(AssistedGraspTask, BaseRoboCasaSimple)`
+ `FridgePictures(self, textures, width=0.3, front_distance=1.15)`; карточка гаснет
по времени в `evaluate()` — `self.fridge_pictures.update(self._cue_selection(),
self.elapsed_steps < self.PICTURE_STEPS)` — как у SeasonDish, а не переопределением
`step()`; поза робота берётся из `fridge_pictures.starts`, human-render камера
перенесена в саму сцену. `planners/myrobocasa_fridge_veggies_planner.py:200-201`
читает `fridge_pictures.home/starts` вместо удалённых `picture_center`/`robot_spawn_pos`
(`_pose_render_cameras` вызывается безусловно, без правки падал каждый эпизод).

Чем это измеряется (100 HF-сидов Veggies, одна машина, 16 воркеров, state):
до = 94/100, базовая линия из git-worktree на `cc97e84` воспроизведена сид-в-сид
(94/100, тот же список отказов), после = **95/100**; порт возвращает 5 сидов
(100049, 100111, 100123, 100139, 100145) и уносит 4 (100054, 100065, 100108, 100128),
пересечение — 100079. Сдвиг геометрии измерен точно: спавн `(4.6717, -1.8688)` →
`(4.6717, -1.9005)` (x и yaw побайтно те же, y −3.17 см — old считался от AABB
холодильника вместе с ручками, new — от фишки `pos + front*(size/2 + 6 мм)`), карточка
поднимается с z 0.875 на z 1.225 (+35 см — общая высота SeasonDish, выбранная потому,
что её видят обе камеры головы;helper поддерживает `z_offset`, так что recorded-высота
доступна аргументом, а не форком).

Последствие, которое надо знать: сцена Veggies больше не совпадает побайтно с
записанной в датасет (`d204c9f3` из `veggie/collection_provenance.json`); записанные
эпизоды не меняются (в них лежат пиксели и действия), но пересобрать их кодом этой
ветки уже нельзя — для этого остаётся `4119aa4`. `robots/fetch/extand_legacy.py` и
`robots/fetch/utils_legacy.py` при этом остаются: на них висит TakeItBack.

## Assisted grasp в CabinetSearch5: load-bearing (2026-11-06)

Проверено A/B на 100 HF-сидах cabinet_search5 (`profile_version 7`, сиды 7847000…),
`MIKASA_IK_BACKEND=mplib`, по 16 воркеров: с `assisted_grasp` как в профиле —
**99/100** (не проходит только 7847080, `missed`); с `assisted_grasp=False` —
**80/100** (20 `missed`). Расхождение сид-в-сид: 19, все одного вида — success → missed.
Механизм: закрытие створки ручкой (`planners/cabinet_retrieval_planner.py:1145
finish_by_the_handle` → `planners/cabinet_door_bimbo.py:813` `bar grasp`) держит штангу
только варкой: `held=True weld=2` с assisted grasp против `held=True weld=None` без
неё, и дальше в логах 38 строк `MISSED: the door did not close` (0 при AG) — пальцы
сходятся на штанге (`finger_gap=0.0262`), но при тяге дуги проскальзывают.
Гипотеза «BIMBO не хватает за шкаф, и варка там не нужна» измерением опровергнута:
`HAND_COLLIDES = True` у `CabinetSearchTask` остаётся.
Удалено из того же пункта: `utils/mikasa/assisted_grasp_legacy.py` (470 строк) —
копия привода, заведённая при вендоринге; импортёров у неё не было ни одного,
записанные legacy-сцены зовут `utils.mikasa.assisted_grasp` с `MIKASA_AG_LEGACY_DRIVE=1`.

## Один контракт на все задачи: реестр, раннер, профили (2026-12-09)

До этого дня у каждой задачи был свой способ запуска: пять планировщиков имели
`__main__` с несовместимыми флагами (`--seed` по умолчанию 3 у одного, 1000 у другого,
11 у третьего; `--assisted-grasp` то `store_true`, то `BooleanOptionalAction`), четыре
не имели командной строки вовсе, а `gym.make` в каждом `__main__` собирался по-своему —
то есть `python planners/X.py` и `scripts/collection_episode.py` запускали РАЗНЫЕ
среды (разные `sim_config`, `control_mode`, `assisted_grasp`).

Теперь источник правды один — `utils/task_registry.py` (`TaskSpec` + `TASKS`):
env id, класс сцены, модуль планировщика и его вход (`solve`/`planning`), профиль,
ключ датасета, `scene_idx`, `control_mode`, `sim_config`, `render_backend`,
`instruction_version`. `TASKS.collection.profile.TASKS` больше не отдельный список,
а `profile_tasks()` из реестра; `tests/test_task_registry.py` держит оба соответствия.

Командная строка — `planners/runner.py`, одинаковая для всех: `--seed`, `--scene-idx`,
`--control-mode`, `--obs-mode`, `--sim-backend`, `--render-mode`, `--video-dir`,
`--no-video`, `--trajectory-out`, `--log-dir`, `--log-freq`, `--max-steps`,
`--assisted-grasp/--no-assisted-grasp`, `--ik-backend`, `--ik-chain`, `--blind`,
`--debug`, `--vis`, `--info`, `--json`, `--list-tasks`. Один формат итоговой строки
(`task=... seed=... pinned=0|1 verdict=... success=... steps=...`) и коды выхода:
0 success, 1 missed, 2 usage, 3 ошибка, 4 no_plan, 5 truncated. `utils/test_planner.py`
принимает `--task` и берёт сцену/планировщик/дефолты из реестра.

Закреплённая задача (`pinned`) собирает среду через свой профиль — те же
`motion_parameters` и тот же шум, что у коллекции; `--control-mode`/`--sim-backend`
для неё запрещены, чтобы нельзя было незаметно уйти с записанного контракта.
Незакреплённая — из полей `TaskSpec` (и всегда в `control_mode` реестра: до 2026-12-09
раннер терял его и water_plants падал на `assert ... pd_joint_pos`, а
cabinet_retrieval выдавал `no_plan` на 84 шагах).

TakeItBack и Veggies получили профили (`legacy_task`), так что оба воспроизводимы и
через коллекцию. Шум у них теперь профильный, как у MIKASA-оракулов: `planning()`
принимает `waypoint_noise_seed`, `waypoint_noise_m`, `action_noise`, `noise_hold`,
`execution_noise_seed`, а константы модуля остались только дефолтом для голого
`python planners/...py`. `utils_legacy.py` стал реэкспортом `utils.py`: полная копия
различалась только отсутствием маршрутизации `IK()` через `ik_backend`, а её классы
никогда не создавались — все планировщики наследуют `robots/fetch/extand.py`, который
импортирует `robots.fetch.utils`.

Проверка — сравнение с baseline на тех же сидах (CPU, `MS_ASSET_DIR` с RoboCasa):
same_drawer 8250000 → 1076, depth_recall 7965000 → 2772, cabinet_search5 7847000 → 898,
season_dish 7700000 → 883, takeitback 400 → 1268, veggie 400 → missed@765,
my_robocasa 400 → missed@625, water_plants 400 → success@2807,
cabinet_retrieval 400 → success@547. `pytest tests utils/collection -m "not gpu_sim"`:
430 passed, 6 skipped (было 421).

Важное следствие: Veggies воспроизводится только в одиночном прогоне. Тот же сид 400
даёт missed@765 соло и success@2024, когда рядом крутятся ещё две симуляции, — это
тот же шум параллельного пула, что описан выше для TakeItBack/Veggies. Проверять
legacy-тройку (takeitback, veggie, my_robocasa) нужно последовательно; остальные
задачи коллекция и так гоняет параллельно.

Полная регрессия ветки: 24 эпизода на четырёх размеченных задачах (same_drawer
8250000-8250005, depth_recall 7965000-7965005, cabinet_search5 7847000-7847005,
season_dish 7700000-7700005) дают ВЕРДИКТ И ЧИСЛО ШАГОВ, совпадающие с develop
поэпизодно, включая единственный провал develop — season_dish 7700002 missed@374.

## Один солвер: `extand_legacy` удалён (2026-12-09)

`robots/fetch/extand_legacy.py` был подклассом `extand.py` с пятью переопределениями
(368 строк): `_from_abs`, `_hold_targets`, `turn_in_place`, `_plan_base_yaw`,
`follow_forward_path_w_refinement` плюс копия `move_to_pose_with_RRTConnect`. Решение
пользователя — оставить только базовый `extand`, а шум брать так же, как в сценах
SameDrawer (профиль/коллекция), а не из второго класса. Сделано:

* `follow_forward_path_w_refinement` в базовом классе снова применяет
  `_apply_execution_noise` к действию руки (в цикле и в refinement) — тождество при
  `action_noise == 0`, поэтому оракулы не меняются;
* `head_zero_on_hold = True` в трёх legacy-планировщиках (записанные тейпы парковали
  голову при движении тела); по умолчанию флаг остаётся `False`;
* шум TakeItBack/Veggies приходит аргументами `planning()` из профиля
  (`noise_seed_offset: 0`, `waypoint_noise_m: 0.05`, `action_noise: 0.001`,
  `noise_hold: 10`), `planners.runner.planner_kwargs` больше не различает
  `noise_owner`;
* `scripts/collection_episode.py` ставит `install_runtime` (Null/PlannerLogger), потому
  что legacy-планировщики зовут `add_step_observer`/`track_object`/`log_event`.

Что сместилось: вердикты тройки те же, длины эпизодов — нет. takeitback 400 —
success@1260 (было 1268), veggie 400 соло — missed@715 (было 765), my_robocasa 400 —
missed@497 (было 625). Причина — не шум, а сознательное ужесточение базового класса:
`turn_in_place` считает развёрнутый угол и выбирает достижимый кандидат по лимитам
`root_z_rotation_joint`, `_plan_base_yaw` отказывает за пределами лимитов, а stall
шва по отставанию руки включён только для `pd_joint_delta_pos` (в `pd_joint_pos` шаг
контроллера не ограничен 0.1 рад, и комментарий базового класса это объясняет).
Legacy-гейт был шире (`control_mode in COMPOSE_MODES`) — возвращать его не стали.

Записанные датасеты TakeItBack/Veggies после удаления воспроизводятся только из
коммита `4119aa4`; на ветке их эпизоды будут другими по числу шагов при том же
вердикте. Оракульные задачи не затронуты: same_drawer 8250000 → 1076 после правки,
`pytest tests utils/collection -m "not gpu_sim"` — 435 passed, 6 skipped.

## Повторы: одна реализация на каждую привычку (2026-12-10)

Второй проход — уже не по «одному контракту», а по телам функций: AST-сверка
(нормализованные сигнатуры + тела, докстринги срезаны) и шинглы по 8–12 строк.
После удаления `extand_legacy` почти всё, что оставалось, — мелкие привычки,
размноженные по файлам:

* `_np`/`_b`/`_f` (182 вызова `_np`) — теперь `utils/jsonable.to_numpy`
  (`as _np`), `info_flag`, `info_float`;
* `_yaw_quat` в трёх сценах — `utils/scene_utils.yaw_quat(random_yaw=...)`
  (DepthRecall — детерминированный ноль, две другие — случайный курс);
* пролог `_load_scene` у CabinetRetrieval и DepthRecall (фикстуры по полному
  стеблю, строгий резолв двери, exempt-биты ds_fetch) —
  `utils/scene_utils.load_pinned_kitchen(..., exempt_scope=)`;
* шесть `_restore_robot` (один и тот же абзац про то, почему нельзя верить
  `scene_builder.initialize`) — `utils/scene_utils.restore_fetch_rest(
  root_pose=None, qpos=None)`;
* `ACTION_REPEAT = 2` в двух оценщиках рядом с `CONTROL_FPS // POLICY_FPS` из
  `utils/collection/contract.py`, `CAMERAS` и `to_numpy` в
  `utils/evaluate_openpi.py` — импортируются из контракта и `utils/jsonable`;
* два одинаковых замыкания `grasp_offset` в Veggies —
  `_tcp_to_object_offset(agent, target)`.

Не тронуто сознательно: `say`/`fail` в шести планировщиках (у WaterPlants `say`
добавляет `t=elapsed_steps`, докстринги-примеры у остальных — документация),
`_default_sensor_configs → []` (одна строка), `utils/evaluate_dummy_policy.py` и
`utils/evaluate_openpi.py` (разные политики, разные env, общий только конверт —
абстракция дороже дубля), `tools/` (вне git).

Проверка — те же сиды, те же вердикты и шаги: same_drawer 8250000 → success@1076,
depth_recall 7965000 → success@2772, cabinet_search5 7847000 → success@898,
7847002 → success@4752, season_dish 7700000 → success@883, 7700002 → missed@374,
cabinet_retrieval 400 → success@547, water_plants 400 → success@2807.
`pytest tests utils/collection -m "not gpu_sim"` — 435 passed, 6 skipped.

Отдельное наблюдение: veggie 400 соло даёт то missed@715, то success@1816 без
всякой нагрузки — бистабильность эпизода, а не шум пула; в отчётах сидов её надо
писать парой.
