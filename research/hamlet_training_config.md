# HAMLET на нашем корпусе: результаты проверки на 1 GPU и рецепт для 4 GPU

Дата: 2026-11-02. Узел `gangway4` (1× H100 80GB, 192 ядра), ветка HAMLET `n1.5`, база
`nvidia/GR00T-N1.5-3B`, корпус `~/hamlet-v20` (6 задач, LeRobot v2.0).
Конфиги данных: `utils/policies/fetch_hamlet.py` (вариант C, группы разрешений).
Отклонения от авторов: `research/hamlet_dataset_deviations.md`.

## 1. Полная проверка на 1 GPU

Все прогоны — 1× H100, `--batch-size 8`, `--learning-rate 1e-5`, `--dataloader-num-workers 8`,
`torchcodec`, датасет `takeitback` (553 533 кадра), `--report-to tensorboard`.

| прогон | конфиг | шагов | loss (первая четверть → последняя) | скорость | итог |
|---|---|---|---|---|---|
| TCL | `FetchTclDataConfigPaperViews` | 200 | 0.609 → 0.076 | 4.32 шаг/с, 46 с | чекпоинт `checkpoint-200` |
| finetune (после TCL) | `FetchHamletDataConfigPaperViews` | 200 | 0.774 → 0.111 | 1.79 шаг/с, 112 с | `checkpoint-100/200` |
| vanilla | `FetchVanillaDataConfigPaperViews` | 20 | 0.413 (средний) | 0.69 шаг/с | ОК |

Что подтверждено по пунктам:

- **Оба этапа обучаются**: loss падает в 6–8 раз за 200 шагов, NaN нет.
- **Чекпоинты пишутся**: `checkpoint-100`, `checkpoint-200` — по **17 ГБ** каждый
  (два шарда safetensors + `optimizer.pt`), плюс верхнеуровневый `model.safetensors`.
- **Перенос момент-токенов TCL → finetune работает**:
  `[HAMLET] Loaded moment tokens from …/hamlet-verify-tcl/checkpoint-200: shape=(4, 2048)`.
- **Заморозки по статье**: в finetune `Tune backbone llm: False`, `Tune backbone visual: False`,
  `--freeze-moment-tokens` → в backbone нет обучаемых параметров, учатся action head
  (projector + DiT) и memory-трансформер.
- **LR-расписание верное**: старт 9.0e-6 (warmup 5 %), максимум 9.94e-6 (≈1e-5), к концу
  прогона 0 (косинус упирается в `max_steps`).
- **Оба режима данных работают**: `[0, -999]` (TCL, пары anchor/far), `[-48,-32,-16,0]`
  (finetune, K=4), `[0]` (vanilla).
- **Память**: перед обучением 7.6 ГБ (finetune, batch 1), 3.1 ГБ (TCL) — на 80 ГБ есть запас
  для батча 8–16 на GPU.
- **TCL-градиенты шумные**: `grad_norm` до 131 при батче 8 (контрастивный лосс на 8 примерах);
  финальный 35.7. При глобальном батче 64 будет заметно ровнее — это ещё один аргумент за 4 GPU.

Оговорки: 200 шагов — это проверка механики, а не сходимости. `train/loss` в tensorboard
усредняется логгером, поэтому «first/last quarter» считается по 5 точкам из 20.

## 1.1 Переход на «чанк 40 + stride 16», как в репо RoboMME

По умолчанию лаунчер N1.5 выводил stride истории из длины action-чанка
(`scripts/gr00t_finetune.py:302`: `stride = len(data_config_cls.action_indices)`), поэтому
чанк 16 давал stride 16, а чанк 40 дал бы stride 40 (окно 12 с вместо 4.8 с). В репо N1.6
это два независимых параметра (`MEMORY_STRIDE=16` при чанке 40).

Сделано:

- в `scripts/gr00t_finetune.py` добавлен `--memory-stride INT` (по умолчанию `None` — прежнее
  поведение), оригинал сохранён как `scripts/gr00t_finetune.py.orig-stride`;
- в `utils/policies/fetch_hamlet.py` чанк стал `action_indices = list(range(40))`;
- проверено смоуками по 3 шага (`~/logs/smoke_chunk40_ft.log`, `smoke_chunk40_tcl.log`):
  `[HAMLET] K-step batching: stride=16 window=48 delta_indices=[-48, -32, -16, 0]`,
  `Recreating action head with action_horizon 40 (was 16)` + `Copying weights from old action
  head (compatible dimensions)`, finetune loss 0.762, TCL loss 0.608, оба EXIT=0, TCL
  far-negative min gap = 40 (один чанк).
- потерь предобученных весов нет: единственная зависимость от горизонта — синусоидальное
  позиционное кодирование (без параметров), `future_tokens` — это `num_target_vision_tokens`.

## 2. Авторские гиперпараметры (бумага HAMLET §A.3, GR00T N1.5)

- finetune: **60 000 шагов, batch 32, LR 1e-5**, VLM и moment-токены **заморожены**
- TCL-инициализация: **≤30 000 шагов, batch 64, LR 1e-5**
- железо авторов: 4×A100 80GB, ≈16 ч finetune + ≈5 ч TCL на 2 GPU
- архитектура: `n_moment_tokens=4`, memory-трансформер **2 слоя**, block-causal,
  окно `K=4` момента, stride **16** шагов (= длине action-чанка), обусловливание `cross_attn`
- LR/оптимизатор/заморозки берутся из конфигурации бэкбона GR00T, отдельного рецепта для
  action-эксперта нет

Репозиторный вариант (N1.6, `run_scripts/robomme/train_hamlet_n1d6.sh`): `NUM_GPUS=4`,
`GLOBAL_BATCH_SIZE=32`, `MAX_STEPS=60000`, чекпоинт каждые 30 000, по умолчанию
**одностадийно** (момент-токены случайны), двухстадийно — через
`LOAD_MOMENT_TOKENS_FROM` + `FREEZE_MOMENT_TOKENS=1`.

## 3. Предлагаемый рецепт для 4×H100

Батч на устройство подобран так, чтобы глобальный совпал с бумагой (GA = 1).

**Стадия 1 — TCL**

```
--hamlet-mode tcl --data-config fetch_hamlet:FetchTclDataConfigPaperViews
--n-moment-tokens 4 --memory-num-layers 2 --mem-cond-type cross_attn --memory-type moment_token
--memory-stride 16                    # явный stride (патч лаунчера), чанк 40 => 16
--num-gpus 4 --batch-size 16          # 16 × 4 = 64, как в статье
--learning-rate 1e-5 --max-steps 30000 --save-steps 5000
--dataloader-num-workers 8 --report-to tensorboard
```

**Стадия 2 — finetune (после TCL)**

```
--hamlet-mode finetune --data-config fetch_hamlet:FetchHamletDataConfigPaperViews
--load-moment-tokens-from <tcl>/checkpoint-XXXXX --freeze-moment-tokens
--memory-window 4 --memory-stride 16 --n-moment-tokens 4 --memory-num-layers 2
--num-gpus 4 --batch-size 8           # 8 × 4 = 32, как в статье
--learning-rate 1e-5 --max-steps 60000 --save-steps 10000
--dataloader-num-workers 8 --report-to tensorboard
```

Что оставляем дефолтным (это «конфигурация бэкбона» по статье): `weight_decay=1e-5`,
`warmup_ratio=0.05`, `gradient_accumulation_steps=1`, `tune_llm=False`, `tune_visual=False`,
`tune_projector=True`, `tune_diffusion_model=True`.

**Оценка времени по нашим замерам**

Измерено на 1 GPU: TCL — 34.5 сэмпла/с, finetune — 14.3 сэмпла/с (в 2.4 раза медленнее,
потому что история K=4 требует декодировать 4 кадра × 2 вида вместо одного).

| стадия | сэмплов всего | 1 GPU | 4 GPU (масштаб ≈3.5×) |
|---|---|---|---|
| TCL, 30k шагов × global 64 | 1.92 М | ≈15.5 ч | ≈4.5–6 ч |
| finetune, 60k шагов × global 32 | 1.92 М | ≈37 ч | ≈11–15 ч |

Авторские ≈16 ч на 4×A100 (finetune) + ≈5 ч TCL — тот же порядок, так что оценки сходятся.

**Диск**: 17 ГБ на чекпоинт (с оптимизатором) → 6 чекпоинтов finetune ≈ 100 ГБ на прогон.
NFS на `gangway` держит 2.1 ТБ свободными, но при 4 GPU писать часто не стоит.

**Риски, которые надо держать в голове**

1. Узкое место — не GPU, а декод: 4 GPU × 8 воркеров = 32 процесса читают mp4 с NFS.
   Первый замер на 4 GPU делать по 100 шагам, при `s/step` хуже ожидаемого — поднять
   `--dataloader-num-workers` до 12–16 на GPU.
2. Под вытесняемый (мы уже теряли `/tmp`): чекпоинт каждые 5–10k шагов, всё в `$HOME`.
3. `--freeze-moment-tokens` — вариант по статье; репозиторный скрипт N1.5 идёт с
   `--no-freeze-moment-tokens` (момент-токены дообучаются). Если захотим сравнить с их
   лаунчером — это отдельный прогон, разница только в этом флаге.
4. Чанк действий у нас **40**, как в RoboMME-конфиге авторов; stride истории задан явно
   (`--memory-stride 16`) и совпадает с `--execution-horizon 16` при оценке. Проверено:
   чанк 40 заставляет лаунчер пересоздать action head, но веса копируются полностью
   (`Copying weights from old action head (compatible dimensions)`) — горизонт у DiT
   безпараметрический (синусоидальный), потерь предобученных весов нет.

## 5. Переход на GR00T N1.6 (путь репозитория HAMLET, ветка `main`)

Решение: обучаем на **N1.6** — там ровно то, что на N1.5 пришлось патчить, уже есть нативно
(`run_scripts/robomme/train_hamlet_n1d6.sh:28` `MEMORY_STRIDE=16`, `:54 --memory-stride`,
`gr00t/configs/data/robomme_config.py:28` `delta_indices=list(range(40))`).
N1.5-путь (venv `venv-hamlet`, `~/hamlet-n15`, патч лаунчера) остаётся проверенным фолбэком.

| | N1.5 | N1.6 |
|---|---|---|
| окружение | `~/venv-hamlet`, python 3.11, torch 2.5.1+cu124, flash-attn 2.7.1.post4 (сборка из исходников) | `~/venv-hamlet-n16`, **python 3.12**, torch 2.7.1+cu128, flash-attn 2.7.4.post1 (готовое колесо cp312) |
| база | `~/models/GR00T-N1.5-3B` | `~/models/GR00T-N1.6-3B` (2 шарда, 6.2 ГБ) |
| вход | `scripts/gr00t_finetune.py`, `--data-config module:ClassName` | `gr00t/experiment/launch_finetune.py` под `torchrun`, `--modality-config-path <файл>` |
| конфиг | `utils/policies/fetch_hamlet.py` (обход разных разрешений камер) | `utils/policies/fetch_n16_config.py`; разрешения унифицируются центрально (`DataConfig.image_target_size = [224,224]`) |
| темп | 1 GPU, batch 8: finetune 1.79 шаг/с | 1 GPU, batch 2: steady state ≈3.8 шаг/с (0.27 с/шаг), разогрев ≈95 с |

Что пришлось починить в N1.6-окружении:

1. `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4` — N1.6 пинит `numpy==1.26.4`,
   а uv поставил `pyarrow 26.0.0`. Поставлен `pyarrow==17.0.0`.
2. `AssertionError: Key human.action.task_description not found in language modality` —
   наш `meta/modality.json` называл аннотацию `human.task_description`. Переименовано в
   `human.action.task_description` (как у авторов) во всех 6 задачах и в
   `tools/convert_v30_to_v20.py:88`. Видео/паркеты не трогали.
3. `OSError: [Errno 16] Device or resource busy: .../tmp/pymp-*` при `TMPDIR=$HOME/tmp` (NFS) —
   для обучения `TMPDIR=/dev/shm` (память контейнера, ничего не теряем при перезапуске пода);
   данные, чекпоинты и кеши остаются в `$HOME`.

Проверено на 1 GPU (`~/logs/n16_smoke_ft.log`, `n16_tput.log`, `n16_smoke_tcl.log`):

- finetune 3 шага: `[HAMLET] K-step batching: stride=16 window=48 delta_indices=[-48, -32, -16, 0]`,
  `HAMLET keys missing from checkpoint (re-initializing): ... memory_transformer.*, backbone.moment_tokens`,
  loss 1.347, EXIT=0;
- finetune 20 шагов: loss 1.227 → 1.166, `train_runtime` 142 с, steady state 3.8 шаг/с (batch 2);
- TCL 3 шага: `[HAMLET-TCL] video delta_indices = [0, -999]`, `Gr00tN1d6TCLHead` создан, EXIT=0.

**Открытое наблюдение по TCL**: `train_loss 0.0` уже на первых шагах при batch 2. Лосс —
бинарный `cross_entropy([sim_anchor_positive, sim_anchor_negative]/tau, 0)`
(`gr00t/model/gr00t_n1d6/tcl_head.py:84-86`), и наши негативы (кадр на расстоянии ≥ одного
чанка) визуально слишком легко отличимы от якоря. На глобальном батче 64 это надо перепроверить;
если останется 0 — стадия TCL бесполезна и берём одностадийный рецепт репозитория
(по умолчанию `FREEZE_MOMENT_TOKENS=0`, момент-токены учатся вместе с политикой).

**Команды для 4 GPU (N1.6)** — после того как под освободится:

```
# стадия 1 — TCL
DATASET_PATH=$HOME/hamlet-v20/takeitback MODALITY_CONFIG=$HOME/fetch_n16_config.py \
K=4 MEMORY_STRIDE=16 NUM_GPUS=4 GLOBAL_BATCH_SIZE=64 MAX_STEPS=30000 SAVE_STEPS=5000 \
bash run_scripts/robomme/train_hamlet_n1d6.sh   # hamlet-mode надо выставить в tcl

# стадия 2 — finetune
LOAD_MOMENT_TOKENS_FROM=<tcl>/checkpoint-XXXXX FREEZE_MOMENT_TOKENS=1 \
NUM_GPUS=4 GLOBAL_BATCH_SIZE=32 MAX_STEPS=60000 SAVE_STEPS=10000 \
bash run_scripts/robomme/train_hamlet_n1d6.sh
```

Дефолты лаунчера, которые надо переопределить явно: `--learning-rate` (у N1.6 дефолт 1e-4,
нам нужен 1e-5 по статье), `--max-steps` (дефолт 10 000), `--save-steps`.
