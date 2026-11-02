# Гиперпараметры запуска HAMLET на GR00T N1.6: происхождение и расхождения

Документ фиксирует **каждое** число, с которым мы запускаем обучение, и его источник.
Правило: если число взято из кода авторов — указан файл и строка; если из статьи — раздел;
если это наше решение — написано «наше решение» и причина.

- Дата: 2026-11-02
- Ветка репозитория: `feature/hamlet-gr00t-n16`
- Код HAMLET: `third_party/hamlet` @ `63b40557503e32dd93baebb24923e8ebf42121ef` (ветка `main`, GR00T **N1.6**)
- Базовая модель: `nvidia/GR00T-N1.6-3B`
- Данные: `~/hamlet-v20` (LeRobot **v2.0**, 6 задач, 6000 эпизодов, 5 308 563 кадра, 10 Гц, 122 ГБ)

## 1. Источники

| № | Источник | Что из него берём |
|---|---|---|
| S1 | `run_scripts/robomme/train_hamlet_n1d6.sh` (строки 19–33, 39–58) — официальный лаунчер авторов под RoboMME | GPU, global batch, grad accum, шаги, чекпоинты, K, stride, число момент-токенов, слои, тип обусловливания, режим |
| S2 | `gr00t/configs/finetune_config.py` (строки 90–191) — дефолты, которые лаунчер **не** переопределяет | learning rate, weight decay, warmup, grad accum, workers, `episode_sampling_rate`, `num_shards_per_epoch`, `tcl_tau`, `memory_stride`, `freeze_moment_tokens` |
| S3 | `gr00t/configs/data/robomme_config.py` (строки 24–40) — модальность авторов под RoboMME | длина чанка действий 40, имена ключей, `ActionConfig(ABSOLUTE, NON_EEF)` |
| S4 | `gr00t/experiment/launch_finetune.py` (строки 108–140) — как лаунчер включает историю | механика K/stride и режима TCL, предупреждение про `--freeze-moment-tokens` без чекпоинта |
| S5 | Статья HAMLET, §A.3 (через `research/BASELINES_PARAMS.md`, §5.2 и §11) | числа для стадии TCL: ≤30 000 шагов, global batch 64, lr 1e-5; что замораживается на finetune |
| S6 | Наши замеры на 1×H100 (`~/logs/n16_smoke_ft.log`, `n16_tput.log`, `n16_smoke_tcl.log`) | фактические s/step и проверка, что стадии стартуют и учатся |

## 2. Значения

### 2.1 Стадия 1 — TCL (инициализация момент-токенов)

| Параметр | Значение | Источник | Комментарий |
|---|---|---|---|
| режим | `--hamlet-mode tcl` | S4:129-140 | переписывает `video.delta_indices` в `[0, -999]` |
| global batch | 64 | S5 | в репозитории **своего скрипта для TCL нет**, берём из статьи |
| grad accumulation | 1 | S2:99 (дефолт) | эффективный batch 64 = 64 |
| learning rate | **1e-4** | S2:96 (дефолт) | отличается от статьи (1e-5) — см. D8 |
| max steps | 30 000 | S5 | статья: «не более 30 000», early stop по валидации |
| save steps | 5 000 | наше решение | чекпоинт ≈17 ГБ, под вытесняемый |
| что обучается | `moment_to_repr`, `backbone.moment_tokens`, `memory_transformer` | S5 + `gr00t/model/gr00t_n1d6/tcl_head.py:31-86` | VLM и action head заморожены |
| лосс | `cross_entropy([sim(a,p), sim(a,n)]/tau, 0)` | `tcl_head.py:84-86` | tau = 0.07 (S2:191) |
| негатив | кадр той же траектории на расстоянии ≥ одного чанка (40 кадров) | S3 + `gr00t/data/dataset.py` (ветка N1.5) | кросс-эпизодной утечки нет |

### 2.2 Стадия 2 — finetune (основной прогон)

| Параметр | Значение | Источник |
|---|---|---|
| GPU | 4 | S1:19 |
| global batch | 32 | S1:20 |
| grad accumulation | 1 | S1:21 |
| learning rate | 1e-4 | S2:96 (лаунчер не переопределяет) |
| weight decay | 1e-5 | S2:130 |
| warmup ratio | 0.05 (3000 шагов из 60 000) | S2:133 |
| max steps | 60 000 | S1:22 |
| save steps | **10 000** | наше решение (в S1:23 → 30 000), см. D6 |
| K (окно истории) | 4 | S1:27 |
| memory stride | 16 | S1:28 — «равен `n_action_steps` при оценке» |
| n moment tokens | 4 | S1:29 |
| memory layers | 2 | S1:55 |
| mem cond type | cross_attn | S1:30 |
| memory type | moment_token | S1:31 |
| hamlet_mode | finetune | S1:51 |
| freeze_moment_tokens | 0 (одностадийно) | S1:33 |
| tcl_tau | 0.07 | S2:191 |
| episode_sampling_rate | 0.1 | S2:139 |
| num_shards_per_epoch | 100 000 | S2:142 |
| dataloader workers | **8 на процесс** | наше решение (в S2:93 дефолт 2), см. D7 |
| TMPDIR | `/dev/shm` | наше решение, см. D11 |

Что при этом обучается (дефолты модели, S2): `tune_llm=False`, `tune_visual=False`,
`tune_projector=True`, `tune_diffusion_model=True`, `tune_vlln=True`,
`tune_top_llm_layers=4`, `max_state_dim=128`, `max_action_dim=128`, `use_relative_action=True`.

### 2.3 Данные, чанк, оценка

| Параметр | Значение | Источник |
|---|---|---|
| чанк действий | `delta_indices = list(range(40))` | S3:28 |
| воплощение | `EmbodimentTag.NEW_EMBODIMENT` (`new_embodiment`) | S3 + `gr00t/configs/data/embodiment_configs.py` |
| видео-ключи | `image`, `wrist_image`, `side_image` | наше, см. D1 |
| state-ключи | `single_arm`, `gripper`, `base_motion`, `torso` (12 значений) | наше, см. D2 |
| action-ключи | те же + `control_mode` (13 значений), все `ABSOLUTE`/`NON_EEF` | наше, см. D3 |
| язык | `annotation.human.action.task_description` → `original_key: task_index` | S3 + `meta/modality.json` |
| нормализация | `min_max` для state и action | `utils/policies/fetch_n16_config.py` |
| оценка | 50 эпизодов, `n_action_steps 16`, `max_ep_steps 1300`, seed 6 | `run_scripts/robomme/eval_n1d6_robomme.sh:24-31` |

## 3. Расхождения

| № | Что | У авторов (RoboMME) | У нас | Почему |
|---|---|---|---|---|
| D1 | Камер | 2 (`front_view`, `wrist_view`) | 3 (`image` 256², `wrist_image` 128², `side_image` 256²) | у нас три камеры в корпусе; N1.6 центрально приводит всё к 224² (`DataConfig.image_target_size`), обход разрешений не нужен |
| D2 | Состояние | 8 (`joint_position` 7 + `gripper` 1) | 12 (рука 7 + гриппер 1 + база 3 + торс 1) | наш робот — мобильная база с торсом |
| D3 | Действие | 8, абсолютные суставы | 13 (`pd_joint_pos`): 7 + 1 + 3 + 1 + `control_mode` | контракт `ds_fetch` (`utils/collection/profile.py:145`) |
| D4 | Частота | 20 Гц → stride 16 = 0.8 с | 10 Гц → stride 16 = **1.6 с** | корпус записан на 10 Гц; окно истории в шагах совпадает, в секундах — вдвое шире |
| D5 | Корпус | 2 задачи, ~0.8 М кадров | 6 задач, 5 308 563 кадра | 60 000 × 32 = 1.92 М сэмплов ≈ 0.36 прохода по данным (у авторов — несколько эпох) |
| D6 | save_steps | 30 000 | 10 000 | под вытесняемый: теряли `/tmp` целиком; 17 ГБ на чекпоинт |
| D7 | dataloader workers | 2 на процесс (8 на 4 GPU) | 8 на процесс (32) | 5.3 М кадров на NFS; на 1 GPU при 8 воркерах узкое место — не CPU |
| D8 | lr стадии TCL | дефолт 1e-4 (в статье 1e-5) | 1e-4 | сознательно следуем коду: цель — воспроизвести реализацию, а не текст; при желании меняется одной строкой |
| D9 | Скрипт TCL | в репозитории отсутствует | мы задаём batch 64 из статьи | в S1 TCL упомянут только комментарием (строки 8–9) |
| D10 | Кодек видео | исходный (RoboCasa) | H.264 **all-intra**, `yuv420p`, crf 18 | 4 seek'а на камеру: при обычном GOP декодировалось бы ~80 кадров вместо 4; `yuv444p` источника не берут аппаратные декодеры |
| D11 | Окружение | — | `pyarrow==17.0.0`, `TMPDIR=/dev/shm`, ключ аннотации `human.action.task_description` | `pyarrow 26` несовместим с `numpy 1.26.4`; NFS не даёт удалять сегменты `multiprocessing`; авторское имя ключа |
| D12 | Стадийность | одностадийно (момент-токены учатся с нуля) | сначала TCL, затем finetune с `LOAD_MOMENT_TOKENS_FROM` + `FREEZE_MOMENT_TOKENS=1` | так в статье; если TCL вырождается — откат на одностадийный рецепт S1 |

## 4. Проверка перед полным прогоном

Сделано на 1×H100 (batch 2, takeitback):

- finetune 3 шага: `[HAMLET] K-step batching: stride=16 window=48 delta_indices=[-48, -32, -16, 0]`,
  память инициализирована (`memory_transformer.*`, `backbone.moment_tokens`), loss 1.347;
- finetune 20 шагов: loss 1.227 → 1.166, `train_runtime` 142 с, steady state ≈3.8 шаг/с;
- TCL 3 шага: `[HAMLET-TCL] video delta_indices = [0, -999]`, `Gr00tN1d6TCLHead` создан;
- чанк 40 принимается: `Recreating action head with action_horizon 40 (was 16)` +
  `Copying weights from old action head (compatible dimensions)` — горизонт DiT
  непараметрический, предобученные веса не теряются.

Не проверено: масштабирование на 4 GPU и поведение 32 воркеров на NFS → перед полным
прогоном делаем замер на 100 шагов.

## 5. Открытые вопросы

1. **TCL-лосс равен 0.0 с первых шагов** при batch 2: наши негативы (кадр дальше чанка)
   визуально слишком легко отличимы от якоря. Проверить на global batch 64; если остаётся
   ноль — стадия TCL не даёт сигнала, и берём одностадийный рецепт репозитория (D12).
2. **lr стадии TCL**: 1e-4 (код) против 1e-5 (статья) — D8.
3. **10 Гц** (D4): окно истории в секундах вдвое шире авторского; на итоговые числа
   влияет, на порядок сравнения вариантов — нет.
