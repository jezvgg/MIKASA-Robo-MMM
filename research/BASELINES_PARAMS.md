# Параметры бейзлайнов: обучение, файнтюн, оценка

Отчёт по параметрам, необходимым для воспроизведения: π0.5, FrameSamp+Modul, TokenDrop+Modul,
HAMLET, MemER, MemoryVLA (+ справочно сам PonderPounce и «общий рецепт» RoboMME).

Правило отчёта: каждое число имеет указатель на источник — секцию/таблицу статьи или файл репозитория.
Где авторы значение не публиковали — так и написано, ничего не додумано.
Две разные вещи различаются явно: **(а) как авторы бейзлайна обучали свой метод** и
**(б) как авторы RoboMME/PonderPounce переобучали этот бейзлайн под RoboMME** — для сравнения на одном стенде
важна именно (б).

Сокращения: `chunk` = длина предсказываемого чанка действий при обучении; `exec` = сколько шагов чанка
исполняется открытым циклом до перепланирования; `gbs` = глобальный батч; `proprio` = подаются ли
собственные проприоцептивные состояния робота.

---

## 1. Сводная таблица общих параметров

| Бейзлайн | База / размер | Режим обучения (SFT/FFT/LoRA, заморозки) | chunk / частота | proprio | Камеры (вход) | Action space / dim | Batching: GA / микро × GPU → **eff. batch** | Шаги | LR | Оптимизатор / расписание | GPU (кол-во и тип) | Время | Источник |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **π0.5** (авторы, оригинал) | PaliGemma VLM + action expert ≈300M, всего ≈3.2B | **SFT** (flow matching + FAST-CE, α=10); **FFT** всей модели; SigLIP заморожен в openpi-рецепте; LoRA нет | H=49 (50 действий), 10 шагов денойзинга / 50 Гц | **ON** — состояние (суставы, гриппер, лифт торса, скорость базы) как дискретные текстовые токены | 3 на low-level (2 запястья + фронтальная), 4 на high-level | 18–19D (2 руки + база + торс) | GA в конфиге **нет** (`batch_size=32` на девайс); число GPU не указано → **32 × N_GPU** | 280k + 80k | не указан | AdamW; Beta(1.5,1) по τ, s=0.999 | не указано | — | arXiv:2504.16054 §III–IV, App. B; `openpi/.../config.py:506` |
| **π0.5 на RoboMME** | π0.5 base | **SFT** (flow matching); FFT VLM- и action-эксперта; SigLIP ViT заморожен (токены закешированы); LoRA нет | 20 → 16 / 20 Гц | **OFF** | 2 (front + left wrist), 256×256, 512 виз. токенов | joint-space, 8D | **GA нет** / 16 × 4×A40 → **64** | 80 000 | 5e-5 constant | AdamW 0.9/0.95, wd 0, clip 1.0, **warmup 4 000 (5 %, Table 7; в released-коде 10 000)**, EMA 0.999 | 4×A40 (FSDP) | ~3 дня | RoboMME §B.2.3, Table 6 |
| **FrameSamp+Modul** | π0.5 base + память (≈80M) | **SFT**; FFT VLM-эксперта, action-эксперта и модуля памяти; SigLIP заморожен; LoRA нет | 20 → 16 / 20 Гц | OFF | front-view только для памяти; политика — 2 камеры | joint-space 8D | **GA нет** / 16 × 4×A40 → **64** | 80 000 | 5e-5 constant | то же | 4×A40 | 3–4 дня | RoboMME Table 6, §B.2.1–B.2.3 |
| **TokenDrop+Modul** | π0.5 base + память (≈80M) | **SFT**; то же | 20 → 16 / 20 Гц | OFF | front-view только | joint-space 8D | **GA нет** / 16 × 4×A40 → **64** | 80 000 | 5e-5 constant | то же | 4×A40 | 3–4 дня | RoboMME Table 6, §B.2.1 |
| **HAMLET** (авторы, бумага) | GR00T N1.5 (3B) — основной; CogACT — вторичный | **SFT** + предварительный **TCL** (self-supervised инициализация moment-токенов, не RL); GR00T: FFT диффузионной головы, **VLM и moment-токены заморожены**; CogACT: VLM обучается; LoRA нет | родной чанк бэкбона (~16 у N1.5) / RoboCasa, LIBERO | **ON** (GR00T потребляет state) | 2 (front + wrist) | родной для бэкбона (внутр. ширина 32 с маской; RoboCasa — joint + гриппер) | **GA=1** (флаг `gradient_accumulation_steps` есть) / 8 × 4×A100 → **32** (TCL: 64) | 60 000 (+TCL ≤30 000) | 1e-5 | штатный оптимизатор бэкбона | 4×A100 80GB | ≈16 ч + ≈5 ч TCL | arXiv:2510.00695 App. A.3 |
| **HAMLET на RoboMME** (репо) | GR00T N1.6-3B | **SFT**, single-stage (TCL выключен); FFT diffusion-головы + проектора/VLLN, VLM заморожен, **moment-токены обучаются** (`FREEZE_MOMENT_TOKENS=0`); LoRA нет | 40 → 16 / 20 Гц | **ON** (joint_position + gripper_position) | 2 (front_view, wrist_view) | абсолютный joint, 8D | **GA=1** (`GRAD_ACCUM`, 2 при K=8) / 8 × 4 GPU → **32** | 60 000 | штатный N1.6 | `adamw_torch`, bf16, clip 1.0, ZeRO-2 | 4×GPU | ≈11 ч (vanilla ≈6 ч) | `run_scripts/robomme/train_hamlet_n1d6.sh`, `training_config.py` |
| **MemER** (авторы) | high: Qwen2.5-VL-7B; low: π0.5 (DROID) | **SFT** (high — CE по сабтаскам/ключевым кадрам, low — flow matching); high: FFT LLM, **vision encoder + проекция заморожены**, + **model merging** θ=(1−α)θ_pre+αθ_ft, α=0.8; low: FFT π0.5-DROID; **LoRA нет** | high 0 (текст); low 15 → 8 / low 15 Гц, high ≈1 Гц | OFF | ZED (обзор) + miniZED (запястье), 320×180 | EEF-дельты + гриппер (DROID/π0.5-DROID) | GA не указано / разложение неизвестно → **eff. 256 (high) / 128 (low)** | 4 500 / 18 000 | не указан | AdamW 0.9/0.999 (high), 0.9/0.95 (low), wd 0, clip 1.0, cosine, warmup 0.05 / 0.033 | H200 (96 + 48 GPU-ч) | — | arXiv:2510.20328 Tables 4–5, §4 |
| **MemER** (репо, Qwen3-VL) | Qwen3-VL-4B high + π0.5-DROID low | **SFT**; FFT LLM (`tune_mm_llm=True`), **vision tower + merger заморожены**; LoRA нет | low 15 → 8 / — | OFF | — | — | **GA=8** / 8 × 2×B200 → **128** | 1 500 (15 эпох) | 6e-5, cosine, warmup 0.05 | AdamW, wd 0, clip 1 | 2×B200 | — | `memer/TRAINING_QWEN3VL.md` |
| **MemER на RoboMME** | Qwen3-VL-4B (+LoRA) как генератор сабтасков + GroundSG-политика | **SFT**; high: **LoRA r=16, α=32** (ms-swift) поверх замороженной базы; low: FFT GroundSG-политики | low 20 → 16 / 20 Гц | OFF | front-view для VLM | joint-space 8D | GA не указано / неизвестно → **48 (VLM) / 64 (политика)** | 2 эпохи / 80 000 | 1e-4 / 5e-5 | ms-swift + DeepSpeed ZeRO-2; политика — как π0.5 | 4×A40 | — | RoboMME Table 5–6, §5.1 |
| **MemoryVLA** (авторы, MIKASA) | OpenVLA-7B prismatic (DINOv2+SigLIP) + DiT-L | **SFT** (диффузия + CE); **FFT** всей модели (VLM + DiT + память); LoRA нет | 16 / 10 Гц | **OFF** (явно: без wrist и без proprio) | 1 (третье лицо) | Δ EEF | **GA нет** (`gbs = per_device × world`) / 32 × 8×A100 → **256** | 20 000 | 2e-5 | AdamW, clip 1.0, FSDP | 8×A100 | — | arXiv:2508.19236 §4, Table 8; `train.py` |
| **MemoryVLA на RoboMME** | Prismatic VLM + DiT-L (24 слоя, 1024, 16 голов) | **SFT**; FFT; LoRA нет | 16 / 20 Гц | OFF | 2 камеры | EEF-space, 7D | **GA нет** / 32 × 2×H200 → **64** | 160 000 | 2e-5 constant | AdamW 0.9/0.999, wd 0, clip 1.0 | 2×H200 (FSDP) | — | RoboMME Table 9 |
| **PonderPounce** (справочно) | Ponder: MLLM 0.8B/9B; Pounce: π0.5-policy | **SFT**; SigLIP заморожен, PaliGemma LM + action expert FFT; Ponder — полный файнтюн, **без LoRA** (в т.ч. RoboCasa-DC) | 20 (сим) / 30 (реальный) / 20 Гц плейбек, Ponder ≈1 Гц | ON для Pounce (где поддерживается) | 2 (front+wrist) в симе; 2 RGB на ALOHA | joint 8D (сим), 7D (реальный) | GA не указано / 8 × 4 → **32** | 4 320 / 4 000 | 2e-5 / 1e-5 | AdamW, clip 1.0, 100 warmup, constant | H100 (инференс) | — | arXiv:2608.24115 §IV-A |

Режим обучения, gradient accumulation и effective batch включены в основную таблицу (столбцы «Режим обучения» и «Batching»); детали, потраченные сэмплы и ловушки — в §11.

Дополнительные общие параметры, которые легко упустить:

| Параметр | π0.5 | FrameSamp/TokenDrop+Modul | HAMLET | MemER | MemoryVLA |
|---|---|---|---|---|---|
| Длина эпизода (среда) | RoboMME: сотни – >1000 шагов, средняя ≈481 (770k/1600); cap оценки 1300 | то же | то же (cap 1300), RoboCasa/LIBERO — свои | реальный робот 15 Гц, длина не нормирована | MIKASA: короткие эпизоды (в нашем датасете аналог 60–90 кадров); LIBERO ≤520 |
| Нормализация действий | q01/q99 | q01/q99 | штатная GR00T (min-max по датасету) | штатная π0.5 | min-max (в отличие от q1/q99 у остальных на RoboMME) |
| Кол-во видов в наблюдении | 2 камеры ×1 кадр, 512 виз. токенов | 2 камеры; память — только front | 2 вида | 2 (обзор + запястье) | 1 |
| Языковой контекст | task + subgoal (дискретный state как текст) | task prompt | task description | сабтаск от high-level VLM | инструкция |
| Точность | bf16 | bf16 | bf16 | bf16 | bf16 |
| Оценка | 50 эпизодов/задача × 3 сида × 3 последних чекпоинта (RoboMME) | то же | 50 эпизодов/задача, seed 6 (репо) | 3 прогона (RoboMME) | как в RoboMME |

---

## 2. π0.5

**Источники:** arXiv:2504.16054 (§III–IV, App. B); открытая реализация — `openpi` (конфиги `pi05_base`, `pi05_droid`).

### 2.1 Авторские параметры (оригинал)
- Архитектура: VLM-бэкбон PaliGemma + отдельный «action expert» ≈300M; всего ≈3.2B параметров (RoboMME §B.2.2 приводит 3.2B и 576 obs-токенов: 512 визуальных из двух изображений + 64 языковых).
- Двухстадийное обучение: 280 000 шагов на дискретных FAST-токенах, затем 80 000 шагов пост-обучения с flow-matching и action-экспертом, α = 10.0 для текстовой части лосса.
- Action horizon H = 49 (чанк из 50 действий), на инференсе 10 шагов денойзинга; управление 50 Гц.
- Проприоцепция **включена**: `q_t` (углы суставов, поза гриппера, поза лифта торса, скорость базы) дискретизуется и подаётся как текстовые токены (в openpi — `discrete_state_input=True`).
- Данные: ≈400 часов мобильной манипуляции + кросс-эмбоудинг данные + веб-данные + вербальные инструкции.
- Размер батча, число GPU и железо в статье **не приводятся** (в openpi по умолчанию 32 сэмпла/девайс, FSDP).
- Отбор τ: `p(τ)=Beta((s−τ)/s; 1.5, 1)`, `s = 0.999`; пост-обучение только на успешных эпизодах короче порога.

### 2.2 Как π0.5 обучали авторы RoboMME (для сравнения на стенде)
RoboMME §B.2.3 + Table 6:
- база `π0.5 base`; chunk 20, при оценке исполняются первые 16;
- joint-space (8D: 7 суставов + гриппер), **proprioception = False** (авторы RoboMME явно пишут, что proprio «не даёт выигрыша»);
- 80 000 шагов, батч 64, LR 5e-5 **constant**, **warmup 4 000 (5 % от 80 000, Table 7; released `config.py:570-619` ставит 10 000)**, AdamW (β1 0.9, β2 0.95, wd 0), clip 1.0, EMA 0.999;
- SigLIP ViT заморожен, визуальные токены предвычислены и закешированы; обучаются VLM-эксперт и action-эксперт;
- 4×A40, FSDP, ≈3 дня.
- Тот же чекпоинт используется как «π0.5 + past actions» (вход — история действий) — 19.73% против 17.93% у чистого π0.5 (RoboMME Table 3).

### 2.3 Наш репозиторий (для сверки)
`vla/TRAINING_DEVIATIONS.md`: полный файнтюн от `pi05_base`, 30 000 шагов, gbs 128, FSDP на 4×H100, SigLIP заморожен, `action_horizon=10`, перепланирование каждые 5 шагов, 3 камеры (left base / fetch_hand / right base) в стеке 192×576, 13D действия, `discrete_state_input=True`.
Расхождение: у авторов 80k шагов и батч 64 → 5.12M сэмплов; у нас 30k × 128 = 3.84M.

---

## 3. FrameSamp+Modul (лучший перцептивный вариант RoboMME, 44.51%)

**Источники:** RoboMME arXiv:2603.04639v3 §4, §5.1, §A.2.2, §B.2.1–B.2.3, Table 6; код `github.com/RoboMME/robomme_policy_learning`.

### 3.1 Общий рецепт (совпадает с π0.5 на RoboMME)
80 000 шагов, батч 64, LR 5e-5 constant, **warmup 4 000 (5 %; в released-коде 10 000)**, AdamW 0.9/0.95 wd 0, clip 1.0, EMA 0.999, chunk 20 → exec 16, joint-space 8D, proprio OFF, SigLIP заморожен + кеш токенов, 4×A40 (3–4 дня).

### 3.2 Частные параметры памяти
- Бюджет памяти фиксирован: **B = 512 токенов** для всех memory-вариантов (нулевой padding, если меньше).
- Используется **только front-view** (V = 1) как источник памяти.
- Кадр: SigLIP2 (16×16 = 256 токенов) → **MaxPool до 4×4 = 16 токенов** на кадр.
- **N = 32 равномерно выбранных кадра** из истории (`EvenSample`), т.е. N = B / P·V.
- Каждый токен получает **M-RoPE** позиционное эмбеддинг (768-мерный) и линейно проецируется в ширину механизма: 1024 для Modul (2048 для Context).
- **Modul** = feature-wise модуляция внутри action-эксперта: на каждом слое `Attn_mod(Q=s̃, K=M, V=M)` → MLP → (γ, β) → AdaLN поверх Norm; **1 KV-голова, head dim 256, ширина 1024, ≈80M доп. параметров**, инициализация «identity» (нулевой выход).
- Обучение только VLM-эксперта, action-эксперта и параметров памяти.
- Результат: 44.51% (1× данные), 57.88% (9× данные), реальный робот 40.67% (PonderPounce Table II, Table VI).
- В PonderPounce тот же бейзлайн обучался 80k шагов (frame-based), на реальном роботе — chunk 30.

### 3.3 Что нужно знать для воспроизведения
- Память строится по кадрам *исполнения*; на обучении каждый сэмпл — случайный таймстеп случайного эпизода.
- Для видео-обусловленных задач (RoboMME Imitation) в память попадают и кадры демонстрации.

---

## 4. TokenDrop+Modul (38.04%)

Тот же тренировочный рецепт, что у FrameSamp+Modul (§3.1, Table 6). Отличается только представление памяти (§A.2.2, §B.2.1):
- Кадр → SigLIP2 16×16, затем MaxPool до **сетки 8×8** (64 токена/кадр).
- Важность токена: средняя **RGB-разница патча** с кадром, отстоящим на **K = 8** шагов (temporal stride).
- Порог различия **1e-4**; берутся **top-512** токенов по всем таймстепам.
- **Первый кадр сохраняется полностью** (полный контекст).
- M-RoPE (768-d) + линейная проекция в 1024 (Modul).
- Modul: те же ≈80M параметров, 1 KV-голова, head dim 256, ширина 1024.
- Итог: 34.50% (Context) / **38.04% (Modul)** / 34.86% (Expert). Причина отставания от FrameSamp по статье — агрессивный прунинг теряет глобальный пространственный контекст (провал на StopCube).

---

## 5. HAMLET

**Источники:** arXiv:2510.00695 (ICLR 2026) §3, §A.3; репозиторий `myungkyuKoo/HAMLET-Isaac-GR00T` (ветка `main` — N1.6, RoboMME/RMBench; ветка `n1.5` — RoboCasa-Kitchen).

### 5.1 Идея и что именно файнтюнится
- Moment-токены: `n_m = 4` обучаемых токена, добавляются в вход VLM на каждом шаге; их скрытые состояния после LLM — компактное описание «что произошло сейчас».
- Memory-модуль: **2-слойный** Transformer (block-causal: внутри блока двунаправленно, между блоками — причинно).
- История: **T = 4** последних момента (в репо параметр `--memory-window K`, стрид между снимками `--memory-stride` = 16 env-шагов).
- Инициализация moment-токенов — time-contrastive learning (TCL), положительные пары = фото-аугментации того же кадра, отрицательные — кадры той же траектории, отстоящие >16 шагов (≈ action horizon).

### 5.2 Авторские числа (бумага, §A.3)
- **GR00T N1.5**: файнтюн 60 000 шагов, батч 32, LR 1e-5; TCL-инициализация ≤30 000 шагов, батч 64, тот же LR; в файнтюне **VLM и moment-токены заморожены**; 4×A100 80GB, ≈16 ч (+ ≈5 ч TCL на 2 GPU); инференс на 1×A100.
- **CogACT**: файнтюн 20 000 шагов, батч 32, LR 2e-5; TCL 30k (остановлен на 10k по сходимости); VLM и moment-токены обучаемы; 4×H200 141GB, ≈9 ч (+ ≈9 ч TCL на 2×H100).
- Прочее: обучение идёт «по конфигурации бэкбона» (LR, оптимизатор, заморозки — родные для GR00T/CogACT); отдельного рецепта для action-эксперта не вводится.
- Бенчмарки бумаги: реальные long-horizon задачи (средняя траектория ≈268 кадров, cap оценки 700 шагов), RoboCasa Kitchen (100 демо), LIBERO, SimplerEnv-Bridge.

### 5.3 Конфигурация для RoboMME (репозиторий, N1.6)
`run_scripts/robomme/train_hamlet_n1d6.sh` + `gr00t/configs/data/robomme_config.py`:
- база `nvidia/GR00T-N1.6-3B`, `NUM_GPUS=4`, `GLOBAL_BATCH_SIZE=32`, `MAX_STEPS=60000`, чекпоинт каждые 30 000;
- HAMLET: `K=4`, `MEMORY_STRIDE=16`, `N_MOMENT_TOKENS=4`, `--memory-num-layers 2`, `MEM_COND_TYPE=cross_attn`, `MEMORY_TYPE=moment_token`;
- по умолчанию **single-stage** (moment-токены случайны и обучаются, без TCL); двухстадийный рецепт включается `LOAD_MOMENT_TOKENS_FROM` + `FREEZE_MOMENT_TOKENS=1`;
- модальность RoboMME: `video: [0] → front_view, wrist_view`; `state: [0] → joint_position, gripper_position` (**proprio есть**); `action: delta_indices=range(40)` → **chunk 40**, абсолютные joint-действия (7 суставов + гриппер);
- оценка: `N_ACTION_STEPS=16`, `MAX_EP_STEPS=1300`, `N_EPISODES=50`, детерминированный seed `GR00T_INFERENCE_SEED=6`;
- стоимость: ≈6 ч vanilla N1.6, ≈11 ч с HAMLET (K=4) на 4×GPU.

---

## 6. MemER

**Источники:** arXiv:2510.20328 §3–4, App. A Tables 4–5, App. E; репозиторий `memer-policy/memer` (`TRAINING_QWEN3VL.md`).

### 6.1 Двухуровневая схема
High-level VLM по ключевым кадрам генерирует символический сабтаск; low-level π0.5 исполняет сабтаск как языковую команду. Ключевые кадры отбираются по изменению сцены и хранятся в буфере; в промпт VLM попадают текущие N кадров + накопленные keyframes.

### 6.2 Авторские параметры (бумага)
Table 4 — high-level:
- Qwen2.5-VL-7B-Instruct; батч **256**; **4 500** шагов; AdamW (β1 0.9, β2 0.999, wd 0); clip 1.0; cosine; warmup ratio 0.05; **96 H200-часов**; заморожены vision encoder и проекция, обучается LLM.

Table 5 — low-level:
- π0.5, инициализация публичным **DROID**-чекпоинтом; батч **128**; **18 000** шагов; AdamW (β1 0.9, β2 0.95, wd 0); clip 1.0; cosine; warmup 0.033; **48 H200-часов**.

Прочее:
- слияние («model merging») high/low и α = 0.8 (App. E);
- данные: реальная Franka + ZED (обзор) + miniZED (запястье), поток 320×180 на 15 Гц, для памяти берётся каждый 5-й кадр (≈2 Гц); 50 демо на задачу dusting;
- исполнение: low-level чанк **15 действий** (1 с при 15 Гц), исполняются первые **8**; high-level обновляется ≈1 Гц;
- proprio — нет (только изображения).

### 6.3 Рецепт в репозитории (для Qwen3-VL)
`TRAINING_QWEN3VL.md`: Qwen3-VL-4B-Instruct, 2×B200, `nproc_per_node=2`, `per_device_train_batch_size=8`, `gradient_accumulation_steps=8` → **gbs 128**, `max_steps=1500`, LR **6e-5**, cosine, warmup 0.05, wd 0, `max_grad_norm 1`, bf16, gradient checkpointing, `max_pixels 115200`, `min_pixels 50176`, `model_max_length 8192`, `tune_mm_vision/mlp=False`, `tune_mm_llm=True`, save каждые 500 (keep 2), 8 dataloader workers.

### 6.4 Как авторы RoboMME воспроизводили MemER
- Дополнительно файнтюнили **Qwen3-VL-4B** (ms-swift + LoRA rank 16, alpha 32; батч 48, LR 1e-4, 2 эпохи, DeepSpeed ZeRO-2) на аннотациях grounded-сабтасков и keyframes (RoboMME Table 5, §5.1);
- предсказанные сабтаски исполняет их **GroundSG**-политика (рецепт MME-VLA: 80k шагов, батч 64, LR 5e-5, chunk 20 → 16, joint-space, proprio OFF);
- результат 42.38% — лучший среди prior methods; цена ≈5× вычислений π0.5 на эпизод (RoboMME §5.3, Fig. 4).

---

## 7. MemoryVLA

**Источники:** arXiv:2508.19236 §4, App. Table 8; репозиторий `shihao1895/MemoryVLA` (ветка `mikasa-robo`, `script/train/mikasa/train_mikasa.sh`).

### 7.1 Архитектура
- База: **OpenVLA-7B prismatic** (DINOv2 + SigLIP, чекпоинт `step-295000`).
- Перцептивные токены: SE-bottleneck сжимает визуальные токены до **N_p = 256** каналов; когнитивный токен — выход LLM; вместе образуют рабочую память.
- Память: perceptual-cognitive memory bank + извлечение и консолидация; **memory length = 16** (для long-horizon — 256).
- Action head: **DiT-L** (24 слоя, ширина 1024, 16 голов), DDIM; на обучении **4 repeated diffusion steps**, на инференсе **10 шагов DDIM**, CFG 1.5.
- Проприоцепции нет, запястной камеры нет — только третье лицо (авторы это подчёркивают, сравнивая с π0/π0-FAST, у которых есть wrist + proprio).

### 7.2 Авторские параметры (MIKASA-Robo)
- 8×A100, PyTorch FSDP, **32 сэмпла/GPU → gbs 256**, LR **2e-5**, gradient clip 1.0.
- 5 задач × 250 демо = 1 250 эпизодов, 128×128 RGB, Δ EEF-контроль, совместное обучение **20 000** шагов; memory length 16; валидация каждые 1k, отчёт по лучшему шагу.
- LIBERO: 50 демо/задачу; Spatial/Object/Goal — 20k шагов, Long (10+90) — 40k; групповой сэмплер по 16 кадров.
- Bridge v2: 50k шагов, stream dataloader, mem_length 16. RT-1: 80k шагов.
- Реальный робот: RealSense D435 640×480 @30 fps, кадры отбираются по смещению EEF >0.01 м / повороту >0.4 рад, максимум 120 кадров.
- В скрипте репозитория (mikasa-robo): 8 GPU, `bs=32`, LR 2e-5, `max_steps=20000`, `dp_step=4` (repeated diffusion), `future_action_window_size=3` → **чанк 4**, `image_aug=True`, DiT-L, group loader, `shuffle_buffer_size=64000`, save каждые 1000.
  *Расхождение:* в статье чанк 16, в скрипте ветки — 4 (это и зафиксировано в `vla/TRAINING_DEVIATIONS.md`).

### 7.3 Как авторы RoboMME обучали MemoryVLA (Table 9)
- База Prismatic VLM; батч **64**; **160 000** шагов; DiT-L (глубина 24, ширина 1024, 16 голов); horizon **16** (1 текущее + 15 будущих); **EEF-space**; **proprioception False**; AdamW (0.9/0.999, wd 0), clip 1.0, LR **2e-5 constant** (без warmup/decay); FSDP на **2×H200**.
- Единственная модель в сравнении с **min-max** нормализацией действий (все остальные — квантили q1/q99).

---

## 8. PonderPounce (справочно — задаёт общий протокол)

arXiv:2608.24115 §IV-A, Tables I–VI:
- Ponder (System 2) — MLLM Qwen3.5-0.8B или 9B с native-контекстом до 16K токенов; Pounce (System 1) — π0.5-подобная политика, получает K=1 cognition-токен и его возраст.
- Обучение: AdamW, **gbs 32**, clip 1.0, 100 warmup, constant LR; **2e-5**, **4 320** episode-based шагов на RoboMME (для RoboCasa-DC — 1e-5, 4 000 шагов, полный файнтюн Ponder без LoRA); SigLIP заморожен, PaliGemma LM + action expert обучаются; веса лоссов (w1, w2) = (1, 0.1).
- Расписание: Pounce вызывается в среднем каждые 100 мс, Ponder — раз в 1 с, искусственная задержка 300 мс; демонстрационные видео сэмплируются на 1 Гц.
- Чанк: **20 шагов** (1 с при 20 Гц) в симуляции, **30** на реальном роботе.
- Оценка: 50 эпизодов/задачу × 3 прогона, cap 1300 шагов (RoboMME) / 1000 (RoboCasa-DC).
- Бейзлайны π0.5 и FrameSamp+Modul в этой работе — **80K шагов** (frame-based), т.е. тот же рецепт RoboMME; для «9×» менялся только датасет.
- Профилирование: 1×H100, bf16, batch 1; p50 78 мс (refresh) и 25 мс (Pounce).

---

## 9. Чего в источниках нет (важно для честного воспроизведения)

1. **π0.5**: глобальный батч, число ускорителей и тип железа в статье не указаны; LR для оригинального обучения тоже не приведён (есть только рецепт RoboMME: 5e-5 constant).
2. **MemER**: значения LR в Tables 4–5 отсутствуют (есть только расписание cosine и warmup); hardware указан в GPU-часах (H200), не в числе карт.
3. **HAMLET**: число шагов и батч для CogACT/N1.5 в статье есть, но LR action-эксперта не публикуется — «всё по конфигу бэкбона»; для RoboMME-версии в репо код N1.6, а бумага — N1.5 (разные бэкбоны, разные chunk: 40 vs 16).
4. **MemoryVLA**: расхождение чанка (16 в статье vs 4 в скрипте ветки mikasa-robo); на RoboMME авторы RoboMME сами меняли батч/шаги (64 / 160k) и нормализацию (min-max).
5. **RoboMME**: длина эпизода не фиксирована (сотни – >1000 шагов); точная частота управления в симуляторе в статье не указана, 20 Гц берётся из PonderPounce («20 Hz simulation setting») и ManiSkill-дефолта.
6. Ни один источник не публикует seed-политику для всех бейзлайнов (кроме RoboMME: 3 сида × 3 последних чекпоинта; HAMLET-репо: фиксированный seed 6).

## 10. Ссылки

- π0.5 — *π0.5: a Vision-Language-Action Model with Open-World Generalization*, arXiv:2504.16054; код: `openpi` (`pi05_base`, `pi05_droid`).
- RoboMME — *RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies*, arXiv:2603.04639v3; код: `github.com/RoboMME/robomme_policy_learning`.
- HAMLET — arXiv:2510.00695 (ICLR 2026); код: `github.com/myungkyuKoo/HAMLET-Isaac-GR00T` (N1.6), ветка `n1.5`.
- MemER — arXiv:2510.20328; код: `github.com/memer-policy/memer`.
- MemoryVLA — arXiv:2508.19236; код: `github.com/shihao1895/MemoryVLA` (ветка `mikasa-robo`).
- PonderPounce — arXiv:2608.24115.
- Сверка с нашим репо: `vla/TRAINING_DEVIATIONS.md`.

---

## 11. Режим обучения и батчинг: детали и ловушки

Сводка по этим параметрам уже стоит в основной таблице §1; здесь — источники, арифметика сэмплов и то, что в статьях недоговаривается.

Уточнение терминологии: **все** бейзлайны обучаются SFT-подобно (behavior cloning на демонстрациях; лосс — flow matching, диффузия или CE-токены). Различаются они не «SFT vs RL», а тем, **что именно обновляется**: полный файнтюн (FFT), частичное замораживание, LoRA. Ни один из шести не использует RL/онлайн-данные. Gradient accumulation публикуется только у двух (MemER-код, HAMLET/GR00T); у остальных это подразумеваемое «нет», и effective batch = микро-батч на карту × число карт.

| Бейзлайн | Цель обучения | Что обновляется / что заморожено | LoRA? | GA | Микро-батч/GPU | GPU | **Effective batch** | Шаги × eff = сэмплов | Источник |
|---|---|---|---|---|---|---|---|---|---|
| π0.5 (оригинал) | SFT: flow matching + FAST-токены, α=10 | FFT всей модели (PaliGemma + action expert); SigLIP в нашем/openpi-рецепте заморожен | **Нет** | в статье не указано; в `openpi` поля аккумуляции нет | 32 (`batch_size=32` в `TrainConfig` — это per-device) | не указано | 32 × N_GPU (в статье не приведён) | 280k + 80k шагов | arXiv:2504.16054 §III–IV; `openpi/src/openpi/training/config.py:506` |
| π0.5 на RoboMME | SFT: flow matching | VLM-эксперт + action-эксперт; SigLIP ViT заморожен, токены предвычислены | Нет | не указано (нет в конфиге) | 16 (64/4×A40) | 4×A40 | **64** | 80k × 64 = 5.12M | RoboMME Table 6, §B.2.3 |
| FrameSamp+Modul | SFT | VLM-эксперт + action-эксперт + модуль памяти (≈80M); SigLIP заморожен | Нет | не указано | 16 | 4×A40 | **64** | 5.12M | RoboMME Table 6 |
| TokenDrop+Modul | SFT | то же | Нет | не указано | 16 | 4×A40 | **64** | 5.12M | RoboMME Table 6 |
| HAMLET (бумага) | SFT + предварительный TCL (контрастивная инициализация moment-токенов — self-supervised, не RL) | GR00T N1.5: файнтюн action-эксперта (диффузия) + чтение памяти; **VLM и moment-токены заморожены**. CogACT: VLM тоже обучается | Нет | явно задаётся (`gradient_accumulation_steps`, в скрипте GRAD_ACCUM=1; 2 при K=8) | 8 (32/(4×1)) | 4×A100 80GB | **32** (TCL: 64) | 60k × 32 = 1.92M (+TCL 30k × 64 = 1.92M) | arXiv:2510.00695 §A.3; `training_config.py`; `train_hamlet_n1d6.sh` |
| HAMLET на RoboMME (репо) | SFT, single-stage (TCL выключен) | GR00T N1.6: diffusion-голова + проектор/VLLN; VLM заморожен; moment-токены **обучаются** (`FREEZE_MOMENT_TOKENS=0`) | Нет | `GRAD_ACCUM=1` | 8 | 4×GPU | **32** | 1.92M | `run_scripts/robomme/train_hamlet_n1d6.sh` |
| MemER (бумага) | SFT: CE по тексту сабтасков+ключевых кадров (high); flow matching (low) | high: **vision encoder + проекция заморожены**, LLM обучается; low: полный файнтюн π0.5-DROID. Плюс **model merging** θ=(1−α)θ_pre+αθ_ft, α=0.8 (high) — это не LoRA, а интерполяция весов | **Нет** (в бумаге) | не указано | high 256/(N_GPU) — N_GPU не указан; low 128/… | H200 (96 + 48 GPU-ч) | **256** (high) / **128** (low) | high 4 500 × 256 = 1.15M; low 18 000 × 128 = 2.30M | arXiv:2510.20328 Tables 4–5, §4 (Model Merging) |
| MemER (код, Qwen3-VL) | SFT | LLM обучается (`tune_mm_llm=True`), vision tower + merger заморожены | Нет | **Да: 8** | 8 | 2×B200 (nproc 2) | **128** (8 × 8 × 2) | 1 500 × 128 = 192k | `memer/TRAINING_QWEN3VL.md` |
| MemER на RoboMME | SFT (high — предсказание grounded-сабтасков; low — BC) | high: **LoRA r16/α32** поверх Qwen3-VL-4B; low: GroundSG-политика (рецепт π0.5) | **Да, только high-level** | не указано | 48 (VLM) / 16 (политика) | 4×A40 | **48** / **64** | 2 эпохи / 80k × 64 = 5.12M | RoboMME Table 5–6, §5.1 |
| MemoryVLA (MIKASA) | SFT: диффузия (DiT-L) + CE на действиях | FFT всей модели (VLM + DiT + память) | Нет | **Нет** (в `train.py` только `global_batch_size = per_device × expected_world_size`, `enable_gradient_checkpointing`) | 32 | 8×A100 | **256** | 20k × 256 = 5.12M | arXiv:2508.19236 Table 8; `train.py` |
| MemoryVLA на RoboMME | SFT | FFT | Нет | не указано | 32 (64/2×H200) | 2×H200 | **64** | 160k × 64 = 10.24M | RoboMME Table 9 |
| PonderPounce | SFT | SigLIP заморожен, PaliGemma LM + action expert обучаются; Ponder (0.8B/9B) — полный файнтюн, не LoRA (в RoboCasa-DC явно «без LoRA») | Нет | не указано | 8 (32/4) | не указано (профилирование на 1×H100) | **32** | 4 320 × 32 = 138k | arXiv:2608.24115 §IV-A |

Итог по вопросу «SFT/FFT/LoRA»:
- **SFT** — у всех шести; LoRA — **только** у high-level части MemER в воспроизведении RoboMME (ms-swift, r=16, α=32). В оригинальном MemER LoRA нет.
- **FFT без заморозок** — MemoryVLA (везде), π0.5 (в оригинале), GroundSG-политика MemER.
- **Частичное замораживание** — FrameSamp/TokenDrop+Modul (SigLIP), π0.5 на RoboMME (SigLIP), MemER (vision+проекция), HAMLET (VLM; в бумаге ещё и moment-токены), PonderPounce (SigLIP).
- **Gradient accumulation** явно применяют: MemER-код (8) и HAMLET/GR00T (флаг есть, по умолчанию 1). У π0.5/RoboMME/MemoryVLA поля аккумуляции в конфигах **нет** — значит effective batch = микро-батч × карты.
- «Batch size» в статьях — почти всегда **глобальный за шаг оптимизатора**; где аккумуляция не указана, разложение на микро-батчи восстановить нельзя (только верхнюю границу по памяти GPU).
