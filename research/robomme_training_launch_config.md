# RoboMME-путь: конфиг запуска, расхождения paper↔code и нюансы даталоадера

Дата: 2026-10-31. Фиксация параметров **перед** обучением; новых прогонов не делалось.
Проверено на нашем коде (`HEAD 824068f`) и на авторском снапшоте `third_party/robomme` = `ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b`.
Связанные документы: `research/BASELINES_PARAMS.md`, `research/memory_policy_finetuning_report.md`, `research/finetuning_sources_robomme.md`, `research/paper_fetch_implementation.md`, `research/evidence/robomme_paper_smoke_20261020.json`.

Запускаем три варианта одним даталоадером на двух задачах нашего датасета: **π0.5 (baseline) → FrameSamp+Modul → TokenDrop+Modul**. Это ядро сравнения RoboMME; HAMLET/MemER/MemoryVLA/PonderPounce отложены (см. `research/memory_policy_finetuning_report.md`).

Источник истины по числам — `utils/policies/recipes/author_recipes.json` (блок `shared.robomme` и `configurations.robomme_*`), а не текст этого файла.

---

## 1. Общие гиперпараметры (все три варианта)

| Параметр | Значение | Комментарий |
|---|---|---|
| Инициализация | `gs://openpi-assets/checkpoints/pi05_base/params` | π0.5 base; перед запуском записать локальный content-manifest |
| Обучается | VLM language expert, action expert, action in/out адаптеры, memory-модули | dense SFT, не LoRA |
| Заморожено | SigLIP vision encoder | проверено смоуком: 23 листа без изменений |
| Лосс | `continuous_action_flow_matching_mse`, coefficient 1.0 | редукция по 13 валидным каналам из 32, нормировка на 13 |
| Оптимизатор | AdamW, lr 5e-5, β (0.9, 0.95), weight decay 0, clip 1.0 | |
| Расписание | warmup 4000 → constant, всего **80 000** шагов | 5 % от 80k по Table 7 |
| EMA | 0.999 | |
| Действия | `action_dim=32`, `action_horizon=20`, `max_token_len=128` | 32 сохраняется для совместимости с pretrained |
| Чекпоинт каждые | 10 000 шагов | 8 шт × ~6.4 ГБ ≈ 51 ГБ на вариант |
| FSDP | `fsdp_devices=4` (`dp=1`) | батч по GPU не шардируется |
| Backbone | `paligemma_variant=gemma_2b`, `action_expert_variant=gemma_300m` | LoRA-варианты — только `--recipe legacy` |
| `num_workers` | 0 (жёстко) | `utils/policies/robomme.py:260`; спавн не сериализует адаптерные классы |
| `--resume` | запрещён | нативный чекпоинт не хранит состояние оптимизатора |
| Seed | `config.seed` → порядок эпизодов (`sampling.py:48`) и генератор лоадера (`robomme.py:261`) | |
| Данные | задачи `takeitback`, `veggie`; 10 Гц; 3 камеры → 224×224 | `utils/policies/data.py:18-22` |

## 2. Батч

| Вариант | В статье | Released-лаунчер | Берём |
|---|---|---|---|
| π0.5 | 64 (Table 7 не выделяет baseline отдельно, `global_batch: null`) | 128 | **64** |
| FrameSamp+Modul | 64 | 64 | **64** |
| TokenDrop+Modul | 64 | 64 | **64** |

16 на GPU при 4×H100, без градиентной аккумуляции (правило владельца: уменьшать батч, а не копить). 80k × 64 = 5.12M сэмплов против 1.1–1.7M кадров нашего двухзадачного корпуса ⇒ 3–4.6 эпохи (у авторов ≈6.6 на 770k).

## 3. Memory-специфика

| Параметр | FrameSamp | TokenDrop |
|---|---|---|
| `budget` | 512 | 512 |
| `num_views` | 1 | 1 |
| `tokens_per_frame` | 16 | 64 |
| `sampled_frames` | 32 | — |
| `rgb_difference_stride` | — | 8 |
| `rgb_difference_threshold` | — | 1e-4 |
| `preserve_initial_context` | — | true |
| `use_historical_state` | false | false |
| `pool_type` | **max** | **max** |
| `memory_token_dim` | 1024 | 1024 |
| `integration` | Modul | Modul |
| обучаемый отбор | нет | нет (`selection_trainable: false`) |

`budget` менять нельзя: это длина входа memory-attention, а не «сколько кадров смотреть».
Наши переопределения в paper-режиме — `utils/policies/robomme.py:90` (`state.input_dim = 12`), `:92` (`pool_type = "max"`), `:93` (`use_state_emb = False`).

---

## 4. Расхождения paper ↔ released code и наше решение

| Пункт | В статье | В опубликованном коде | Решение |
|---|---|---|---|
| Warmup | 4000 (5 % от 80k) | 10 000 | **4000** |
| Weight decay | 0 | 1e-10 (с комментарием про OOM при точном 0) | **0** |
| Инициализация AdaLN | identity (γ=1, β=0) | small-random, `std=.002` | **identity** |
| Pooling памяти | max | `pool_type: mean`, а фактически mean по дефолту хелпера | **max** |
| Батч π0.5 | Table 7 не выделяет | 128 | **64** |

Все четыре первых — сознательный выбор в пользу статьи, зафиксированный в `research/paper_fetch_implementation.md` и в `implementation_discrepancies` рецепта.

## 5. Нюанс: `pool_type` в авторском коде — мёртвый ключ

Самый неочевидный пункт, поэтому подробно.

Что есть в коде авторов:

```
shared/data_utils.py:135   def pool_tokens_to_size(tokens, target_size: int = 64,
shared/data_utils.py:138       pool_type: str = "mean"):
shared/data_utils.py:156       if pool_type == "mean": ...
shared/data_utils.py:158       elif pool_type == "max": ...
shared/mem_buffer.py:96        pooled_emb_8x8 = pool_tokens_to_size(output_emb, 64)   # без pool_type
shared/mem_buffer.py:97        pooled_emb_4x4 = pool_tokens_to_size(output_emb, 16)
shared/mem_buffer.py:98        pooled_emb_2x2 = pool_tokens_to_size(output_emb, 4)
shared/mem_buffer.py:384       pooled_emb_8x8 = pool_tokens_to_size(output_emb, 64)   # serving, тоже без
```

Поиск `pool_type` по всем `.py` и `.yaml` даёт только: 14 конфигов (всегда `mean`, включая `models/config/base.yaml:6`), сигнатуру с дефолтом `mean`, ветки в теле хелпера и посторонний `integration/history_pi0.py:356` (`pool_type="none"` — другой вызов). **Ни одного `self.pool_type`.** То есть `MemoryBuffer` принимает ключ из конфига и нигде его не использует, а пулинг всегда идёт с дефолтом `mean`.

Следствия:

- «У авторов `pool_type: mean`» — не выбор авторов, а совпадение декоративного значения yaml с хардкодом. Утверждать по yaml, что авторы *хотели* mean, нельзя.
- Арбитра между статьёй (max) и кодом (mean) нет: третий источник, yaml, вообще игнорируется.
- Поэтому в paper-пути мы берём max — последовательно с остальными тремя пунктами раздела 4. Взять mean только здесь значило бы собрать «расписание по статье, pooling по коду» без причины.
- Замена сделана в проектном буфере: `utils/policies/robomme_paper_memory.py` повторяет `add_buffer` и передаёт `pool_type="max"` явно, включая буферы, пересоздаваемые после serving-reset. `PaperMemoryBuffer.__init__` кидает `ValueError` при `pool_type != "max"`, поэтому тихого отката нет.
- Класс выбирается в `utils/policies/memory.py:50`: `if getattr(config, "pool_type", "mean") == "max": buffer_type = PaperMemoryBuffer`.
- **Не путать** с `pool_type="none"` в `utils/policies/memory.py:18` — это голова SigLIP (`siglip.Module(...)`), к пулингу токенов памяти отношения не имеет.
- Обратная сторона: если когда-нибудь понадобится побитово повторить именно релиз, нужен mean. `--recipe legacy` даёт mean, но тянет ещё LoRA-PaliGemma, `discrete_state_input` и `MemoryBuffer` вместо `PaperMemoryBuffer` — это не чистое переключение. Абляция потребует отдельного флага `--pool-type` и одного прогона 19–34 ч; сейчас не делаем.

---

## 6. Нюансы даталоадера (проверено по коду)

### 6.1 Каузальность и порядок ingest → gather

`mme_vla_suite/training/dataset.py:191` — `data = self.dataset[idx]` (наш `Samples.__getitem__`, `utils/policies/robomme.py:136-150`, где вызывается `memory.ingest`) выполняется **до** блока истории, который начинается на строке 214 и вызывает `self.prepare_token_drop(epis_idx, step_idx)` / `self.prepare_frame_sampling(epis_idx, step_idx)`. Порядок правильный по построению, а не по счастливой случайности.

Дополнительные жёсткие проверки в `utils/policies/memory.py`:

- `ingest` (`:66-74`) требует `frame == self.frame + 1`, иначе `ValueError("non-causal memory access: ...")`.
- `gather` (`:77-82`) падает на чужом эпизоде (`"memory crossed episode boundary"`) и на индексе больше текущего кадра (`"memory attempted future/past-episode access"`).

Успешный трёхшаговый смоук поэтому сам по себе доказывает, что будущие кадры не запрашиваются.

### 6.2 Изоляция эпизодов

`ingest` очищает буфер при смене эпизода и при `frame == 0` (`memory.py:66-71`), счётчик `self.resets` фиксирует число сбросов. Память не перетекает между эпизодами; на инференсе ей соответствует wire-команда `reset_finished`.

### 6.3 Якоря идут хронологически

`utils/policies/sampling.py:46-52`: `EpisodeSampler.__iter__` перемешивает **эпизоды** (`np.random.default_rng(seed + epoch).permutation`), а кадры внутри эпизода отдаёт строго по возрастанию, каждый ровно один раз. Внутри эпизода все кадры — якоря обучения (без прореживания).

Важная поправка к раннему выводу: это навязано не ограничением «память в RAM», а монотонным prefix-heap. Точный авторский режим со случайными `(episode, t)` реализуем: один монотонный проход по эпизоду с сохранением выбора для всех `t` (1373 × 512 × 4 Б ≈ 2.8 МБ на эпизод), затем случайная выборка якорей. Отложено до результатов первого прогона.

### 6.4 Окно выборки кадров истории

`mme_vla_suite/shared/data_utils.py:10-13`:

```python
def even_sampling_indices(step_idx, token_budget):
    if step_idx < token_budget:
        return list(range(step_idx + 1))
    return np.linspace(0, step_idx, token_budget)
```

Окно — **весь префикс** `0..t`, 32 равномерные точки из него (N = `budget // (tokens_per_frame × num_views)`). Параметра окна в yaml нет вообще (поля: `budget`, `num_views`, `token_per_image`, `streaming_obs_horizon`, `pool_type`, `use_pos_emb`, `use_state_emb`, `memory_feature`, `integration_type`, `memory_token_dim`, `representation_type`, `perceptual_memory`), значит изменить его можно только кодом.

Решение: **не трогаем**. Наши memory-cues — персистентное состояние сцены, а не краткий транзиент, поэтому 32 точки на 1373 кадра сигнал не убивают; сравнение внутреннее (все три варианта на одном лоадере), а внешняя сравнимость всё равно потеряна из-за 13D/10 Гц/3 камер. Вернуться, если memory-варианты не обойдут π0.5.

### 6.5 Подготовка пикселей для памяти

`shared/mem_buffer.py:88-92` до вызова vision encoder делает

```python
image_jnp = jnp.array(images.astype(np.float32) / 255.0 * 2.0 - 1.0)
image_jnp = einops.rearrange(image_jnp, "t v h w c -> (t v) h w c")
image_jnp = image_tools.resize_with_pad(image_jnp, 224, 224)
```

то есть uint8 → [−1, 1] **и** ресайз с сохранением аспекта. Наш `frozen_vision` (`utils/policies/memory.py:26-31`) получает уже подготовленный тензор, и его `reshape(t*v, 224, 224, 3)` — no-op. Двойной нормировки и сплющивания аспекта 192×576 нет. То же в `utils/policies/robomme_paper_memory.py:44-47`.

### 6.6 TokenDrop: страйд и порог

`streaming_obs_horizon: 16` → `token_drop_stride = 16 // 2 = 8` (`utils/policies/memory.py:58`), совпадает с K=8 статьи. Порог `1e-4` (`mem_buffer.py:147-155`) считается по нормализованным [−1,1] пикселям, то есть в правильной шкале.

### 6.7 Никакого дискового кеша признаков

В `mme_vla_suite/training/` нет ни `np.save`, ни `mkdir`, ни `open(..., "w")`. Единственные писатели в `feature_dir` — офлайн-сборщик `mme_vla_suite/dataset_builder/build_robomme_dataset.py:252,292,306`. Заявление манифеста «one episode in RAM, zero disk feature-cache bytes» верно; оценка пиковой RAM на эпизод — 2.2 ГБ при 1373 кадрах (`memory.py:40-48`, лимит 8 ГБ).

### 6.8 `kept_indices.json` больше не читается с диска

Upstream `dataset.py:120-127` грузит `episode_{i}/kept_indices.json` через `json.load`. Мы это переопределяем (`utils/policies/robomme.py:190-196`): отбор токенов считается живым prefix-heap'ом на каждом шаге. Мотив в комментарии кода: «Never use episode-final offline kept_indices: their selection can depend on future frames. The live prefix heap matches inference.»

### 6.9 Неполный последний батч

`drop_last=False` (`utils/policies/robomme.py:259`) намеренно: контракт `utils/policies/test_contracts.py:28-33` требует `epoch_plan(1_483_491, 32)` → `steps_per_epoch=46_360`, `final_batch_valid=3`, а `utils/policies/data.py:184` фиксирует «no drop_last». `drop_last=True` ставить не нужно: при 4 GPU и `fsdp_devices=4` ось `dp=1`, батч по устройствам не режется и неполный батч не падает. Вернуться, если пойдём на 8 GPU (`dp=2`).

### 6.10 Последние действия горизонта

`utils/policies/data.py:146`: `indices = np.minimum(np.arange(frame, frame + horizon), episode.length - 1)` — у последних якорей хвост горизонта повторяет финальное действие эпизода, без маски валидности по времени. Это задокументировано в манифесте (`data.py:167`) и не является утечкой: повторы остаются внутри того же эпизода.

---

## 7. Осознанные отклонения из-за нашего датасета (в отчёт — отдельным списком)

1. **10 Гц вместо 20 Гц.** K=8 в TokenDrop покрывает 0.8 с против 0.4 с у авторов; `action_horizon=20` = 2 с против 1 с.
2. **13D действия** (arm 7, gripper 1, body 3, base 2) в 32-канальном тензоре вместо авторских 8D.
3. **12D state** вместо 8D (`state.input_dim = 12`).
4. **Три камеры** в наблюдении, но история памяти — только `left_base_camera_link` (`data.py:18`).
5. **Две задачи из шести** (`data.py:19`) ⇒ 3–4.6 эпохи вместо ≈6.6.
6. **Хронологические якоря** вместо случайных `(episode, t)` (раздел 6.3).

Из-за пунктов 1–5 наши SR не будут равны авторским 17.93 / 38.04 / 44.51 %; воспроизводим рецепт и порядок (π0.5 < TokenDrop < FrameSamp), а не проценты.

## 8. Что осталось открытым

- Замер s/step на 100–200 шагах при батче 64 на узле с 4×H100. Текущий узел (`gangway`) имеет **1** GPU и без `pi05_base`, для обучения не годится.
- Случайные якоря (раздел 6.3) — только если понадобится точный авторский режим.
- Окно выборки кадров (раздел 6.4) — только если memory-варианты не обойдут π0.5.
- Абляция mean-pooling (раздел 5) — отдельный флаг `--pool-type`, один прогон 19–34 ч.

## 9. Оценка времени (4×H100, из `vla/pi05_first_frame/RUN_4XH100.md`)

| Вариант | Часы |
|---|---|
| π0.5, 80k × 64 | 17–27 |
| FrameSamp+Modul | 19–34 |
| TokenDrop+Modul | 19–34 |
| Все три последовательно | 2.5–4 суток |

Основание: 30k × 128 = 13–20 ч, memory-варианты +10–25 %. Диск: ~155 ГБ на три варианта с полными чекпоинтами.
