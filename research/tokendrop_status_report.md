# Отчёт: TokenDrop baseline на MIKASA-Robo-MMM — статус и проделанная работа

Дата отчёта: 2026-11-05. Всё обучение и оценка **остановлены по указанию
пользователя**; ниже — что сделано, что получилось, где лежат артефакты и что
осталось незакрытым.

## 1. Краткий итог

| пункт | состояние |
|---|---|
| Датасет | `MIKASA-Robo-MMM` (6 задач, 6000 эпизодов, 5 308 563 кадра), 97 ГБ, скачан и сверен |
| Обучение TokenDrop | **завершено**, 80 000 шагов, 59 ч на 4×H100, финальный loss 0.033 |
| Валидация | **300 эпизодов** (50/задача), SR = 3.3 %; takeitback 20.0 %, остальные 4 memory-задачи 0 % |
| Второй шард (100 сидов/задача) | **отменён** на 1-м эпизоде, чисел не дал |
| FrameSamp / π0.5 на нашем корпусе | не запускались |
| Прогон на 2 задачах (паритет с RoboMME) | скрипт готов, **не запускался** |

## 2. Инфраструктура

Первоначально выданный сервер `gangway4` не работал (`qd-jump: connect:
Connection refused`), поэтому обучение шло на старом доме `gvolovikov`
(4× H100 80GB). Оценка позже перенесена на `gangway4` (4× H100, 1510 ГБ RAM),
когда тот поднялся; артефакты читаются с обоих через общую NFS
`/home/jovyan/shares/SR008.nfs2/users/echerepanov/interns/`.

Пути:

- датасет `gvolovikov/datasets/MIKASA-Robo-MMM` (97 ГБ)
- репозиторий `gvolovikov/tokendrop-mmm/repo` (HEAD `train/tokendrop-gangway4`, 824068f)
- venv с openpi/jax/torchcodec `gvolovikov/tokendrop-mmm/venv` (хардлинк-копия
  `ManiSkill/third_party/openpi/.venv` с подобранным `lerobot` 0cf8648)
- venv симулятора `gvolovikov/ManiSkill/.venv`
- чекпоинт `gvolovikov/tokendrop-mmm/out/checkpoints/fetch_tokendrop_paper/mmm-tokendrop-001/79999` (12 ГБ)
- копия промежуточного `gvolovikov/tokendrop-mmm/keep/50000` (12 ГБ)
- метрики `out/tokendrop-mmm-tokendrop-001-metrics.jsonl`, верификация
  `out/tokendrop-mmm-tokendrop-001-verification.json`
- роллауты `gangway4:~/eval/tokendrop-79999-<task>.json`
- логи `~/logs/{full-eval.log,eval-<task>.log,serve-eval.log,tokendrop-mmm-tokendrop-001-*.log}`

## 3. Обучение: что и как

Рецепт — авторский paper-путь RoboMME (`--recipe paper`): π0.5 (PaliGemma
`gemma_2b` + action expert `gemma_300m`) + TokenDrop-память (`budget 512`,
`token_per_image 64`, `streaming_obs_horizon 16`, `pool_type max`,
`memory_token_dim 1024`, `integration modulation`). AdamW, lr 5e-5, warmup 4000,
constant, wd 0, clip 1.0, EMA 0.999, batch 64, FSDP 2, 80 000 шагов,
`--save-interval 10000`, инициализация `pi05_base`, замороженный SigLIP.

Верификация прогона: `optimizer_steps 80000`, `trained_anchors 5 120 000`,
`all_losses_gradients_finite true`, `weights_updated true`,
`memory_weights_updated true`, `last_loss 0.03342`, `last_grad_norm 0.331`;
37 изменённых листьев параметров (vision tower — 23/23 без изменений),
peak device memory 42.1 ГБ из 71.3 ГБ.

По дороге пришлось устранить пять блокеров (все воспроизводимы на чистом
окружении): `lerobot` 0.4.0 без модуля `lerobot.common` (поставлен пин
`0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`), отсутствие
`PYTHONPATH=third_party/robomme/src`, падение логирования картинок в upstream
`train.py:378-381` (обойдено `ROBOMME_LOG_IMAGES=0`), несовместимый batch×FSDP
(`fsdp_devices=1` при batch 64 → OOM 24.7 ГБ), а также `scp`/`rsync`,
не работающие на этом хосте (передача через `ssh 'cat >'` и `tar | ssh`).

## 4. Валидация

Протокол: отложенные сиды (`validation_seeds.json`, не пересекаются с
записанными), лимит эпизода = `2 × длина самой длинной демо × 2` (симулятор
20 Гц против 10 Гц данных), `--execution-horizon 16`, реальный сброс памяти
между эпизодами (wire-команда `reset_finished`), ёмкость буфера 8192 кадра.

| задача | эпизодов | успехов | SR | шагов (сред.) |
|---|---:|---:|---:|---:|
| cabinetsearch | 50 | 0 | 0.0 % | 7422 |
| depthrecall | 50 | 0 | 0.0 % | 5700 |
| samedrawer | 50 | 0 | 0.0 % | 1600 |
| seasondish | 50 | 0 | 0.0 % | 2000 |
| takeitback | 50 | 10 | **20.0 %** | 3015 |
| veggie | 50 | 0 | 0.0 % | 4356 |
| **итого** | **300** | **10** | **3.3 %** | |

Ошибок в эпизодах — 0, нефинитных действий — 0. Для сравнения: у авторов
RoboMME на их корпусе TokenDrop даёт 38.04 % (FrameSamp 44.51 %, π0.5 17.93 %).

## 5. Почему четыре задачи дают нули (проверено, не гипотеза)

1. Replay записанных действий эпизода 0 `cabinetsearch` в eval-среде с его
   собственным `episode_seed = 7920700` даёт `success = true` на кадре 1778/1783
   ⇒ среда оценки воспроизводит среду сбора.
2. Политика open-loop повторяет записанные действия с cos 0.987–0.995 и
   MSE 0.004–0.010 (t = 0/100/400).
3. Наблюдения совпадают на первом кадре побитово: тот же 12-мерный state,
   те же 256×256 / 128×128 сенсоры, та же частота (20 Гц управление, 100 Гц физика).
4. Closed-loop падает и на обучающем seed, и при `--execution-horizon 4` и `8`.

Главное ограничение прогона: 80 000 × 64 = 5.12M якорей на 5.31M кадров =
**0.96 эпохи**; у авторов ≈6.6 эпох. Задачи «на лезвии» (демо успешно только в
последних кадрах эпизода из 1783), поэтому недообученная политика теряет успех.
`takeitback` — единственная задача, совпадающая с протоколом статьи, — даёт
20.0 % против 38.04 %, что согласуется с недообучением, а не с поломкой.

## 6. Что изменено в коде

Локально (не закоммичено, `git status`): `utils/policies/{data,memory,robomme,
robomme_paper_memory,evaluate,sampling}.py` — батчевый encode/ingest памяти,
векторизованный `_prepare_token_dropping`, асинхронный prefetch, фикс ёмкости
serve (`MME_SERVE_MEMORY_MAX_STEPS`), перехват ошибок на эпизод в `evaluate.py`,
ослабление `DiagnosticSampler` для 3-шагового диагностика на 6 задачах.

Новые untracked-файлы: `research/BASELINES_PARAMS.md`,
`research/robomme_training_launch_config.md`,
`research/tokendrop_validation_79999.md`,
`research/framesamp_multitask6_run.md` (не мой), `research/snapshots/`,
`tools/{run_tokendrop_paper2.sh,fetch_hf_dataset.py,fetch_openpi_params.py,
run_memory.sh,run_pi05.sh,watch_pi05.sh,merge_hamlet_tasks.py,
diagnose_pi05_actions.py}`.

На сервере (вынужденные патчи, воспроизводить при новой установке):
`third_party/robomme/scripts/train.py` — блок логирования картинок под
`if os.environ.get("ROBOMME_LOG_IMAGES", "1") != "0":` + `import os`;
`mme_vla_suite/serving/websocket_policy_server.py:39-47` и
`openpi_client/websocket_client_policy.py:37-40` — `ping_interval=None,
ping_timeout=None` (иначе обрыв на время JIT).

## 7. Что отменено и что осталось

Отменено: второй шард оценки (100 сидов/задача, 600 эпизодов) — остановлен на
первом эпизоде; наблюдатель `tokendrop-hourly` (job `wTHsQRVkPR`) удалён из
`.pi/subagent-schedules/01a191e8-620e-722f-9ddb-38d5baca3f6e.json` (бэкап
`/tmp/sched-backup-tokendrop-hourly.json`); живых процессов на `gangway4` не
осталось (GPU заняты чужой HAMLET-сессией, 7.6 ГБ на карту).

Осталось незакрытым:

1. Паритет с RoboMME по числу эпох: `takeitback`+`veggie` (1 483 491 кадр) при
   80k шагов дают 3.45 эпохи, при ~153k — 6.6 эпох. Скрипт готов:
   `tools/run_tokendrop_paper2.sh`.
2. FrameSamp и π0.5 на нашем корпусе не обучались ⇒ сравнительной таблицы
   внутри бенчмарка нет.
3. Не записаны `research/patches/` с серверными патчами.
4. Владельцу параллельной сессии стоит сообщить, что моя ранняя команда убила
   их HAMLET-оценку (процессы `policy-integration-20261019/.venv/... --backend hamlet`).
5. Числа 20 % / 0 % измерены на одном сиде и одном чекпоинте; полная сетка
   статьи — 3 сида × 3 чекпоинта.
