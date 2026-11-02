# HAMLET на нашем корпусе: отклонения от авторов

Дата: 2026-11-01. Ветка HAMLET `n1.5` (`3ec4cd65c996614adf14a94db0f879798699d8de`),
worktree `~/hamlet-n15` на узле `gangway`, базовая модель `nvidia/GR00T-N1.5-3B`.
Наши конфиги данных: `utils/policies/fetch_hamlet.py` (копия в `~/hamlet-n15/fetch_hamlet.py`).
Эталон авторов для memory-бенчмарков: `third_party/hamlet/gr00t/configs/data/robomme_config.py`
и `robomme_modality.json` (ветка main / N1.6).

## 1. Камеры разного разрешения → раздвоенные видео-трансформы

Наш корпус во всех шести задачах: `left_base_camera_link` 256×256, `right_base_camera_link`
256×256, `fetch_hand` **128×128**.

`VideoCrop.get_transform` требует одинакового разрешения у всех ключей одного трансформа
(`gr00t/data/transform/video.py:247-250`):

```python
assert (
    len(set(self.original_resolutions.values())) == 1
), f"All video keys must have the same resolution, got: {self.original_resolutions}"
```

У авторов этот assert никогда не срабатывает: RoboCasa рендерит все камеры одним размером, и
их конфиги применяют `VideoCrop/VideoResize/VideoColorJitter` сразу ко всему списку ключей.

Наш обход (`_video_transforms` в `utils/policies/fetch_hamlet.py`): цепочка
`VideoToTensor → VideoCrop(scale=0.95) → VideoResize(224,224) → VideoColorJitter` применяется
отдельно для группы базовых камер (`BASE_VIEWS`) и отдельно для кистевой (`HAND_VIEWS`),
после чего `VideoToNumpy` получает сразу все ключи. `ConcatTransform` работает уже с
одинаковыми 224×224.

Побочный эффект: `VideoColorJitter` сэмплирует коэффициенты для каждой группы независимо, то
есть базовые виды и кистевая аугментируются разными параметрами. На обучение влияет
нейтрально (в eval-режиме jitter'а нет вообще). Перекодирование корпуса не потребовалось —
апскейл 128→256 информации не добавляет.

## 2. Состав видов

Авторы для RoboMME берут **две** камеры — фронтальную и кистевую:

```python
"video": ModalityConfig(delta_indices=[0], modality_keys=["front_view", "wrist_view"])
```

В нашем конфиге по умолчанию все три вида (`FetchHamletDataConfig`, 12 кадров-слотов в окне
истории K=4), а вариант «как у авторов» — классы `*PaperViews` (`video.image` +
`video.wrist_image`, 8 слотов). Третий вид (`video.side_image`, правая базовая камера) — наше
дополнение, он стоит ~50 % времени vision-энкодера.

## 3. Действия и состояние

| | авторы (RoboMME, N1.6) | у нас |
|---|---|---|
| state | `joint_position` 0-7 + `gripper_position` 7-8 (8 значений) | 12 значений: `single_arm` 0-7, `gripper` 7-8, `base_motion` 8-11, `torso` 11-12 |
| action | `joint_position` 0-7 + `gripper_close` 7-8, `ABSOLUTE` (8) | 13 значений: те же + базa 8-11, торс 11-12, флаг `control_mode` 12-13 |
| чанк | `delta_indices=list(range(40))` | `range(40)`, как у авторов; stride истории — явный `--memory-stride 16` |

Корпус собран с `control_mode="pd_joint_pos"` (`utils/collection/profile.py:145` проверяет
`env.action_space.shape == (13,)`), поэтому действия — **цели по суставам**, а не поза
схвата. Отсюда: `state_target_rotations = {}` и никаких `rotation_6d`/`axis_angle`, всё
непрерывное нормируется `min_max`, флаг `control_mode` — `binary`.

## 4. Частота и нарезка

Корпус записан на **10 Гц** (`meta/info.json: fps 10.0`). Окно истории `[-48,-32,-16,0]` при
`--memory-window 4 --memory-stride 16` покрывает 4.8 с; шаг истории 16 кадров = 1.6 с и
совпадает с `--execution-horizon 16` при оценке (политика вызывается раз в 16 шагов — как
`N_ACTION_STEPS=16` в репо RoboMME).
У авторов частота RoboMME иная, поэтому «столько же кадров» ≠ «столько же секунд» — при
сравнении с числами статьи это надо помнить.

Чтобы получить «чанк 40 + stride 16», лаунчер N1.5 пришлось чуть расширить: там stride
жёстко брался из `len(action_indices)` (`scripts/gr00t_finetune.py:302`), теперь есть флаг
`--memory-stride` (по умолчанию — прежнее поведение). Оригинал сохранён рядом как
`scripts/gr00t_finetune.py.orig-stride`. Проверено смоуком: `[HAMLET] K-step batching:
stride=16 window=48 delta_indices=[-48, -32, -16, 0]`.

## 5. Формат видео (наш конвертер `tools/convert_v30_to_v20.py`)

- Исходный корпус — LeRobot **v3.0**, `video.codec h264`, `pix_fmt yuv444p`; GR00T N1.5 читает
  только **v2.0** (`meta/episodes.jsonl`, `meta/tasks.jsonl`, `meta/modality.json`,
  `data/chunk-XXX/episode_XXXXXX.parquet`, `videos/chunk-XXX/<key>/episode_XXXXXX.mp4`).
- Перекодировано в `yuv420p` (444 не декодируется аппаратно) и **all-intra**
  (`bf=0`, `keyint=1`, `preset veryfast`, `crf 18`): `get_frames_by_timestamps` делает 4
  случайных seek'а на каждую камеру, и при обычном GOP вместо 4 кадров декодировалось бы ~80.
- Итог: 6 задач, 6000 эпизодов, 18 000 mp4, **122 ГБ** в `~/hamlet-v20`.
- `meta/modality.json`: `annotation.human.task_description.original_key = "task_index"` —
  **совпадает** с `robomme_modality.json` авторов (не отклонение, а исправление первого
  варианта конвертера, где стоял несуществующий столбец `task`).

## 6. Прочее, что стоит держать в голове

- У авторов HAMLET для RoboMME action-голова ждёт 8-мерные действия; наша голова
  `max_action_dim=32`, `max_state_dim=64` — паддинг штатный, размерность не ломает.
- `--hamlet-mode tcl` требует конфиг, чей последний трансформ `HamletTclTransform`
  (`scripts/gr00t_finetune.py:337-352`), а `finetune` — `HamletKStepTransform`; для этого
  заведены отдельные классы `FetchTclDataConfig*` и `FetchHamletDataConfig*`.
- Baseline-режим (`--hamlet-mode off`) — `FetchVanillaDataConfig*` (один кадр, без истории).

## 7. Проверено смоуками (3 шага оптимизатора, 1 GPU, batch 1)

Узел `gangway4` (`HostName gangway-gvolovikov4`, ключ `~/.ssh/gangway-gvolovikov4`): 1× H100 80GB
свободна, 192 ядра, `$HOME` = `…/interns/gvolovikov4`, но артефакты из `…/interns/gvolovikov`
доступны по абсолютному пути, поэтому venv/датасет/модель работают там без копирования.

| стадия | конфиг | loss | результат |
|---|---|---|---|
| TCL | `FetchTclDataConfig` (2 базовых вида, до варианта C) | 0.5805 | ОК, 2.1 с/шаг |
| finetune | `FetchHamletDataConfig` (2 базовых вида, до варианта C) | 0.7215 | ОК, 13.0 с/шаг |
| finetune | `FetchHamletDataConfig` (3 вида, вариант C) | 0.7478 | ОК, 11.1 с/шаг |
| TCL | `FetchTclDataConfigPaperViews` (фронт+кисть) | 0.6358 | ОК, 2.3 с/шаг |
| finetune | `FetchHamletDataConfigPaperViews` (фронт+кисть) | 0.7061 | ОК, 9.8 с/шаг |

Первые секунды шага включают холодное декодирование mp4 с NFS, поэтому 10–13 с/шаг — не
пропускная способность. Логи: `~/logs/smoke_3v_g4.log`, `~/logs/smoke_tclpw2.log`,
`~/logs/smoke_ftpw.log`.

Ошибка, найденная при проверке частичного набора видов: `_video_transforms` сначала брал
группу целиком (`BASE_VIEWS` включает `video.side_image`) и для конфига «фронт+кисть»
требовал незадекларированную камеру → `ValueError: Input data does not match the expected
format for VideoToTensor: Key video.side_image not found in data`. Исправлено пересечением
группы с `video_keys`.

