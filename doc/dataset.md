# Датасет `energy_obj`

Локальный датасет детекции объектов электроэнергетики, подготовленный из YOLO-экспортов Label Studio. Используется для обучения через MMDetection (`YOLOTxtDataset`) и Ultralytics YOLO.

## Назначение

Детекция на ортоснимках объектов ЛЭП и подстанций пяти классов. Изображения — большие ортотрансформированные тайлы (~10000×10000 px) с пространственной привязкой; целевые объекты (опоры, трансформаторы, подстанции) — маленькие, поэтому аннотации — это нормализованные боксы в пиксельной системе координат всего тайла.

## История сборки

1. **Базовая сборка** из экспортов Label Studio `energy2` (собран на другой машине, путь сохранён в `metadata.json → source_root`): 211 размеченное + 1 неразмеченное изображение (Alikino-2-8). Регионы: Alikino, Mendeleevo, NPZ_OSKINO, LISTVA, GAZ, KARPOVKA.
2. **Мерж `raw_part2`** — 10 проектов из `data/raw_part2/extracted` (project-7…project-16, экспорты от 2026-10-22): +1369 изображений, датасет вырос до 1581. Разметка осталась в 653 изображениях, 716 оказались без аннотаций.
3. **Прунинг** — 717 неразмеченных изображений (716 из raw_part2 + Alikino-2-8) перенесены в `data/energy_obj_unlabeled` для доразметки. Осталось 864 изображения, все с непустыми метками.
4. **Мерж `raw_part3`** — 2 экспорта (`project-17`, `project-18`) из `data/raw_part3/extracted`: +320 изображений (регионы TURP, Voskr, Chaipzh, MLCHK, BGDSR, z2_35kB_KrObvTO). Оба экспорта 4-классные (без `substation`), поэтому id классов перенесены по имени (+1) скриптом `scripts/normalize_energy_export.py`; побайтовый дубликат `TURP-0-14 — копия.jpg` удалён. Разметка — в 171 изображении, 149 без аннотаций.
5. **Прунинг** — 149 неразмеченных изображений raw_part3 перенесены в `data/energy_obj_unlabeled`. Осталось 1035 изображений, все с непустыми метками.
6. **Удаление `substation`** (2026-12-03) — класс с 7 аннотациями исключён за неимением данных скриптом `scripts/drop_class.py` (id переиндексированы). Итог: 4 класса, 5745 боксов.

Все 1369 изображений raw_part2 учтены (653 в датасете + 716 в пуле), все 320 изображений raw_part3 учтены (171 в датасете + 149 в пуле), потерь нет.

### Проекты-источники raw_part2

| Проект | Регион | Изображений | Размечено |
|---|---|---:|---:|
| project-7 | Силново-Терехино_24-25_03 | 183 | 117 |
| project-8 | zukai | 167 | 102 |
| project-9 | zukai | 84 | 33 |
| project-10 | kusher | 170 | 94 |
| project-11 | Mal_kazan | 103 | 38 |
| project-12 | Obvinsk | 301 | 147 |
| project-13 | Konusyata | 188 | 50 |
| project-14 | 35кВ_1 | 40 | 12 |
| project-15 | 35кВ_2 | 58 | 25 |
| project-16 | savino | 75 | 40 |

### Проекты-источники raw_part3

| Проект | Регион | Изображений | Размечено |
|---|---|---:|---:|
| project-17 | TURP | 178 | 102 |
| project-18 | BGDSR, Chaipzh, MLCHK, Voskr, z2_35kB_KrObvTO | 142 | 69 |

Примечание: в project-17 было 179 файлов, один из них — побайтовая копия `TURP-0-14.jpg` (`TURP-0-14 — копия.jpg`), удалена при нормализации.

## Структура каталогов

```text
data/energy_obj/
├── images/
│   ├── train/          # 735 JPEG-тайлов
│   ├── val/            # 150
│   └── test/           # 150
├── labels/
│   ├── train/          # по одному .txt на изображение (тот же stem)
│   ├── val/
│   └── test/
├── geo/
│   ├── train/          # .jgw (933) и .prj (593) файлы привязки
│   ├── val/
│   └── test/
├── classes.txt         # список классов (порядок = YOLO id)
├── metadata.json       # машиночитаемая сводка (источники, сплиты, классы, конфликты)
└── README.md           # автогенерируемое описание
```

Сплиты намеренно плоские: файл метки ищется по stem'у изображения (`images/train/X.jpg` ↔ `labels/train/X.txt`), как требует `YOLOTxtDataset`.

## Сплиты

Сплиты детерминированы (`--seed 42`). Изображения из исходной сборки сохранили свои сплиты; замерженные из raw_part2 распределены тем же сидом.

| Сплит | Изображений | Боксов |
|---|---:|---:|
| train | 735 | 4029 |
| val | 150 | 901 |
| test | 150 | 815 |
| **итого** | **1035** | **5745** |

Изображения — JPEG, преимущественно 10000×10000 px; краевые тайлы региональных мозаик меньше (например 10000×5226, 4956×10000).

## Классы

Порядок в `classes.txt` задаёт YOLO id (id непрерывны, `class_id_map` не требуется). Класс `substation` (7 аннотаций, необучаем) удалён из датасета 2026-12-03 скриптом `scripts/drop_class.py`:

| id | Имя | Аннотаций | Изображений с классом |
|---|---|---:|---:|
| 0 | `supports 0,4` | 1164 | 149 |
| 1 | `supports 10` | 4277 | 950 |
| 2 | `supports 35` | 187 | 43 |
| 3 | `transformer` | 117 | 97 |

Распределение по сплитам (число боксов):

| id | Класс | train | val | test |
|---|---|---:|---:|---:|
| 0 | supports 0,4 | 819 | 152 | 193 |
| 1 | supports 10 | 2982 | 701 | 594 |
| 2 | supports 35 | 145 | 32 | 10 |
| 3 | transformer | 83 | 16 | 18 |

Заметен сильный дисбаланс: `supports 10` доминирует (74% боксов), `supports 35` и `transformer` редкие — при обучении стоит учитывать (веса классов, аугментации, пороги).

### Рабочая схема классов (с 2026-12-03)

По итогам серии A/B (см. [experiments.md](experiments.md)) принята **2-классная схема обучения**, а `substation` исключён за неимением данных:

- `data/energy_obj` — источник, 4 класса (substation удалён, `scripts/drop_class.py`);
- `data/energy_obj_tiles` — канонический тайловый датасет, 4 класса (12688 чипов);
- `data/energy_obj_tiles_2cls` — рабочая схема: все опоры (`supports 0,4`+`supports 10`+`supports 35`) слиты в `support` (`scripts/prepare_2cls_dataset.py`), 2 класса.

Итоговые 2 класса обучения: `support` (id 0) и `transformer` (id 1). Слияние всех опор дало recall support +0.07 и AP +0.10 (0.4 кВ «колебался» между фоном и классом). Промежуточные варианты (`_3cls`, `_4cls`, `_4cls_os35`) и их раны удалены.

## Именование изображений

Шаблон: `<регион>-<столбец>-<строка>.jpg` — тайл сетки мозаики региона. Регионы датасета: Obvinsk, zukai, Силново-Терехино_24-25_03, kusher, Mendeleevo, Alikino, NPZ_OSKINO, Konusyata, savino, Mal_kazan, 35кВ_2, LISTVA, 35кВ_1, GAZ, KARPOVKA, TURP, Voskr, Chaipzh, MLCHK, BGDSR, z2_35kB_KrObvTO.

Имена должны быть уникальны во всём датасете (плоская выкладка) — скрипт сборки падает при коллизиях.

## Пространственная привязка (geo/)

К каждому тайлу в исходных экспортах шли файлы привязки, они скопированы в `geo/<split>/`:

- `.jgw` — world-файл (6 чисел: размер пикселя X, повороты, размер пикселя Y (отрицательный), координаты левого верхнего угла центра пикселя). 933 шт. — по одному на изображение (нет у region-тайлов TURP из project-17, где привязки не было).
- `.prj` — проекция в WKT. 593 шт. (не у всех тайлов): `MSK МСК-59 зона 1 Пермский край` (Крассовского, Transverse Mercator на основе EPSG-очевидных параметров). Координаты в метрах.

Geo-файлы не нужны для обучения, но позволяют привязать предсказания модели к карте и резать новые тайлы в тех же системах координат.

## Метаданные

`metadata.json` — машиночитаемая сводка: источники (`source_root`, `merge_source_roots`), счётчики (`total_images`, `splits`, `geo_files`), классы с числом аннотаций, список `unmatched_labels` (метки без изображения, не перенесены — 1 файл из energy2), `resolved_label_conflicts` (5 случаев дубликатов меток), `pruned_unlabeled` (указатель на пул доразметки).

## Пул на доразметку

`data/energy_obj_unlabeled/` — 149 изображений с пустыми метками (из raw_part3) и `manifest.json` (исходный сплит каждого изображения). Workflow: разметить в Label Studio → экспорт YOLO → нормализация классов → мерж обратно. Подробности в [annotation.md](annotation.md).

> Примечание: исторически пул также содержал 717 изображений из raw_part2, но в текущем checkout их файлы отсутствуют (справочный указатель в `metadata.json` был перезаписан при последнем прунинге). Размечать следует то, что физически лежит в `data/energy_obj_unlabeled/images/`.

## Пересборка и обновление

```bash
# план без записи файлов
uv run python scripts/prepare_energy_dataset.py --dry-run
# полная пересборка (управляемые файлы перезаписываются)
uv run python scripts/prepare_energy_dataset.py --force
# нормализовать классы нового экспорта (маппинг по имени, дедупликация, чистка мусора)
uv run python scripts/normalize_energy_export.py --root <export root> --dry-run
uv run python scripts/normalize_energy_export.py --root <export root>
# мерж нового экспорта Label Studio
uv run python scripts/prepare_energy_dataset.py --merge --source-root <export root> --dry-run
uv run python scripts/prepare_energy_dataset.py --merge --source-root <export root>
# вынести изображения без аннотаций в пул доразметки
uv run python scripts/prune_unlabeled.py --dry-run
uv run python scripts/prune_unlabeled.py
```

Скрипты перезаписывают `README.md`, `metadata.json`, `classes.txt` и содержимое `images|labels|geo/<split>`; не входящие в список управляемых файлы не трогают.

## Использование в обучении

- MMDetection: `configs/project/energy_obj_tiles_mmdet.toml` (backbone YOLOv3-Darknet53, вход 608 px, `YOLOTxtDataset`; обучение идёт на тайловом варианте `data/energy_obj_tiles`, см. [config_energy_obj_tiles.md](config_energy_obj_tiles.md)). Старые конфиги обучения на целых кадрах (`yolov3_d53_energy_obj_mmdet*.toml`) удалены из репозитория 2026-11-16 как неэффективные.
- Тесты сборки: `tests/test_energy_dataset.py`.
