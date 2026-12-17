# Распознавание рукописного текста на кириллице

**Цель проекта** — распознавать на изображениях рукописный текст на кириллице. В тексте допускаются только кириллические русского алфавита буквы, обычные пробелы, арабские цифры от `0` до `9` и знаки препинания `( ) - , . ; : ? ! « » [ ] '`.

**Обученный классификатор** распознаёт один рукописный символ на изображении. У него 43 класса — 33 русские буквы, включая Ё, и 10 цифр. Буквы возвращаются в верхнем регистре. Команды обучения и распознавания отдельных символов ниже используют эту модель.

**[Распознавание строк и листов](#обучение-и-распознавание-строк)** использует CRNN с CTC и опциональный автоэнкодер восстановления. [Протокол исследования](docs/EXPERIMENTS.md) сравнивает обе ветки на одинаковых строках по 14 условиям. Для научных выводов требуется завершённое обучение и оценка на Test.

## Обучение и распознавание строк

Команды запускаются из корня проекта в установленной `.venv`. Подготовка создаёт манифесты из `data/archive`. Для уже созданного каталога при необходимости используйте `--verify`.

```powershell
python scripts/prepare_cyrillic.py
python -m pytest
python scripts/train_crnn.py --epochs 1 --train-limit 128 --val-limit 32 --device cpu --output artifacts/crnn/pilot-01
python scripts/train_autoencoder.py --epochs 1 --train-limit 128 --val-limit 32 --device cpu --crnn-checkpoint artifacts/crnn/pilot-01/best.pt --output artifacts/dae/pilot-01
python scripts/compare_models.py --limit 32 --device cpu --crnn-checkpoint artifacts/crnn/pilot-01/best.pt --dae-checkpoint artifacts/dae/pilot-01/best.pt --output artifacts/comparison/pilot-val-01
python scripts/plot_comparison.py artifacts/comparison/pilot-val-01 --output artifacts/comparison/pilot-val-01/report
```

Каждый запуск создаёт новый каталог. Минимальный бюджет выше служит проверкой процесса. Для основного обучения задайте согласованный бюджет эпох и уберите ограничения выборок, оставив одинаковые параметры отбора train у обеих моделей. Для продолжения CRNN передайте `--resume <путь-к-last.pt>`, те же параметры обучения и новое суммарное число эпох. `best.pt` выбирается по Validation.

Для итоговой оценки после Validation запустите ту же команду сравнения с теми же параметрами, `--split test --validated-run <каталог-сравнения-на-val>` и новым `--output`. Скрипт сверяет протокол, отпечатки данных и контрольных точек, а также программное окружение.

```powershell
python scripts/recognize.py --mode line --input line.png --checkpoint artifacts/crnn/pilot-01/best.pt --output artifacts/demo/line-01
python scripts/recognize.py --mode page --input page.jpg --checkpoint artifacts/crnn/pilot-01/best.pt --dae-checkpoint artifacts/dae/pilot-01/best.pt --restore --output artifacts/demo/page-01
```

Пример использует пилотные веса. Для демонстрации качества подставьте контрольные точки основного обучения. Режим страницы рассчитан на один столбец горизонтальных строк с промежутками. Выход включает UTF-8 текст, `lines.json`, `overlay.png`, исходные grayscale-вырезки и при `--restore` восстановленные строки высотой 32 px. Координаты в JSON относятся к листу после EXIF-поворота, правые и нижние границы исключаются. Уберите оба флага `--restore` и `--dae-checkpoint` для прямого прохода через CRNN.

## Распознавание в рабочей папке

Если окружение и веса классификатора уже подготовлены, запустите пример из корня проекта.

```bash
source .venv/bin/activate
python scripts/predict.py artifacts/handwriting-v2/cnn3/best.pt data/processed/handwriting/test/Ж/0001.png
```

Замените последний путь своим PNG или JPEG. Оставьте небольшой отступ вокруг символа, сохраните точки над Ё и дугу над Й. Подойдут тёмные штрихи на светлом или прозрачном фоне и светлые на тёмном. Избегайте линеек, рамок, теней и соседних букв.

Команда выдаёт три варианта в порядке убывания оценки. Для одного ответа добавьте `--top-k 1`. Поле `score` — значение softmax без калибровки. Пустое или почти однородное изображение вызовет ошибку. Для других входов модель выбирает класс из алфавита, даже если на изображении посторонний объект. Фильтра для определения стиля письма нет.

Если формат поля известен заранее, задайте `--kind digit` для цифр или `--kind letter` для русских букв. В этом режиме softmax вычисляется только среди допустимых ответов. Для смешанных полей оставьте `--kind all`, установленный по умолчанию. В Python те же значения передаются аргументом `kind`.

При обработке нескольких вырезок загрузите модель один раз.

```python
from pathlib import Path
from PIL import Image
from ml_project.inference import load_model, predict
from ml_project.utils import select_device

model = load_model(Path("artifacts/handwriting-v2/cnn3/best.pt"), select_device("auto"))
with Image.open("data/processed/handwriting/test/7/0001.png") as image:
    print(predict(model, image, top_k=1))
```

Для собственных изображений достаточно установленного пакета и доверенного файла `best.pt` версии 2. Загрузка весов предыдущей модели для печатных знаков заблокирована.

## Воспроизведение с нуля

Проверено на macOS arm64, Python 3.13.3 и CPU. Зависимости зафиксированы в [requirements.txt](requirements.txt). В Git хранится `data/archive`. Исходные архивы CoMNIST и MNIST, подготовленные вырезки и результаты экспериментов исключены из Git.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pytest
```

Если папка `data/processed/handwriting` уже подготовлена, пропустите загрузку и подготовку. Для нового окружения скачайте [CoMNIST](https://www.kaggle.com/datasets/gregvial/comnist) и [MNIST](https://keras.io/api/datasets/mnist/) в исходных форматах. Распаковывать архивы вручную не требуется.

```bash
mkdir -p data/raw
curl -fL https://www.kaggle.com/api/v1/datasets/download/gregvial/comnist -o data/raw/comnist.zip
curl -fL https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz -o data/raw/mnist.npz
python scripts/prepare.py
```

Подготовка сохраняет PNG по выборкам и классам, а также `manifest.json` с контрольными суммами исходных архивов, количеством примеров и отбраковкой. Для повторной подготовки укажите в копии конфигурации новый `data_dir` и передайте её через `--config` в обе команды подготовки и обучения.

```bash
python scripts/train.py --config configs/default.json --output artifacts/new-run
python scripts/evaluate.py artifacts/new-run
python scripts/plot.py artifacts/new-run
```

У каждого эксперимента должен быть новый каталог. По умолчанию используется трёхблочная CNN. В [configs/default.json](configs/default.json) режим `auto` выбирает CUDA, MPS или CPU в порядке доступности. [configs/portable.json](configs/portable.json) задаёт CPU явно. Результаты на разных устройствах могут различаться.

В каталоге запуска `summary.json` содержит путь к лучшим весам и итоговые метрики. Файл `test.json` включает матрицу ошибок в порядке `alphabet`. Строки соответствуют истинным классам, столбцы — предсказаниям. В `cnn3/history.json` записана история по эпохам, а `scripts/plot.py` строит `learning.png`. Повторная оценка проверяет SHA-256 тестовой выборки по `metadata.json`.

## Разделение и проверка Cyrillic Handwriting Dataset

После очистки из 72 169 примеров `train` выделили 1 510 для валидации. Их доля соответствует исходной доле теста с округлением до целого примера (2,092 %). Одинаковые изображения оставили в одной выборке. Тестовые данные не менялись.

| Назначение | Папка с изображениями | Аннотации | Пар |
|---|---|---|---:|
| Обучение | `data/archive/train` | [train.tsv](data/archive/train.tsv) | 70 659 |
| Валидация | `data/archive/val` | [val.tsv](data/archive/val.tsv) | 1 510 |
| Итоговая оценка | `data/archive/test` | [test.tsv](data/archive/test.tsv) | 1 542 |
| **Всего** | | | **73 711** |

[Метод разделения и контрольные суммы](docs/DATASET.md#разделение-обучающей-выборки) относятся к словам и фрагментам строк. Текущая CNN обучается на отдельных символах из `data/processed/handwriting`.

Из корня проекта в активированном окружении запустите

```bash
python scripts/validate_cyrillic.py
```

Команда сверяет каждую из трёх папок с одноимённым TSV. Для другого корня укажите `--root` и путь к каталогу со всеми тремя выборками. В каждой строке TSV без заголовка ожидаются имя файла и непустой текст, разделённые табуляцией. Кодировка — UTF-8.

Pillow проверяет структуру файлов и полностью декодирует изображения. Скрипт сообщает о повреждённых файлах, некорректных строках, повторяющихся именах, пропущенных изображениях и аннотациях. Соответствие проверяется по имени файла внутри выборки. Для оценки точности расшифровки почерка потребуется отдельная проверка.

Валидатор проверяет аннотации по набору символов из описания проекта. Например, кавычки `« »` и прямой апостроф `'` допустимы, а двойная кавычка `"` внутри текста, косая черта `/` и знак процента `%` вызывают ошибку. Для каждой строки с недопустимыми символами скрипт показывает номер строки TSV, имя изображения, символы и их коды Unicode.

Для поиска дубликатов между выборками скрипт сравнивает размеры изображений и SHA-256 их RGB-пикселей на белом фоне. Отчёт `val` показывает совпадения с `train`, а отчёт `test` — с `train` и `val`. Любое такое совпадение считается ошибкой. Имена файлов, параметры сжатия и аннотации на сравнение не влияют.

Для проверки пустых изображений скрипт накладывает прозрачные участки на белый фон. Если все пиксели одного цвета, изображение считается пустым и это ошибка. Для неоднородных изображений с разницей между максимальной и минимальной яркостью меньше 16 по шкале 0–255 скрипт выводит предупреждение.

Команда оставляет данные без изменений и возвращает код `0` при отсутствии ошибок или `1` при обнаружении ошибок. Предупреждения на код возврата не влияют.

### Подготовленные выборки для CRNN

Для обучения используйте манифесты в `data/processed/cyrillic/`. После проверки осталось **69 670** строк в `train.csv`, **1 484** в `val.csv` и **1 542** в `test.csv`. Все 72 696 входов удовлетворяют условию CTC при высоте 32 px и уменьшении ширины вдвое. Аннотации выбранных строк сохранены дословно. Файлы в `data/archive/` не изменяются.

Для первой сборки запустите из корня проекта в активированном окружении следующую команду. Нужны исходный архив и два журнала проверки из `docs/`. Выполнять ноутбуки перед сборкой не требуется.

```bash
python scripts/prepare_cyrillic.py
```

Для уже созданного каталога используйте проверку. Она повторяет подготовку во временной папке и сравнивает содержимое всех шести файлов побайтово.

```bash
python scripts/prepare_cyrillic.py --verify
```

Для альтернативного каталога укажите `--output` в обеих командах. Сборка не перезаписывает существующий каталог. Результаты исключены из Git вместе с остальными данными в `data/processed/`.

Манифесты ссылаются на исходные файлы. Пример загрузки одной строки с проверкой SHA-256 и применением преобразований в памяти.

```python
import csv
from pathlib import Path

from ml_project.prepare_cyrillic import load_line

with Path("data/processed/cyrillic/train.csv").open(encoding="utf-8", newline="") as file:
    row = next(csv.DictReader(file))
image = load_line(Path("data/archive"), row)
text, input_length = row["text"], int(row["steps"])
```

[Сравнение до и после подготовки, формат манифестов и причины исключений](docs/DATASET.md#подготовленные-выборки-для-crnn)

### Загрузка батчей для CTC

После подготовки манифестов запустите пример из корня проекта. Он загружает первый батч и восстанавливает его подписи из целевых последовательностей.

```python
from ml_project.cyrillic_data import make_loaders

loaders = make_loaders(batch_size=32, num_workers=0, pin_memory=False, seed=42)
train, val, test = loaders["train"], loaders["val"], loaders["test"]
codec = train.dataset.codec
batch = next(iter(train))
print(batch.images.shape, batch.targets.shape, codec.num_classes)
sequences = batch.targets.split(batch.target_lengths.tolist())
assert [codec.decode(ids) for ids in sequences] == batch.texts
```

По умолчанию включена [группировка по ширине](docs/DATASET.md#группировка-по-ширине). Для `train` размер группы равен `batch_size * bucket_size_multiplier`. При настройках по умолчанию это 32 × 100 = 3 200 строк. Все выборки сохраняют неполный батч.

**Перед каждым обучающим проходом вызывайте `train.batch_sampler.set_epoch(epoch)`** при включённой группировке. Начальная эпоха равна 0. Пока номер не изменён, повторные проходы и диагностические вызовы `next(iter(train))` дают тот же порядок батчей. Можно сразу выбрать любую эпоху.

```python
train.batch_sampler.set_epoch(7)
first = next(iter(train))
assert first.filenames == next(iter(train)).filenames
```

Для [возобновления с контрольной точки](docs/DATASET.md#возобновление-прохода) сохраните номер эпохи, параметры загрузчика и число уже обработанных батчей. Восстановите тот же манифест и задайте эпоху до создания итератора.

В `val` и `test` строки идут по возрастанию ширины независимо от эпохи. Для сопоставления с манифестом используйте `batch.filenames` внутри соответствующей выборки. Режим `bucketing=False` возвращает прежнее случайное перемешивание `train` и порядок CSV для `val` и `test`. В этом режиме стандартный sampler PyTorch не использует `set_epoch()`. Дополнение справа до ширины самого широкого изображения в батче действует в обоих режимах.

```python
plain = make_loaders(bucketing=False, seed=42)
grouped = make_loaders(batch_size=32, bucket_size_multiplier=20, seed=42)
```

Для других путей передайте в `make_loaders` аргументы `archive` и `processed` типа `pathlib.Path`. Для воспроизведения [сравнения множителей](docs/DATASET.md#сравнение-множителей) запустите из корня проекта два обхода каждого режима в прямом и обратном порядке. Скрипт выводит CSV со статистикой по выборкам.

```bash
mkdir -p artifacts/cyrillic-bucketing
python scripts/benchmark_cyrillic.py > artifacts/cyrillic-bucketing/benchmark-set-epoch.csv
```

Обычный `python -m pytest` проверяет компоненты на небольших временных данных. Следующая команда дополнительно проверяет загрузку с одним рабочим процессом и выполняет [полный проход](docs/DATASET.md#батчи-pytorch-и-проверка-ctc) по всем трём выборкам. Нужны исходные изображения, готовые манифесты и доступ к разделяемой памяти PyTorch.

```bash
RUN_CYRILLIC_FULL=1 python -m pytest -q -s tests/test_width_bucketing.py tests/test_cyrillic_data.py tests/test_cyrillic_pipeline_full.py
```

### Парные данные Corruptor

[`PairedCyrillicDataset`](src/ml_project/paired_data.py) читает готовый каталог запуска `generate_lines.py` по [файловому контракту](docs/DATASET.md#парные-изображения-corruptor). Пакет Corruptor для загрузки не нужен. Передайте корень с `config.json` схемы 1, завершённым `report.json`, манифестом и PNG нужной выборки. Поддерживаются `single`, `random` и `full`. Для `val` достаточно данных этой выборки, её исходного CSV, алфавита train и сводки, если она указана в конфигурации. Каталог очищенных манифестов задаёт `processed`, по умолчанию `data/processed/cyrillic`.

Пример для полного запуска на Validation из соседнего каталога. Путь можно заменить на каталог с копией результатов.

```python
from pathlib import Path
from ml_project.paired_data import PairedCyrillicDataset, make_paired_loader

root = Path("../Digital-data-corruptor/output/val-full")
pairs = PairedCyrillicDataset(root, "val")
sample = pairs[0]
assert sample.original.shape == sample.corrupted.shape

loader = make_paired_loader(
    root, "val", mode="paired", corruption_type="gaussian_noise", severity="heavy",
    batch_size=32, num_workers=0, pin_memory=False, seed=42,
    bucketing=True, bucket_size_multiplier=100,
)
batch = next(iter(loader))
assert batch.original_images.shape == batch.corrupted_images.shape
mask = batch.valid_mask()
print(batch.source_ids[0], batch.texts[0], batch.widths[0], batch.input_lengths[0])
targets = batch.targets.split(batch.target_lengths.tolist())
assert [loader.dataset.codec.decode(t) for t in targets] == batch.texts
```

Фильтры можно сочетать. Пустая выборка или неизвестный идентификатор вызывают `ValueError`. Для сравнения результатов используйте `source_id`, а внутри одного источника также тип и уровень искажения.

```python
originals = PairedCyrillicDataset(root, "val", mode="original")
noise = make_paired_loader(root, "val", mode="corrupted", corruption_type="gaussian_noise")
medium = make_paired_loader(root, "val", severity="medium")
debug = make_paired_loader(root, "val", source_ids=[sample.source_id], bucketing=False)
```

В режиме `original` каждый источник встречается один раз. В `corrupted` каждая выбранная копия даёт один элемент. Поля отсутствующей стороны равны `None`. В CRNN передавайте выбранный тензор и `batch.input_lengths`. Для `train` с группировкой перед каждой эпохой вызывайте `loader.batch_sampler.set_epoch(epoch)`. Изображения проверяются при чтении. Чтобы проверить все PNG, пройдите загрузчик `paired` без фильтров до конца.

Первая команда выполняет автономные тесты, вторая также включает проверки с локальными данными и рабочими процессами PyTorch. Последняя команда печатает результаты [сравнения загрузчиков](docs/DATASET.md#скорость-загрузки-пар) в CSV.

```bash
MPLBACKEND=Agg python -m pytest -q
ROOT="../Digital-data-corruptor/output/val-full"
MPLBACKEND=Agg RUN_CYRILLIC_FULL=1 CORRUPTOR_VAL_FULL="$ROOT" python -m pytest -q
CORRUPTOR_VAL_FULL="$ROOT" python -m pytest -q -s tests/test_paired_pipeline_full.py
python scripts/benchmark_paired.py "$ROOT"
```

### Baseline CRNN для строк

После [подготовки манифестов](#подготовленные-выборки-для-crnn) можно проверить прямой проход и потери на CPU. Пример использует первый батч train с разными длинами последовательностей при включённой группировке.

```python
import torch

from ml_project.crnn import CRNN
from ml_project.cyrillic_data import make_loaders

torch.manual_seed(42)
train = make_loaders(batch_size=32, seed=42)["train"]
codec = train.dataset.codec
model = CRNN(num_classes=codec.num_classes).eval()
batch = next(b for b in train if b.input_lengths.min() < b.input_lengths.max())
assert torch.equal(model.output_lengths(batch.widths), batch.input_lengths)

with torch.inference_mode():
    logits = model(batch.images, batch.input_lengths)
    criterion = torch.nn.CTCLoss(blank=codec.blank, reduction="none", zero_infinity=False)
    losses = criterion(
        logits.log_softmax(2), batch.targets, batch.input_lengths, batch.target_lengths
    )
    assert torch.isfinite(losses).all()

print(sum(p.numel() for p in model.parameters() if p.requires_grad))
print(batch.images.shape, logits.shape, losses.shape)
```

Для текущего алфавита из 87 символов и blank модель содержит **1 791 800** обучаемых параметров. В примере вход имеет форму `[32, 1, 32, 94]`, логиты — `[47, 32, 88]`, потери — `[32]`. Строка шириной 93 px даёт 46 шагов, остальные 31 строка шириной 94 px — по 47. В `forward` и CTC передавайте готовые `batch.input_lengths` без повторного деления на два.

[Тесты CRNN](tests/test_crnn.py) проверяют формы тензоров, порядок строк, padding, градиенты, один шаг оптимизации и восстановление `state_dict`. Вторая команда дополнительно сверяет длины по всем манифестам, запускает CNN на одном изображении каждой встречающейся ширины и проверяет CRNN на полных и неполных батчах train, val и test. Обновление весов на реальных данных выполняется только на одном батче train.

```bash
python -m pytest -q tests/test_crnn.py
RUN_CYRILLIC_FULL=1 python -m pytest -q -s tests/test_crnn.py
```

[Промежуточные размеры](docs/ARCHITECTURE.md#baseline-crnn) и [обоснование по данным EDA](docs/DECISIONS.md#baseline-crnn-для-строк). Конечность потерь подтверждает возможность вычислить CTC. Качество чтения строк пока не измерялось.

### Декодирование CTC и метрики строк

[`ctc_greedy_decode`](src/ml_project/decoding.py) принимает логиты `[T, B, C]` без softmax, длины `[B]` в шагах CNN и существующий `TextCodec`. Для каждой строки декодер выбирает классы через `argmax`, оставляет только первые `input_lengths[i]` шагов, объединяет соседние повторы и удаляет blank. Так `К А С blank С А` превращается в `КАССА`. Результат — список строк в порядке батча.

Если на шаге `0 ≤ t < input_lengths[i]` хотя бы один класс имеет значение `NaN`, `+inf` или `-inf`, декодер до вызова `argmax` выдаёт `ValueError` с индексом изображения и номером шага. Оба индекса отсчитываются от нуля. Значения в дополнении справа игнорируются.

Пример на первом батче Validation после подготовки манифестов. Случайные веса позволяют проверить передачу данных. Значения метрик для этих весов не характеризуют качество обученной модели.

```python
import torch

from ml_project.crnn import CRNN
from ml_project.cyrillic_data import CyrillicDataset, collate_fn, make_line_loader
from ml_project.decoding import ctc_greedy_decode
from ml_project.metrics import MetricAccumulator, compute_metrics

torch.manual_seed(42)
val = CyrillicDataset("val")
loader = make_line_loader(
    val, (int(r["input_width"]) for r in val.rows), "val", collate_fn, batch_size=32
)
model = CRNN(val.codec.num_classes).eval()
batch = next(iter(loader))
with torch.inference_mode():
    logits = model(batch.images, batch.input_lengths)
    predictions = ctc_greedy_decode(logits, batch.input_lengths, val.codec)

assert len(predictions) == len(batch.texts)
print(compute_metrics("мой кот", "мой кит"))  # CER = 1/7, WER = 1/2
metrics = MetricAccumulator()
metrics.update_batch(batch.texts, predictions)
print(metrics.compute())
metrics.reset()
metrics.update("кот", "кит")
metrics.update_batch(["мой кот"], ["мой кот"])
assert metrics.compute().cer == 1 / 10
```

Для оценки выборки создайте накопитель до цикла, вызывайте `update_batch` на каждом батче и `compute()` после прохода. CER и WER делят суммарное число правок на суммарное число эталонных символов и слов соответственно. Exact Match Accuracy показывает долю дословных совпадений. При нулевом знаменателе соответствующая метрика равна `None`. [Правила сравнения и граничные случаи](docs/DECISIONS.md#декодирование-и-метрики-строк).

#### Записи и группы

Продолжение примера. Для `LineBatch` один раз постройте индекс по манифесту своей выборки. После сортировки по ширине каждая запись получает свой `source_id` по имени файла.

```python
from ml_project.recognition import GroupedMetrics, recognition_records, source_index

ids = source_index(val)
originals = recognition_records(batch, predictions, source_ids=ids)
assert originals[0].source_id == ids[batch.filenames[0]]
assert originals[0].corruption_type is originals[0].severity is None
```

Для [данных Corruptor](#парные-данные-corruptor) идентификаторы уже есть в батче. Ниже пример с одним батчем искажённых входов. В режиме `paired` для исходной стороны используйте `pair.original_images` и `side="original"`. Для общей оценки оригиналов используйте `CyrillicDataset` или `mode="original"`, чтобы учесть каждый источник один раз.

```python
from pathlib import Path
from ml_project.paired_data import make_paired_loader

root = Path("../Digital-data-corruptor/output/val-full")
pairs = make_paired_loader(root, "val", mode="corrupted", batch_size=32)
pair = next(iter(pairs))
with torch.inference_mode():
    output = model(pair.corrupted_images, pair.input_lengths)
    texts = ctc_greedy_decode(output, pair.input_lengths, pairs.dataset.codec)

records = recognition_records(pair, texts, side="corrupted")
groups = GroupedMetrics()
groups.update_batch(records)
result = groups.compute()
print(result.overall, result.by_type, result.by_severity, result.by_variant)
```

`overall` учитывает все переданные записи, `original` только исходные. Словари для копий содержат встреченные типы, уровни и ключи `(corruption_type, severity)`. Для каждого условия A1–B2 используйте отдельный накопитель.

Для сохранения записей вызовите `write_jsonl(path, records)` из `ml_project.recognition`. Можно передать генератор за весь проход. Функция пишет по одному объекту UTF-8 на строку и публикует файл только после успешной записи всех результатов. Пустой набор даёт пустой файл. Если путь занят, в том числе другим процессом во время записи, возникает `FileExistsError`. Для [атомарной публикации](docs/ARCHITECTURE.md#декодирование-и-оценка-строк) нужна файловая система с поддержкой жёстких ссылок. Сохраняйте результаты разных моделей в отдельных каталогах.

#### Проверки декодирования

Первая команда выполняет автономные тесты новых модулей. Вторая требует подготовленный Validation, исходные изображения и готовый полный запуск Corruptor.

```bash
python -m pytest -q tests/test_decoding.py tests/test_metrics.py tests/test_recognition.py
CORRUPTOR_VAL_FULL="../Digital-data-corruptor/output/val-full" python -m pytest -q -s tests/test_recognition_full.py
```

На CPU проверены 1 484 оригинала и 17 808 копий. Для пяти парных батчей максимальной шириной 24, 80, 114, 128 и 374 px проверены обе стороны. Принудительная замена выходных шагов за пределами действительных длин сохранила предсказания. **На искусственных логитах из эталонов** восстановлены все 1 484 подписи, включая 121 с соседними повторами. CER и WER равны 0, Exact Match Accuracy равна 1.

### Исследование данных для CRNN

Четыре выполненных ноутбука исследуют `train`, `val` и `test` раздельно. Конфигурация CTC, наблюдаемый алфавит и параметры стандартизации получены только по `train`. Для воспроизведения запустите ноутбуки в указанном порядке.

1. [Длины и CTC](notebooks/cyrillic_dataset_eda.ipynb) формирует построчные таблицы и фиксирует конфигурацию.
2. [Качество изображений](notebooks/image_quality_analysis.ipynb) измеряет пропорции, яркость, контраст, резкость и шум, проверяет форматы и прозрачность, сохраняет хеши пикселей и статистику групп файлов.
3. [Символы и разметка](notebooks/character_distribution.ipynb) проверяет покрытие алфавита, дубли и противоречивые подписи.
4. [Предобработка](notebooks/preprocessing_experiments.ipynb) сравнивает варианты ориентации и нормализации с использованием [журнала визуальной проверки](docs/cyrillic_orientation_review.csv).

В исходном `train` обнаружено 36 групп одинаковых изображений с разными подписями, в `val` ещё три. После предложенных поворотов при высоте 32 px и уменьшении ширины вдвое для одного обучающего примера не хватало шагов CTC. При подготовке манифестов этот пример исключили из-за неоднозначной ориентации. [Методика, результаты и ограничения](docs/DATASET.md#исследование-длин-и-совместимости-с-ctc).

Установите проект по инструкции выше. В окружении с Jupyter запустите все ячейки сверху вниз или выполните из корня проекта следующие команды. Первая команда нужна только при отсутствии инструментов запуска ноутбуков.

```bash
python -m pip install ipykernel nbconvert
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 \
  notebooks/cyrillic_dataset_eda.ipynb notebooks/image_quality_analysis.ipynb \
  notebooks/character_distribution.ipynb notebooks/preprocessing_experiments.ipynb
```

Запуск обновляет вывод ячеек и локальные таблицы и рисунки в `artifacts/cyrillic-eda/`. Этот каталог исключён из Git. Исходные изображения и TSV используются только для чтения. После смены версии данных повторите все расчёты и проверьте актуальность журнала ориентации.

### Очистка Cyrillic Handwriting Dataset 15 декабря 2026 года

Из папок `data/archive/train` и `data/archive/test` удалены **119 PNG**. Для 92 изображений со знаками `/`, `"` или `%` удалены и соответствующие строки TSV. Ещё 8 обучающих изображений удалены из-за недопустимых символов в ранее исключённых аннотациях. **19 изображений удалены из обучающей выборки, потому что такие же изображения уже есть в тестовой выборке.** Все 19 тестовых экземпляров сохранены.

| Выборка | Удалено PNG | Удалено строк TSV при этой очистке | Пар после очистки, до выделения `val` |
|---|---:|---:|---:|
| `train` | 117 | 90 | 72 169 |
| `test` | 2 | 2 | 1 542 |
| **Всего** | **119** | **92** | **73 711** |

<details>
<summary>92 изображения, удалённые вместе с аннотациями</summary>

| Выборка | Причина | PNG | Имена файлов |
|---|---|---:|---|
| `train` | Косая черта `/` | 44 | `aa2131.png`, `ab4318.png`, `ab7280.png`, `ab7782.png`, `ae2272.png`, `ahh1988.png`, `ao292.png`, `as2360.png`, `as2368.png`, `as5061.png`, `as6131.png`, `as7366.png`, `as7389.png`, `as7470.png`, `as7954.png`, `auu2385.png`, `auu976.png`, `ax6531.png`, `ay1563.png`, `ay3522.png`, `ay645.png`, `ay8202.png`, `az3642.png`, `mt536.png`, `rc5197.png`, `ut145.png`, `ut146.png`, `ut149.png`, `ut150.png`, `ut62.png`, `www12484.png`, `yob10911.png`, `yob11767.png`, `yob13463.png`, `yob14575.png`, `yob16581.png`, `yob16628.png`, `yob17249.png`, `yob19357.png`, `yob19403.png`, `yob19726.png`, `yob20470.png`, `yob20539.png`, `yob9633.png` |
| `train` | Прямая двойная кавычка `"` в тексте | 32 | `aa2100.png`, `aa2581.png`, `aa3940.png`, `ab3898.png`, `ab3958.png`, `ab3979.png`, `ab4938.png`, `au881.png`, `auu17751.png`, `auu2088.png`, `auu382.png`, `ax4874.png`, `ax5257.png`, `ay3635.png`, `das6094.png`, `das710.png`, `das7457.png`, `das7543.png`, `das7645.png`, `das92.png`, `iu61.png`, `iu65.png`, `iu69.png`, `iu76.png`, `iu77.png`, `n123.png`, `rc5204.png`, `vb349.png`, `vb655.png`, `www10130.png`, `www11690.png`, `yob12774.png` |
| `train` | Знак процента `%` | 14 | `ab1204.png`, `ab3421.png`, `ab411.png`, `ab4496.png`, `ab5519.png`, `ab7868.png`, `ag4080.png`, `ag4371.png`, `ahh1120.png`, `ahh4491.png`, `ahh4508.png`, `az6362.png`, `dem7274.png`, `ib2366.png` |
| `test` | Косая черта `/` | 2 | `test1571.png`, `test804.png` |

</details>

<details>
<summary>8 изображений с недопустимыми символами в ранее исключённых аннотациях</summary>

| Выборка | Причина | PNG | Имена файлов |
|---|---|---:|---|
| `train` | Знак номера `№` | 3 | `das2048.png`, `das6455.png`, `www10126.png` |
| `train` | Латинская буква `h` | 1 | `dem35055.png` |
| `train` | Латинские буквы `x` и `y` | 1 | `pe14330.png` |
| `train` | Латинская буква `R` | 1 | `pe4578.png` |
| `train` | Знак равенства `=` | 1 | `pe649.png` |
| `train` | Знак сложения `+` | 1 | `www12217.png` |

</details>

<details>
<summary>19 изображений, удалённых из train из-за точного совпадения с изображениями в test</summary>

| Выборка | Причина | PNG | Имена файлов |
|---|---|---:|---|
| `train` | Точные копии изображений из тестовой выборки | 19 | `rc186.png`, `rc206.png`, `rc270.png`, `rc272.png`, `rc275.png`, `rc281.png`, `rc283.png`, `rc285.png`, `rc290.png`, `rc292.png`, `rc294.png`, `rc296.png`, `rc299.png`, `rc303.png`, `rc309.png`, `rc313.png`, `rc315.png`, `rc317.png`, `rc3217.png` |

</details>

[Описание датасетов, история изменений и соответствие дубликатов](docs/DATASET.md)

## Обучение на своём почерке

1. Разделите исходные документы по авторам на `train`, `val` и `test`, затем вырежьте по одному символу. Если автор один, разделите хотя бы страницы и сеансы письма.
2. Создайте внутри каждой выборки по каталогу на каждый из 43 классов. Например, `data/my/train/Ё/001.png`, `data/my/val/7/002.jpg` и `data/my/test/Я/003.png`. Строчные названия букв допустимы. Поддерживаются PNG, JPG, JPEG, BMP и TIFF.
3. Скопируйте `configs/default.json` в `configs/my.json` и задайте `"data_dir": "data/my"`. Для готовых папок шаг `prepare.py` пропускается.
4. Запустите `python scripts/train.py --config configs/my.json --output artifacts/my-run`. Модель обучится с нуля.

Загрузчик проверяет все классы и совпадения подготовленных вырезок между выборками. Похожие изображения из одной страницы следует контролировать при разметке.

[Решения и результаты эксперимента](docs/DECISIONS.md) · [Архитектура](docs/ARCHITECTURE.md) · [Технологический стек](docs/TECH_STACK.md)
