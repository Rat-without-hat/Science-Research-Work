# Распознавание рукописных букв и цифр

CNN принимает изображение **одного рукописного символа**. Возможны 43 ответа — 33 русские буквы, включая Ё, и цифры 0–9. Буквы возвращаются в верхнем регистре. Слова и страницы нужно заранее разделить на символы.

## Распознавание в рабочей папке

Окружение и обученные веса уже есть локально. Запустите пример из корня проекта.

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

Проверено на macOS arm64, Python 3.13.3 и CPU. Зависимости зафиксированы в [requirements.txt](requirements.txt). Данные и результаты экспериментов исключены из Git.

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

## Проверка Cyrillic Handwriting Dataset

Из корня проекта в активированном окружении запустите

```bash
python scripts/validate_cyrillic.py
```

По умолчанию команда сверяет папку `data/archive/train` с `data/archive/train.tsv` и папку `data/archive/test` с `data/archive/test.tsv`. Другой корень можно указать через `--root`. В каждой строке TSV без заголовка ожидаются имя файла и непустой текст, разделённые табуляцией. Кодировка — UTF-8.

Pillow проверяет структуру файлов и полностью декодирует изображения. Скрипт сообщает о повреждённых файлах, некорректных строках, повторяющихся именах, пропущенных изображениях и аннотациях. Соответствие проверяется по имени файла внутри выборки. Для оценки точности расшифровки почерка потребуется отдельная проверка.

Команда оставляет данные без изменений и возвращает код `0` при успешной проверке или `1` при обнаружении ошибок.

## Обучение на своём почерке

1. Разделите исходные документы по авторам на `train`, `val` и `test`, затем вырежьте по одному символу. Если автор один, разделите хотя бы страницы и сеансы письма.
2. Создайте внутри каждой выборки по каталогу на каждый из 43 классов. Например, `data/my/train/Ё/001.png`, `data/my/val/7/002.jpg` и `data/my/test/Я/003.png`. Строчные названия букв допустимы. Поддерживаются PNG, JPG, JPEG, BMP и TIFF.
3. Скопируйте `configs/default.json` в `configs/my.json` и задайте `"data_dir": "data/my"`. Для готовых папок шаг `prepare.py` пропускается.
4. Запустите `python scripts/train.py --config configs/my.json --output artifacts/my-run`. Модель обучится с нуля.

Загрузчик проверяет все классы и совпадения подготовленных вырезок между выборками. Похожие изображения из одной страницы следует контролировать при разметке.

[Решения и результаты эксперимента](docs/DECISIONS.md) · [Архитектура](docs/ARCHITECTURE.md) · [Технологический стек](docs/TECH_STACK.md)
