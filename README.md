# НКС: лабораторные работы 1-3

Вариант: 13

Тема: «Эксперт по Bag-of-Words и TF-IDF»

GitLab MAI недоступен, поэтому проект можно загрузить в обычный GitHub-репозиторий. Веса моделей не добавляются в Git; в репозитории лежат код, датасет, отчеты и инструкции.

## Структура

- `data/raw/bow_tfidf_corpus.txt` — локальный учебный корпус по теме варианта.
- `lab1/prepare_dataset.py` — очистка, разбиение, токенизация и сохранение датасета.
- `lab2/minimal_lora_finetune.py` — минимальный скрипт QLoRA/LoRA для Colab GPU.
- `lab3/run_chat.py` — консольный чат для локального инференса.
- `lab3/api_server.py` — FastAPI-сервер.
- `lab3/static/index.html` — простой веб-чат.
- `reports/` — отчеты `.docx`.

## ЛР1: локальный запуск без GPU

```bash
cd nks_work
python3 lab1/prepare_dataset.py
```

Скрипт создаст папку `nlp_basics_corpus/`, файлы `dataset.jsonl`, `info.json`, `inference_results.txt` и простую статистику. Если установлены `datasets` и `transformers`, дополнительно будет сохранен Hugging Face Dataset.

## ЛР2: что нужно сделать тебе

QLoRA требует GPU и установки тяжелых библиотек. Минимальный путь:

1. Открой Google Colab и включи GPU: `Runtime -> Change runtime type -> T4 GPU`.
2. Загрузи папку `nks_work` в Colab или подключи Google Drive.
3. Выполни:

```bash
pip install -q torch transformers datasets accelerate bitsandbytes peft trl
cd nks_work
python lab1/prepare_dataset.py
python lab2/minimal_lora_finetune.py
```

4. После обучения скачай папку `lora_adapter_bow_tfidf/` и сделай скриншот ячеек/консоли с loss и тестовыми ответами.

Если GPU не выделяется, в отчете допустимо указать, что подготовлен воспроизводимый скрипт и параметры обучения, а фактическое обучение требует Colab GPU.

## ЛР3: локальный деплой

После ЛР2 укажи путь к адаптеру или полной модели:

```bash
cd nks_work
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

export NKS_MODEL_PATH=ai-forever/rugpt3small
export NKS_ADAPTER_PATH=./lora_adapter_bow_tfidf
python lab3/run_chat.py
python lab3/api_server.py
```

В браузере открой `http://127.0.0.1:8000`.

Если адаптера нет, сервер попробует работать только с базовой моделью из `NKS_MODEL_PATH`.

## GitHub вместо GitLab MAI

```bash
cd nks_work
git init
git add .
git commit -m "НКС лабораторные работы 1-3"
git branch -M main
git remote add origin https://github.com/<username>/<repo>.git
git push -u origin main
```

Не загружай в GitHub большие веса моделей. Для них используй Git LFS или оставь команду скачивания модели в README.

