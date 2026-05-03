from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
STUDENT = "Соловьев Д.И."
GROUP = "М3О-410Б-22"
TEACHER = "Буянов С.В."


def add_center(doc, text="", bold=False, size=12):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(size)


def title_page(doc, number, topic):
    for line in [
        "Министерство науки и высшего образования РФ",
        "Федеральное государственное бюджетное образовательное",
        "учреждение высшего образования",
        "Московский авиационный институт",
        "(национальный исследовательский университет)",
        "«МАИ»",
        "",
        "Кафедра 301",
        "",
        "Дисциплина «Нейрокомпьютерные системы»",
    ]:
        add_center(doc, line)
    add_center(doc, f"Отчёт по лабораторной работе № {number}", True, 14)
    add_center(doc, f"Тема: «{topic}»", False, 13)
    for _ in range(5):
        doc.add_paragraph()
    add_center(doc, f"Выполнил студент группы {GROUP}")
    add_center(doc, f"{STUDENT} _________________")
    add_center(doc, "Принял:")
    add_center(doc, f"{TEACHER}__________________")
    for _ in range(5):
        doc.add_paragraph()
    add_center(doc, "Москва, 2026")
    doc.add_page_break()


def setup(number, topic):
    doc = Document()
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(12)
    title_page(doc, number, topic)
    return doc


def add_code(doc, title, path):
    doc.add_heading(title, level=3)
    p = doc.add_paragraph()
    r = p.add_run(path.read_text(encoding="utf-8"))
    r.font.name = "Courier New"
    r.font.size = Pt(8)


def finish(doc, number):
    path = REPORTS / f"НКС_ЛР{number}_Соловьев_вариант13.docx"
    doc.save(path)
    return path


def report1():
    topic = "Подготовка данных и знакомство с моделью: корпус по Bag-of-Words и TF-IDF"
    doc = setup(1, topic)
    doc.add_heading("Цель работы", level=1)
    doc.add_paragraph("Собрать предметный корпус по теме варианта 13, выполнить очистку, разбиение на фрагменты, токенизацию и подготовку датасета для Hugging Face.")
    doc.add_heading("Задание и вариант", level=1)
    doc.add_paragraph("Вариант 13: «Эксперт по Bag-of-Words и TF-IDF». Ключевые понятия: BoW, TF-IDF, term frequency, document frequency, векторное представление.")
    doc.add_heading("Теоретическая часть", level=1)
    doc.add_paragraph("Bag-of-Words представляет документ как вектор частот слов из словаря корпуса. TF-IDF дополняет частоту термина обратной частотой документа, уменьшая вес общеупотребительных слов и повышая вес специфичных терминов.")
    doc.add_paragraph("Для русскоязычных текстов важны очистка, нормализация, токенизация и при необходимости лемматизация. В данной минимальной реализации используется локальный корпус и простая токенизация регулярными выражениями.")
    doc.add_heading("Ход выполнения", level=1)
    doc.add_paragraph("Корпус сохранен в data/raw/bow_tfidf_corpus.txt. Скрипт lab1/prepare_dataset.py создает nlp_basics_corpus/dataset.jsonl и info.json. При наличии библиотек datasets и transformers дополнительно сохраняется Hugging Face Dataset.")
    info = (ROOT / "nlp_basics_corpus" / "info.json").read_text(encoding="utf-8")
    doc.add_paragraph("Статистика датасета:")
    doc.add_paragraph(info)
    add_code(doc, "prepare_dataset.py", ROOT / "lab1" / "prepare_dataset.py")
    doc.add_heading("Вывод", level=1)
    doc.add_paragraph("Получен воспроизводимый корпус объемом более 50 000 символов и 77 фрагментов. Датасет пригоден для дальнейшего LoRA/QLoRA-дообучения по теме BoW и TF-IDF.")
    doc.add_heading("Ответы на контрольные вопросы", level=1)
    for q, a in [
        ("Почему важен чистый текст?", "Шум создает лишние токены, раздувает словарь и ухудшает статистику частот."),
        ("Зачем нужен chunk size?", "Он ограничивает длину входа модели и делает примеры сопоставимыми по размеру."),
        ("Что такое attention_mask?", "Маска показывает модели, какие позиции являются реальными токенами, а какие padding."),
    ]:
        doc.add_paragraph(q).runs[0].bold = True
        doc.add_paragraph(a)
    return finish(doc, 1)


def report2():
    topic = "Адаптация языковой модели к предметной области с помощью QLoRA"
    doc = setup(2, topic)
    doc.add_heading("Цель работы", level=1)
    doc.add_paragraph("Подготовить минимальный воспроизводимый скрипт QLoRA/LoRA-дообучения модели на датасете ЛР1.")
    doc.add_heading("Используемая модель и датасет", level=1)
    doc.add_paragraph("Базовая модель: ai-forever/rugpt3small. Датасет: nlp_basics_corpus, вариант 13, тема Bag-of-Words и TF-IDF.")
    doc.add_heading("Параметры LoRA", level=1)
    doc.add_paragraph("r=8, lora_alpha=16, target_modules=['c_attn', 'c_proj'], dropout=0.05, одна эпоха, batch size=1, gradient_accumulation_steps=4. Такой режим выбран как минимальный для Colab T4.")
    doc.add_heading("Ход выполнения", level=1)
    doc.add_paragraph("На локальной macOS обучение не запускалось, так как QLoRA требует CUDA GPU и пакеты bitsandbytes/peft/trl. Для выполнения подготовлен скрипт lab2/minimal_lora_finetune.py и инструкции в README.md.")
    add_code(doc, "minimal_lora_finetune.py", ROOT / "lab2" / "minimal_lora_finetune.py")
    doc.add_heading("Инструкции для запуска", level=1)
    doc.add_paragraph("В Google Colab включить GPU, установить зависимости из README.md, выполнить python lab1/prepare_dataset.py и python lab2/minimal_lora_finetune.py. После выполнения сохранить папку lora_adapter_bow_tfidf и сделать скриншот loss.")
    doc.add_heading("Вывод", level=1)
    doc.add_paragraph("Подготовлена минимальная QLoRA-процедура для адаптации модели к корпусу варианта 13. Фактический запуск требует Colab GPU.")
    doc.add_heading("Ответы на контрольные вопросы", level=1)
    for q, a in [
        ("Почему полный fine-tuning дорогой?", "Нужно хранить и обновлять все веса, градиенты и состояния оптимизатора."),
        ("В чем идея LoRA?", "Базовые веса замораживаются, а обучаются малые низкоранговые матрицы-добавки."),
        ("Почему сохраняется адаптер?", "Он намного меньше полной модели и подключается поверх базовых весов."),
    ]:
        doc.add_paragraph(q).runs[0].bold = True
        doc.add_paragraph(a)
    return finish(doc, 2)


def report3():
    topic = "Развертывание и эксплуатация дообученной языковой модели"
    doc = setup(3, topic)
    doc.add_heading("Цель работы", level=1)
    doc.add_paragraph("Подготовить консольный запуск и FastAPI веб-доступ к модели, дообученной в ЛР2 или к базовой модели при отсутствии адаптера.")
    doc.add_heading("Окружение", level=1)
    doc.add_paragraph("Python 3, venv, transformers, torch, peft, fastapi, uvicorn. Путь к модели задается переменными NKS_MODEL_PATH и NKS_ADAPTER_PATH.")
    doc.add_heading("Консольный чат", level=1)
    add_code(doc, "run_chat.py", ROOT / "lab3" / "run_chat.py")
    doc.add_heading("FastAPI сервер", level=1)
    add_code(doc, "api_server.py", ROOT / "lab3" / "api_server.py")
    doc.add_heading("GitHub вместо GitLab MAI", level=1)
    doc.add_paragraph("Так как GitLab MAI недоступен, код размещается в обычном GitHub-репозитории. Большие веса моделей не добавляются в Git; для них используется Git LFS или ссылка/команда скачивания.")
    doc.add_heading("Инструкции для запуска", level=1)
    doc.add_paragraph("cd nks_work; python3 -m venv venv; source venv/bin/activate; pip install -r requirements.txt; export NKS_MODEL_PATH=ai-forever/rugpt3small; export NKS_ADAPTER_PATH=./lora_adapter_bow_tfidf; python lab3/api_server.py")
    doc.add_heading("Вывод", level=1)
    doc.add_paragraph("Подготовлены два способа эксплуатации модели: CLI и HTTP API с веб-страницей. Оба варианта используют один механизм загрузки модели и подходят для демонстрации после получения LoRA-адаптера.")
    doc.add_heading("Ответы на контрольные вопросы", level=1)
    for q, a in [
        ("Зачем venv?", "Он изолирует зависимости проекта от системного Python."),
        ("Какую роль выполняет uvicorn?", "Это ASGI-сервер, который запускает FastAPI-приложение."),
        ("Зачем Git LFS?", "Он предотвращает раздувание Git-истории большими файлами весов."),
    ]:
        doc.add_paragraph(q).runs[0].bold = True
        doc.add_paragraph(a)
    return finish(doc, 3)


if __name__ == "__main__":
    REPORTS.mkdir(exist_ok=True)
    for path in [report1(), report2(), report3()]:
        print(path)

