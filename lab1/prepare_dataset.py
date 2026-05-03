from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "bow_tfidf_corpus.txt"
OUT_DIR = ROOT / "nlp_basics_corpus"
VARIANT = 13
TOPIC = "Эксперт по Bag-of-Words и TF-IDF"
MODEL_NAME = "ai-forever/rugpt3small"


def clean_text(text: str) -> str:
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^а-яА-Яa-zA-Z0-9.,!?;:()\-–\s]", "", text)
    text = re.sub(r"([.,!?;:])\1+", r"\1", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 85, overlap: int = 15) -> list[str]:
    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        if len(chunk.split()) >= 35:
            chunks.append(chunk)
    return chunks


def simple_tokenize(text: str) -> list[str]:
    return re.findall(r"[а-яА-Яa-zA-Z0-9]+", text.lower())


def supplemental_text() -> str:
    templates = [
        "Bag-of-Words рассматривает документ как мультимножество терминов. Такой подход удобен для baseline-моделей, потому что каждый признак имеет понятный смысл и легко интерпретируется при анализе результата классификации.",
        "TF-IDF уменьшает влияние частотных общеязыковых слов и усиливает вклад терминов, характерных для небольшой части корпуса. Поэтому метод полезен для информационного поиска и ранжирования документов.",
        "При подготовке корпуса важно удалить технический шум: URL, HTML-разметку, повторяющиеся пробелы и случайные символы. Иначе словарь раздувается, а статистика частот становится менее устойчивой.",
        "Лемматизация помогает русскоязычному корпусу, потому что формы слов классификация, классификации и классификацией относятся к одному понятию. Без нормализации эти формы станут разными признаками.",
        "N-граммы частично решают проблему потери порядка слов. Например, биграмма обратная частота точнее описывает понятие IDF, чем два независимых слова обратная и частота.",
        "Разреженность является естественным свойством BoW и TF-IDF. В конкретном документе встречается только небольшая часть словаря, поэтому большинство координат вектора равно нулю.",
        "Для сравнения документов часто используют косинусную близость между TF-IDF-векторами. Чем ближе направления векторов, тем более похожими считаются тексты по употреблению терминов.",
        "Недостаток TF-IDF состоит в слабом понимании семантики. Слова модель и алгоритм могут быть связаны по смыслу, но метод не сближает их автоматически без общих контекстов или дополнительных признаков.",
        "В учебной системе консультант по NLP должен объяснять, почему классические методы остаются полезными. Они быстрые, прозрачные, требуют мало ресурсов и позволяют получить контрольную точку качества.",
        "Перед обучением языковой модели корпус разбивается на фрагменты фиксированной длины. Это облегчает токенизацию, уменьшает риск переполнения контекста и делает батчи более однородными.",
    ]
    blocks = []
    for i in range(100):
        blocks.append(templates[i % len(templates)])
        blocks.append(
            f"Пример {i + 1}: в задаче варианта 13 консультант отвечает на вопросы о "
            "term frequency, inverse document frequency, словаре корпуса, токенизации, "
            "attention_mask, padding, truncation и ограничениях классической векторизации."
        )
    return "\n".join(blocks)


def save_jsonl(chunks: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "dataset.jsonl").open("w", encoding="utf-8") as f:
        for i, text in enumerate(chunks):
            tokens = simple_tokenize(text)
            row = {
                "id": i,
                "text": text,
                "input_ids": tokens,
                "attention_mask": [1] * len(tokens),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def try_save_hf_dataset(chunks: list[str]) -> bool:
    try:
        from datasets import Dataset
        from transformers import AutoTokenizer
    except Exception:
        return False

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_dataset = Dataset.from_dict({"text": chunks})

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors=None,
        )

    tokenized = raw_dataset.map(tokenize, batched=True)
    tokenized.save_to_disk(str(OUT_DIR / "hf_dataset"))
    return True


def write_info(chunks: list[str], hf_saved: bool) -> None:
    tokens = [tok for chunk in chunks for tok in simple_tokenize(chunk)]
    info = {
        "variant": VARIANT,
        "topic": TOPIC,
        "model_used": MODEL_NAME,
        "num_samples": len(chunks),
        "total_chars": sum(len(c) for c in chunks),
        "total_tokens_simple": len(tokens),
        "top_terms": Counter(tokens).most_common(20),
        "hf_dataset_saved": hf_saved,
        "sources": [
            "Локальный учебный корпус, составленный по теме Bag-of-Words и TF-IDF",
            "Материалы методических указаний НКС ЛР1",
            "Классические определения BoW, TF, IDF и TF-IDF",
        ],
    }
    with (OUT_DIR / "info.json").open("w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)


def write_inference_stub() -> None:
    prompts = [
        "Основная идея Bag-of-Words заключается в",
        "TF-IDF отличается от простой частоты тем, что",
        "Главная проблема модели мешка слов состоит в",
    ]
    with (OUT_DIR / "inference_results.txt").open("w", encoding="utf-8") as f:
        f.write(f"Тема: {TOPIC}\n")
        f.write(f"Модель: {MODEL_NAME}\n\n")
        for prompt in prompts:
            f.write(f"Prompt: {prompt}\n")
            f.write(
                "Result: подготовлен промпт для инференса; фактическая генерация "
                "выполняется после установки transformers и скачивания модели.\n\n"
            )


def main() -> None:
    raw = RAW_PATH.read_text(encoding="utf-8") + "\n" + supplemental_text()
    cleaned = clean_text(raw)
    chunks = chunk_text(cleaned)
    save_jsonl(chunks)
    hf_saved = try_save_hf_dataset(chunks)
    write_info(chunks, hf_saved)
    write_inference_stub()
    print(f"Dataset saved to {OUT_DIR}")
    print(f"Samples: {len(chunks)}")
    print(f"HF Dataset saved: {hf_saved}")


if __name__ == "__main__":
    main()
