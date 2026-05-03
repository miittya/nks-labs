from __future__ import annotations

from pathlib import Path

import torch
from datasets import load_dataset, load_from_disk
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from trl import SFTTrainer


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "nlp_basics_corpus"
MODEL_NAME = "ai-forever/rugpt3small"
LORA_OUT = ROOT / "lora_adapter_bow_tfidf"


def load_training_dataset():
    hf_path = DATASET_PATH / "hf_dataset"
    if hf_path.exists():
        return load_from_disk(str(hf_path))
    return load_dataset("json", data_files=str(DATASET_PATH / "dataset.jsonl"), split="train")


def format_example(example):
    text = example["text"]
    return {
        "text": (
            "<s>Вопрос: Объясни понятие из темы Bag-of-Words и TF-IDF.\n\n"
            f"Ответ: {text}</s>"
        )
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Для QLoRA нужен GPU. Запустите скрипт в Google Colab с T4/A100.")

    dataset = load_training_dataset().map(format_example)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["c_attn", "c_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=str(ROOT / "outputs"),
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=1,
        save_steps=20,
        report_to="none",
        fp16=True,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        tokenizer=tokenizer,
        args=args,
        max_seq_length=256,
        packing=False,
    )
    trainer.train()
    model.save_pretrained(str(LORA_OUT))
    tokenizer.save_pretrained(str(LORA_OUT))
    print(f"LoRA adapter saved to {LORA_OUT}")


if __name__ == "__main__":
    main()

