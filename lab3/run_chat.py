from __future__ import annotations

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import PeftModel
except Exception:
    PeftModel = None


MODEL_PATH = os.getenv("NKS_MODEL_PATH", "ai-forever/rugpt3small")
ADAPTER_PATH = os.getenv("NKS_ADAPTER_PATH", "")


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)
    if ADAPTER_PATH and PeftModel is not None and os.path.exists(ADAPTER_PATH):
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)

    model.eval()
    return tokenizer, model


def generate_answer(tokenizer, model, message: str) -> str:
    prompt = f"@@ПЕРВЫЙ@@{message}@@ВТОРОЙ@@"
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=True,
            top_k=50,
            top_p=0.9,
            temperature=0.8,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text.replace(prompt, "").strip()


def main():
    tokenizer, model = load_model()
    print("Модель готова. Введите 'выход' для завершения.")
    while True:
        message = input("Вы: ").strip()
        if message.lower() in {"выход", "exit", "quit"}:
            break
        print("Бот:", generate_answer(tokenizer, model, message))


if __name__ == "__main__":
    main()

