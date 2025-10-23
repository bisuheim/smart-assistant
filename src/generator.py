# src/generator.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class LocalGenerator:
    def __init__(
        self, model_name: str, temperature: float = 0.7, max_new_tokens: int = 80
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.temperature = float(temperature)
        self.max_new_tokens = int(max_new_tokens)

    def generate(self, prompt: str) -> str:
        toks = self.tokenizer(prompt, return_tensors="pt")
        toks = {k: v.to(self.device) for k, v in toks.items()}
        with torch.no_grad():
            out = self.model.generate(
                **toks,
                do_sample=True,
                temperature=self.temperature,
                top_p=0.95,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        text = self.tokenizer.decode(out[0], skip_special_tokens=True)
        # أعد فقط الزيادة بعد prompt (إن وُجد)
        return text[len(prompt) :].strip() if text.startswith(prompt) else text
