from __future__ import annotations
from transformers import pipeline
from tenacity import retry, stop_after_attempt, wait_exponential

class LocalModels:
    def __init__(self, summarizer_model: str, qa_model: str):
        self.summarizer = pipeline('summarization', model=summarizer_model, tokenizer=summarizer_model)
        self.qa_gen = pipeline('text2text-generation', model=qa_model, tokenizer=qa_model)

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(min=0.2, max=4), reraise=True)
    def summarize(self, text: str, max_tokens: int = 256) -> str:
        if not text.strip():
            return ""
        max_len = max_tokens
        res = self.summarizer(text, max_length=max_len, min_length=min(64, max_len//2), do_sample=False)
        return res[0]['summary_text']

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(min=0.2, max=4), reraise=True)
    def answer(self, question: str, context: str = "", max_tokens: int = 256, temperature: float = 0.2) -> str:
        prompt = f"Answer the question concisely with citations if present.\nQuestion: {question}\nContext: {context}"
        out = self.qa_gen(prompt, max_new_tokens=max_tokens, do_sample=temperature>0.15, temperature=temperature)
        return out[0]['generated_text']
