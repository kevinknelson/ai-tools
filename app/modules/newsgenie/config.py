from pydantic import BaseModel
import os

class Settings(BaseModel):
    newsapi_key: str | None     = os.getenv("NEWSAPI_KEY")
    guardian_key: str | None    = os.getenv("GUARDIAN_API_KEY")
    serpapi_key: str | None     = os.getenv("SERPAPI_KEY")
    openai_key: str | None      = os.getenv("OPENAI_API_KEY")
    summarizer_model: str       = os.getenv("NEWSGENIE_SUMMARIZER_MODEL", "facebook/bart-large-cnn")
    qa_model: str               = os.getenv("NEWSGENIE_QA_MODEL", "google/flan-t5-base")
    request_timeout_s: int      = int(os.getenv("NEWSGENIE_TIMEOUT_S", "12"))
    max_articles: int           = int(os.getenv("NEWSGENIE_MAX_ARTICLES", "9"))
    min_corroboration: int      = int(os.getenv("NEWSGENIE_MIN_CORROBORATION", "2"))
