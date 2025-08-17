import os, atexit
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from _bootstrap import get_embedding_service

embeddingService = get_embedding_service() \
    .load_from_paths("assets/nestle_hr_policy.pdf") \
    .embed()