import os, atexit
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from app.modules.chat.services import get_embedding_service

embeddingService = get_embedding_service() \
    .load_assets() \
    .embed()