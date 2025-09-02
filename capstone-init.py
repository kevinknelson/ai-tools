import os, atexit
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from app.modules.tooled_chat.sales_data_analyzer   import SalesDataAnalyzer
from app.modules.tooled_chat.services              import get_embedding_service

embeddingService = get_embedding_service() \
    .load_assets() \
    .load_documents( SalesDataAnalyzer().to_summary_documents() ) \
    .embed()