from dotenv import load_dotenv; load_dotenv(override=True)

from app.modules.tooled_chat.tools import *  # triggers registration
from app.modules.tooled_chat.tool_registry import list_tools, run_tool

print(list_tools())  # should list 5 tools

print(run_tool("sales_by_month", {"year": 2026}))
print(run_tool("top_products", {"top_n": 5}))
print(run_tool("sales_by_region"))
print(run_tool("sales_by_demographics"))
