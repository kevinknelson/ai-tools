from datetime import datetime, timezone
from typing import Optional

def pretty_date(dt_str: Optional[str]) -> str:
    if not dt_str:
        return ""
    try:
        dt = datetime.fromisoformat(dt_str.replace("Z","+00:00"))
    except Exception:
        return dt_str
    now = datetime.now(timezone.utc)
    diff = now - dt
    hours = int(diff.total_seconds() // 3600)
    if hours < 24:
        return f"{hours}h ago"
    days = hours // 24
    return f"{days}d ago"
