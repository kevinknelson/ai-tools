from enum import Enum

try:
    from enum import StrEnum  # py311+
except Exception:             # py310 fallback
    class StrEnum(str, Enum):  # type: ignore[misc]
        pass
