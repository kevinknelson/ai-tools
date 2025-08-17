from app.compat import StrEnum


class ChainType(StrEnum):
    # Hugging Face
    Stuff       = "stuff"       # concatenate all docs into one prompt (fastest)
    MapReduce   = "map_reduce"  # answer each, then summarize (for longer docs)
    Refine      = "refine"      # iteratively build a single answer