import json
import re
from pathlib import Path


SUMMARY_DIR = Path("data/summaries")
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)


def _get_cache_path(document_name):

    safe_name = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        Path(document_name).stem
    )

    return SUMMARY_DIR / f"{safe_name}_summary.json"


def save_summary(summary_result):

    document_name = summary_result["document_name"]

    cache_path = _get_cache_path(document_name)

    with open(cache_path, "w", encoding="utf-8") as file:
        json.dump(
            summary_result,
            file,
            indent=4,
            ensure_ascii=False
        )

    return cache_path


def load_summary(document_name):

    cache_path = _get_cache_path(document_name)

    if not cache_path.exists():
        return None

    with open(cache_path, "r", encoding="utf-8") as file:
        return json.load(file)