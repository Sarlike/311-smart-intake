"""Add a one-line plain-language description to every catalog option (one-time, uses the LLM).

    python build/enrich_catalog.py
Writes data/option_descriptions.csv (id, description); resumes if interrupted.
Review the output by eye before committing.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intake.catalog import Option, load_catalog
from intake.config import DESCRIPTIONS_PATH
from intake.llm import FallbackChain, LLMUnavailable, default_chain

SYSTEM = """You explain NYC 311 complaint categories in plain English for residents.
For each option (id, complaint type, descriptor, agency) write ONE short sentence (max 25
words) describing the problem a resident would report with it, in everyday words a resident
would use (e.g. "Plate Condition - Noisy" -> "A steel plate covering a hole in the street
rattles or bangs when cars drive over it."). Expand codes and abbreviations. Do not invent
rules or promises. Reply with JSON: {"descriptions": {"<id>": "<sentence>", ...}}"""


def enrich(catalog: dict[str, Option], llm: FallbackChain, out: Path, batch: int = 50,
           pause: float = 0) -> int:
    done = pd.read_csv(out, dtype=str) if out.exists() else pd.DataFrame(
        columns=["id", "description"])
    todo = [i for i in catalog if i not in set(done.id)]
    for start in range(0, len(todo), batch):
        ids = todo[start:start + batch]
        items = [{"id": i, "complaint_type": catalog[i].complaint_type,
                  "descriptor": catalog[i].descriptor, "agency": catalog[i].agency_name}
                 for i in ids]
        answer = llm.complete_json(SYSTEM, json.dumps(items)).get("descriptions", {})
        new = pd.DataFrame(
            [{"id": i, "description": " ".join(str(answer[i]).split())}
             for i in ids if i in answer]
        )
        done = pd.concat([done, new], ignore_index=True)
        done.to_csv(out, index=False)
        time.sleep(pause)
    return len(done)


if __name__ == "__main__":
    chain = default_chain()
    if chain is None:
        raise SystemExit("No API keys configured (.env).")
    catalog = load_catalog()
    try:
        n = enrich(catalog, chain, DESCRIPTIONS_PATH, pause=6.5)
    except LLMUnavailable as exc:
        raise SystemExit(f"Stopped ({exc}); rerun to resume.") from None
    print(f"{n}/{len(catalog)} options described -> {DESCRIPTIONS_PATH}")
