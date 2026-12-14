"""Embed every option card with the local model and save data/option_embeddings.npy."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intake.catalog import card_text, load_catalog
from intake.config import EMBEDDINGS_PATH
from intake.shortlist import embed_texts

if __name__ == "__main__":
    catalog = load_catalog()
    vectors = embed_texts([card_text(o) for o in catalog.values()])
    np.save(EMBEDDINGS_PATH, vectors.astype(np.float32))
    print(f"{vectors.shape} -> {EMBEDDINGS_PATH}")
