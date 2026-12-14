"""Freeze the test set: record its hash so later edits are caught (run once, before tuning)."""
import hashlib

from intake.config import EVAL_DIR

TEST_FILE = EVAL_DIR / "test_cases.csv"
HASH_FILE = EVAL_DIR / "test_cases.sha256"


def digest() -> str:
    # Normalize line endings so the hash is the same on Windows and in CI.
    data = TEST_FILE.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def check() -> bool:
    return HASH_FILE.exists() and HASH_FILE.read_text().strip() == digest()


if __name__ == "__main__":
    if HASH_FILE.exists():
        raise SystemExit("Test set is already frozen; it must not change.")
    HASH_FILE.write_text(digest() + "\n")
    print(f"Frozen: {digest()}")
