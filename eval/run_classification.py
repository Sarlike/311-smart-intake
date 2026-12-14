"""Evaluate complaint-type classification on the frozen test set (or the dev set).

    python -m eval.run_classification --set dev --methods tfidf,embedding,llm,llm_followup

LLM answers are cached in eval/cache/ (git-ignored), so a run can stop when the free
daily quota runs out and resume the next day. Writes eval/results/classification[_dev].csv
and eval/results/summary[_dev].md.
"""
import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from eval import freeze
from eval.facts import unsupported_details
from intake.catalog import Option, load_catalog
from intake.config import EVAL_DIR, GEMINI_MODEL, GROQ_BASE_URL, GROQ_MODEL, get_secret
from intake.llm import FallbackChain, LLMUnavailable, OpenAICompatClient, default_chain
from intake.shortlist import EmbeddingShortlister, TfidfShortlister, make_shortlister
from intake.submission import Submission
from intake.triage import answer_followup, triage

CACHE_DIR = EVAL_DIR / "cache"
RESULTS_DIR = EVAL_DIR / "results"
EVAL_TIME = datetime(2026, 12, 14, 9, 0)
RESIDENT_SYSTEM = (
    "You are a NYC resident who filed a 311 complaint. Answer the question using only these "
    "facts: {facts}. If they don't answer it, reply 'not sure'. "
    'Reply with JSON: {{"answer": "..."}}'
)


class QuotaExhausted(RuntimeError):
    pass


class CachingChain:
    """Wraps an LLM chain: answers are cached on disk by prompt; failures are counted."""

    def __init__(self, chain: FallbackChain, cache_dir: Path, pause: float = 6.5):
        self.chain = chain
        self.cache_dir = cache_dir
        self.pause = pause
        self.failures = 0
        self.last_used: str | None = None
        cache_dir.mkdir(parents=True, exist_ok=True)

    def complete_json(self, system: str, user: str) -> dict:
        key = hashlib.sha256(f"{GEMINI_MODEL}|{GROQ_MODEL}|{system}|{user}".encode()).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            self.last_used = cached["provider"]
            return cached["response"]
        try:
            response = self.chain.complete_json(system, user)
        except LLMUnavailable:
            self.failures += 1
            raise
        finally:
            time.sleep(self.pause)  # stay under free-tier requests-per-minute limits
        self.last_used = self.chain.last_used
        path.write_text(json.dumps({"provider": self.last_used, "response": response}),
                        encoding="utf-8")
        return response


def _ids(cell: str) -> list[str]:
    return [i for i in (cell or "").split(";") if i]


def resident_facts(row, catalog: dict[str, Option]) -> str:
    """What the simulated resident knows: the case's extra facts plus the true situation in
    plain words (the option's description, never its name or id). This makes follow-up gains
    an upper bound: a real resident may describe things less clearly."""
    parts = [row["resident_knows"].strip()] if row["resident_knows"].strip() else []
    if row["expected_id"] in catalog and catalog[row["expected_id"]].description:
        parts.append(catalog[row["expected_id"]].description)
    return " ".join(parts) or "nothing more"


def _submission(row) -> Submission:
    return Submission(row.text, row.zip, "", row.address or None, EVAL_TIME, None)


def run_ranker(name: str, ranker, cases: pd.DataFrame) -> list[dict]:
    rows = []
    for row in cases.itertuples(index=False):
        ranked = [i for i, _ in ranker.rank(row.text, 15)]
        rows.append({"case_id": row.case_id, "method": name, "pred_id": ranked[0],
                     "top3_ids": ";".join(ranked[:3]), "shortlist_ids": ";".join(ranked),
                     "no_fit_pred": "", "status": "ranked", "asked_followup": False, "invented": -1,
                     "invented_details": "", "report_text": "", "provider": ""})
    return rows


def run_llm(name: str, cases: pd.DataFrame, catalog: dict[str, Option], llm: CachingChain,
            resident: CachingChain | None, shortlister) -> list[dict]:
    rows = []
    for row in cases.itertuples(index=False):
        sub = _submission(row)
        ranked = [i for i, _ in shortlister.rank(row.text, 15)]
        before = llm.failures
        result = triage(sub, catalog, shortlister, llm)
        asked = result.status == "needs_followup"
        if asked:
            answer = None
            if resident is not None:
                system = RESIDENT_SYSTEM.format(facts=resident_facts(row._asdict(), catalog))
                try:
                    answer = resident.complete_json(system, result.question).get("answer")
                except LLMUnavailable:
                    raise QuotaExhausted("resident simulator unavailable") from None
                if answer and answer.strip().lower() == "not sure":
                    answer = None
            result = answer_followup(result, answer, catalog, llm)
        if llm.failures > before:
            raise QuotaExhausted(f"stopped at case {row.case_id}")
        pred = result.option.id if result.option else ""
        top3 = [pred, *[o.id for o in result.alternatives]] if pred else [
            o.id for o in result.alternatives]
        no_fit = result.no_fit_reason or ("emergency" if result.status == "emergency" else "")
        report = result.report.to_text() if result.report else ""
        invented = -1
        details: list[str] = []
        if report:
            label = result.option.label if result.option else ""
            sources = [row.text, row.address, row.zip, EVAL_TIME.strftime("%Y-%m-%d"),
                       EVAL_TIME.strftime("%d %B %Y"), EVAL_TIME.strftime("%B %d, %Y"), label]
            details = unsupported_details(report, sources)
            invented = len(details)
        rows.append({"case_id": row.case_id, "method": name, "pred_id": pred,
                     "top3_ids": ";".join(top3[:3]), "shortlist_ids": ";".join(ranked),
                     "no_fit_pred": no_fit, "status": result.status, "asked_followup": asked, "invented": invented,
                     "invented_details": "; ".join(details), "report_text": report,
                     "provider": result.provider or ""})
    return rows


def score_method(rows: pd.DataFrame, cases: pd.DataFrame, catalog: dict[str, Option],
                 llm: bool) -> dict:
    df = rows.merge(cases, on="case_id", suffixes=("", "_case"))
    in_scope = df[df.expected_id != ""]
    out_scope = df[df.expected_id == ""]

    def wanted(r):
        return {r.expected_id, *_ids(r.acceptable_ids)}

    def share(flags):
        flags = list(flags)
        return sum(flags) / len(flags) if flags else 0.0

    def attr(ids, field):
        return {getattr(catalog[i], field) for i in ids if i in catalog}

    s = {
        "n_in_scope": len(in_scope),
        "top1_strict": share(r.pred_id == r.expected_id for r in in_scope.itertuples()),
        "top1": share(r.pred_id in wanted(r) for r in in_scope.itertuples()),
        "top3": share(bool(set(_ids(r.top3_ids)) & wanted(r)) for r in in_scope.itertuples()),
        "type_top1": share(bool(attr([r.pred_id], "complaint_type") &
                                attr(wanted(r), "complaint_type")) for r in in_scope.itertuples()),
        "agency_top1": share(bool(attr([r.pred_id], "agency") & attr(wanted(r), "agency"))
                             for r in in_scope.itertuples()),
        "recall_at_15": share(bool(set(_ids(r.shortlist_ids)) & wanted(r))
                              for r in in_scope.itertuples()),
    }
    if llm:
        predicted_no_fit = df[df.no_fit_pred != ""]
        s |= {
            "followup_rate": share(df.asked_followup),
            "no_fit_recall": share(out_scope.no_fit_pred != ""),
            "no_fit_reason_accuracy": share(out_scope.no_fit_pred == out_scope.no_fit_reason),
            "no_fit_precision": share(predicted_no_fit.expected_id == ""),
            "false_rejection_rate": share(in_scope.no_fit_pred != ""),
            "invented_rate": share(df[df.invented >= 0].invented > 0),
            "reports_checked": int((df.invented >= 0).sum()),
        }
    return s


def write_summary(scores: dict, set_name: str, counts: dict) -> Path:
    order = ["top1", "top1_strict", "top3", "type_top1", "agency_top1", "recall_at_15",
             "followup_rate", "no_fit_recall", "no_fit_reason_accuracy", "no_fit_precision",
             "false_rejection_rate", "invented_rate"]
    lines = [f"# Classification results ({set_name} set)", "",
             f"- Test-set sha256: `{freeze.digest()}`" if set_name == "test" else "",
             f"- Models: Gemini `{GEMINI_MODEL}`, Groq `{GROQ_MODEL}`",
             f"- Cases: {counts}", "",
             "| metric | " + " | ".join(scores) + " |",
             "|---|" + "---|" * len(scores)]
    for metric in order:
        cells = [f"{s[metric]:.1%}" if metric in s else "n/a" for s in scores.values()]
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    suffix = "" if set_name == "test" else f"_{set_name}"
    path = RESULTS_DIR / f"summary{suffix}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["test", "dev"], default="dev")
    parser.add_argument("--methods", default="tfidf,embedding,llm,llm_followup")
    parser.add_argument("--pause", type=float, default=6.5)
    args = parser.parse_args()
    if args.set == "test" and not freeze.check():
        raise SystemExit("Test set changed since it was frozen; refusing to evaluate.")
    cases = pd.read_csv(EVAL_DIR / f"{args.set}_cases.csv", dtype=str, keep_default_na=False)
    catalog = load_catalog()
    methods = args.methods.split(",")
    rows: list[dict] = []
    if "tfidf" in methods:
        rows += run_ranker("tfidf", TfidfShortlister(catalog), cases)
    if "embedding" in methods:
        rows += run_ranker("embedding", EmbeddingShortlister(catalog), cases)
    llm_methods = [m for m in methods if m.startswith("llm")]
    if llm_methods:
        chain = default_chain()
        if chain is None:
            raise SystemExit("No API keys configured (.env).")
        llm = CachingChain(chain, CACHE_DIR, args.pause)
        groq_key = get_secret("GROQ_API_KEY")
        resident = CachingChain(FallbackChain([OpenAICompatClient(
            "groq", GROQ_BASE_URL, groq_key, GROQ_MODEL)]), CACHE_DIR, args.pause
        ) if groq_key else None
        shortlister = make_shortlister(catalog)
        try:
            if "llm" in llm_methods:
                rows += run_llm("llm", cases, catalog, llm, None, shortlister)
            if "llm_followup" in llm_methods:
                rows += run_llm("llm_followup", cases, catalog, llm, resident, shortlister)
        except QuotaExhausted as exc:
            raise SystemExit(f"Quota ran out ({exc}). Answers so far are cached; rerun later.")
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.set == "test" else f"_{args.set}"
    df.to_csv(RESULTS_DIR / f"classification{suffix}.csv", index=False)
    scores = {m: score_method(df[df.method == m], cases, catalog, m.startswith("llm"))
              for m in df.method.unique()}
    counts = {"total": len(cases), "in_scope": int((cases.expected_id != "").sum())}
    path = write_summary(scores, args.set, counts)
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
