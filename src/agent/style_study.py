"""T-020 gold answer style study on the ViInfographicVQA train split (no test data).

    python -m src.agent.style_study

Streams the text columns of ``single_train`` at the pinned revision, writes a stratified sample
(seed 42, 100 per ``answer_source``) to ``results/T-020/train_style_sample.jsonl`` and the rule counts
to ``results/T-020/style_counts.json``. Counts are taken over the whole split (text only, cheap) and over
the sample. ``style_notes.md`` interprets them.
"""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from src.nlp.numbers import iter_numbers, parse_vi_number
from src.nlp.text import fold

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "T-020"
TRAIN_SPLIT = "single_train"
COLUMNS = ["question_id", "question", "answer", "answer_source"]
PER_SOURCE = 100
SEED = 42

PERCENT_Q = re.compile(r"phan tram|%|ty le")
DATE = re.compile(r"(?<![\d.,/])(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?(?![\d/])")
MONTH_YEAR = re.compile(r"(?<![\d/])(\d{1,2})/(\d{4})(?![\d/])")
YES_NO_Q = re.compile(r"(co phai|phai khong|hay khong|dung khong|co .* khong\??$|dung hay sai)")


def load_rows(split: str = TRAIN_SPLIT) -> list[dict]:
    from datasets import load_dataset

    from src.eval.course_split import DATASET_ID, DATASET_REVISION

    stream = load_dataset(DATASET_ID, revision=DATASET_REVISION, split=split, streaming=True, columns=COLUMNS)
    return [{"qid": r["question_id"], "question": unicodedata.normalize("NFC", r["question"]),
             "answer": unicodedata.normalize("NFC", str(r["answer"])), "answer_source": r["answer_source"]}
            for r in stream]


def stratified_sample(rows: list[dict], per_source: int = PER_SOURCE, seed: int = SEED) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[r["answer_source"]].append(r)
    rng = Random(seed)
    out = []
    for label in sorted(groups):
        out += rng.sample(sorted(groups[label], key=lambda r: r["qid"]), min(per_source, len(groups[label])))
    return out


def _single_number(answer: str):
    """(value, number text, text after the number) when the answer is ``[~ ]number[ words]``."""
    found = list(iter_numbers(answer))
    if len(found) != 1:
        return None
    value, start, end = found[0]
    if answer[:start].strip() not in ("", "~", "khoảng", "hơn", "gần", "trên"):
        return None
    return value, answer[start:end], answer[end:].strip()


def _unit_word(after: str) -> str | None:
    """First word after a number (``%`` counts as a word); None when nothing follows."""
    after = after.strip().rstrip(".")
    if not after:
        return None
    if after.startswith("%"):
        return "%"
    return after.split()[0].strip(",;:()")


def _q_has_word(question: str, word: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(fold(word)) + r"(?!\w)", fold(question)) is not None


def count(rows: list[dict]) -> dict:
    c: dict[str, Counter] = defaultdict(Counter)
    unit_words = Counter()
    numeric = []
    for r in rows:
        a, q, src = r["answer"].strip(), r["question"], r["answer_source"]
        c["casing"]["lowercase" if a == a.lower() else "has_upper"] += 1
        c["trailing_period"][a.endswith(".")] += 1
        if "~" in a:
            c["tilde"]["tilde_space" if re.search(r"~\s+\d", a) else "tilde_tight" if re.search(r"~\d", a)
                       else "tilde_other"] += 1
        c["tilde_by_source"][src] += "~" in a
        # decimal and thousands marks, per number token
        for value, start, end in iter_numbers(a):
            tok = a[start:end].lstrip("-−+")
            if "," in tok and "." not in tok:
                c["decimal_mark"][f"comma|{src}"] += 1
            elif "." in tok and "," not in tok and not re.fullmatch(r"\d{1,3}(?:\.\d{3})+", tok):
                c["decimal_mark"][f"dot|{src}"] += 1
            if isinstance(value, int) and abs(value) >= 1000:
                kind = "dot_grouped" if "." in tok else "comma_grouped" if "," in tok else "bare"
                c["thousands"][f"{kind}|{src}"] += 1
                if not (1900 <= value <= 2100 and "." not in tok):  # a bare 4-digit number may be a year
                    c["thousands_no_years"][f"{kind}|{'computed' if src == 'non-extractive' else 'extractive'}"] += 1
        # percent: question asks a percentage, single-number answer
        one = _single_number(a)
        if one:
            value, num_text, after = one
            numeric.append(r)
            unit = _unit_word(after)
            c["numeric_shape"][f"{'bare' if unit is None else 'unit'}|{src}"] += 1
            if PERCENT_Q.search(fold(q)):
                c["percent_q"][f"{'%' if unit == '%' else 'bare' if unit is None else 'other_unit'}|{src}"] += 1
            if src in ("image-span", "question-span"):
                asked = "pct_q" if ("phan tram" in fold(q) or "%" in q) else "no_pct"
                tail = "bao_nhieu_noun" if re.search(r"bao nhieu [^?,]+", fold(q)) else "other"
                c["extractive_unit_vs_question"][f"{'unit' if unit else 'bare'}|{tail}|{asked}"] += 1
            if unit and unit != "%":
                unit_words[fold(unit)] += 1
                c["unit_kept_vs_question"][f"unit_in_q={_q_has_word(q, unit)}|{src}"] += 1
        # list separators on multi-span answers
        if src == "multi-span":
            c["list_sep"]["comma_space" if ", " in a else "semicolon" if ";" in a else
                          "newline" if "\n" in a else "va" if " và " in a else "none"] += 1
        # numeric lists: every ", "-separated item holds exactly one number
        items = [i.strip() for i in a.split(", ")]
        if src == "multi-span" and len(items) >= 2 and all(len(list(iter_numbers(i))) == 1 for i in items):
            if all(re.fullmatch(r"[-~\d.,%\s]+", i) for i in items):
                shape = "numbers_only"
            elif all(re.fullmatch(r"~?\s*[\d.,]+\s*[%\w°/²]+(\s\w+)?", i) for i in items):
                shape = "number_plus_unit"
            else:
                shape = "labelled"
            c["numeric_list_shape"][shape] += 1
        # yes/no wording: answers that are only a yes/no word
        if fold(a).rstrip(". ") in ("co", "khong", "dung", "sai", "yes", "no", "khong phai", "phai"):
            c["bare_yes_no_answer"][fold(a).rstrip(". ")] += 1
        if src == "non-extractive":
            m_dec = re.fullmatch(r"-?\d+[.,](\d+)", a)
            if m_dec:
                c["computed_decimal_digits"][str(len(m_dec.group(1)))] += 1
        # dates
        if re.fullmatch(r"\d{1,2}/\d{1,2}(/\d{2,4})?", a):
            c["date_shape"]["bare_d/m(/y)"] += 1
        elif re.fullmatch(r"ngày \d{1,2}/\d{1,2}(/\d{2,4})?", a):
            c["date_shape"]["ngày_d/m(/y)"] += 1
        elif re.search(r"ngày \d{1,2} tháng \d{1,2}", a):
            c["date_shape"]["long_form"] += 1
        for m in DATE.finditer(a):
            d, mth, y = m.groups()
            padded = (len(d) == 2 and d.startswith("0")) or (len(mth) == 2 and mth.startswith("0"))
            c["date"][f"{'d/m/y' if y else 'd/m'}|{'zero_padded' if padded else 'unpadded'}"] += 1
        for m in MONTH_YEAR.finditer(a):
            c["date"][f"m/yyyy|{'zero_padded' if m.group(1).startswith('0') else 'unpadded'}"] += 1
        if "ngày" in a.lower() and DATE.search(a):
            c["date"]["with_word_ngay"] += 1
        # yes/no style questions: first word of the gold
        if YES_NO_Q.search(fold(q).rstrip("? ")):
            c["yes_no_first_word"][fold(a).split()[0] if a.split() else ""] += 1

    # unit dropped: a single bare number whose question names a unit seen in unit-bearing golds
    common_units = {u for u, n in unit_words.items() if n >= 5}
    for r in numeric:
        a, q, src = r["answer"].strip(), r["question"], r["answer_source"]
        one = _single_number(a)
        unit = _unit_word(one[2])
        named = [u for u in common_units if _q_has_word(q, u)]
        if not named:
            continue
        kept = unit is not None and fold(unit) in named
        c["unit_named_in_q"][f"{'kept' if kept else 'dropped' if unit is None else 'other_word'}|{src}"] += 1
    out = {k: dict(sorted(v.items(), key=lambda kv: str(kv[0]))) for k, v in c.items()}
    out["top_unit_words"] = dict(unit_words.most_common(30))
    out["n"] = len(rows)
    out["n_single_number"] = len(numeric)
    return out


def main() -> None:
    rows = load_rows()
    sample = stratified_sample(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "train_style_sample.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {"split": TRAIN_SPLIT, "sources": dict(Counter(r["answer_source"] for r in rows)),
              "full": count(rows), "sample": count(sample)}
    (OUT_DIR / "style_counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=1) + "\n",
                                                encoding="utf-8", newline="\n")
    print(json.dumps(counts["full"], ensure_ascii=False, indent=1))
    print(f"wrote {len(sample)} sample rows and counts to {OUT_DIR}")


if __name__ == "__main__":
    main()
