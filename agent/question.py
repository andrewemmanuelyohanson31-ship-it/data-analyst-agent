"""Read values and periods named in a question, using the data itself. Used by agent/router.py."""
from __future__ import annotations

import re

import pandas as pd

from agent.tools import _date_like

MONTHS = {  # English and Indonesian month names -> number
    **{m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                   "september", "october", "november", "december"], 1)},
    **{m: i for i, m in enumerate(["januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus",
                                   "september", "oktober", "november", "desember"], 1)},
}
# values that are also everyday words: only match them when written with the data's own capitalisation
GENERIC = {"data", "home", "store", "online", "sales", "other", "total", "remote", "cash"}
MAX_CATEGORIES = 50  # text columns with more distinct values are names/IDs, not categories
MIN_VALUE_LEN = 4  # "Yes"/"No"/"Fan" would match ordinary words


# other words for common column names, English <-> Indonesian ("berat badan" asks about the "weight" column)
ALIASES = {
    "weight": ["berat", "berat badan", "bobot"], "height": ["tinggi", "tinggi badan"], "age": ["umur", "usia"],
    "size": ["ukuran"], "gender": ["jenis kelamin", "kelamin", "sex"], "color": ["warna", "colour"],
    "price": ["harga"], "salary": ["gaji"], "score": ["nilai", "skor"], "city": ["kota"], "region": ["wilayah"],
    "ticket": ["tiket"], "tickets": ["tiket"], "sold": ["terjual"], "year": ["tahun"],
}
for _en, _ids in list(ALIASES.items()):
    for _id in _ids:
        ALIASES.setdefault(_id, []).append(_en)
# comparison words -> operator; "older than 50" also names the column it is about
MORE = r"more than|greater than|higher than|bigger than|larger than|over|above|lebih dari|di atas|lebih besar dari|>"
LESS = r"less than|lower than|smaller than|fewer than|under|below|kurang dari|di bawah|lebih kecil dari|<"
COMPARATIVES = {"older": ("age", ">"), "younger": ("age", "<"), "taller": ("height", ">"), "shorter": ("height", "<"),
                "heavier": ("weight", ">"), "lighter": ("weight", "<"), "lebih tua": ("age", ">"),
                "lebih muda": ("age", "<"), "lebih tinggi": ("height", ">"), "lebih pendek": ("height", "<"),
                "lebih berat": ("weight", ">"), "lebih ringan": ("weight", "<")}
UNITS = r"(?:\s*(?:cm|kg|kilo|years?(?: old)?|yrs?|tahun|thn|orang|people))?"


def column_names(col) -> list[str]:
    """Every way a question might name this column: 'monthly_salary_idr' -> 'monthly salary idr', 'salary', 'gaji'."""
    base = str(col).lower().replace("_", " ").strip()
    names = {base, *base.split()}
    for n in list(names):
        names.update(ALIASES.get(n, []))
    return sorted((n for n in names if len(n) > 1), key=len, reverse=True)  # longest first: "berat badan" before "berat"


def mentioned_values(question: str, df: pd.DataFrame) -> dict:
    """{column: value} for category values named in the question (one value per column, else ambiguous).

    Short values ("M", "XL", "No") only count right after the column's own name ("size M", "ukuran L"):
    on their own they'd match ordinary words.
    """
    return {c: hits[0] for c, hits in mentioned_value_sets(question, df).items() if len(hits) == 1}


def mentioned_value_sets(question: str, df: pd.DataFrame) -> dict:
    """{column: [values, in the order the question names them]}: 'Offline vs Online', 'Jawa dan Sumatera'."""
    found = {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or _date_like(s) or s.nunique() > MAX_CATEGORIES:
            continue
        hits = []
        named = "|".join(re.escape(n) for n in column_names(c))
        for v in s.dropna().astype(str).unique():
            if len(v) < MIN_VALUE_LEN:
                if re.search(rf"\b(?:{named})\s+{re.escape(v)}(?!\w)", question, re.I):
                    hits.append(v)
                elif len(v) >= 3 and v.isupper() and re.search(rf"(?<!\w){re.escape(v)}s?(?!\w)", question):
                    hits.append(v)  # an acronym in capitals ("SUV", "SUVs") can't be an ordinary word
                continue
            generic = v.lower() in GENERIC
            # a plural counts too: "SUVs", "sedans"
            if re.search(rf"(?<!\w){re.escape(v)}(?:s|es)?(?!\w)", question, 0 if generic else re.I):
                hits.append(v)
        hits = [h for h in hits if not any(h != o and h.lower() in o.lower() for o in hits)]  # "Teh" vs "Teh Botol"
        if hits:
            found[c] = sorted(hits, key=lambda h: question.lower().find(h.lower()))
    return found


def mentioned_conditions(question: str, df: pd.DataFrame) -> tuple[list[dict], list[str]]:
    """Numeric conditions: 'weight over 70', 'age below 25', 'older than 50', 'tinggi lebih dari 180 cm'.

    Returns (where conditions, the exact text pieces they came from) so the parser can count those words as understood.
    """
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    conds, pieces = [], []
    q = question.lower()
    for c in numeric:
        named = "|".join(re.escape(n) for n in column_names(c))
        for ops, op in ((MORE, ">"), (LESS, "<")):
            pat = rf"\b(?:{named})\s+(?:is\s+|of\s+|nya\s+)?(?:{ops})\s*(\d+(?:[.,]\d+)?){UNITS}"
            for m in re.finditer(pat, q):
                conds.append({"column": c, "op": op, "value": m.group(1).replace(",", ".")})
                pieces.append(m.group(0))
    for word, (concept, op) in COMPARATIVES.items():
        for m in re.finditer(rf"\b{word}\s+(?:than|dari|daripada)\s+(\d+(?:[.,]\d+)?){UNITS}", q):
            col = next((c for c in numeric if concept in column_names(c)), None)
            if col is None:
                return [], []  # "older than 50" but no age column: don't guess
            conds.append({"column": col, "op": op, "value": m.group(1).replace(",", ".")})
            pieces.append(m.group(0))
    return conds, pieces


def mentioned_period(question: str) -> str | None:
    """'2025', '2026-03' or None. One year (and optionally one month) only; two years = a comparison, skip."""
    q = question.lower()
    if m := re.search(r"\b(20\d\d)-(0[1-9]|1[0-2])\b", q):
        return f"{m.group(1)}-{m.group(2)}"
    years = set(re.findall(r"\b(20\d\d)\b", q))
    months = {MONTHS[w] for w in re.findall(r"[a-z]+", q) if w in MONTHS}
    if len(years) != 1 or len(months) > 1:
        return None
    year = years.pop()
    return f"{year}-{months.pop():02d}" if months else year


YEAR_RANGE = re.compile(r"\b(?:from|between|dari|antara)\s+((?:19|20)\d\d)\s*(?:to|and|until|through|-|sampai|hingga|"
                        r"dan|s/d)\s*((?:19|20)\d\d)\b", re.I)
RANGE_WORDS = {"from", "between", "to", "and", "until", "through", "dari", "antara", "sampai", "hingga", "dan"}


def mentioned_range(question: str):
    """('2015', '2019') for "from 2015 to 2019" / "between 2022 and 2023" / "dari 2015 sampai 2019", else None."""
    m = YEAR_RANGE.search(question)
    return (m.group(1), m.group(2)) if m and m.group(1) <= m.group(2) else None


def date_column(df: pd.DataFrame):
    return next((c for c in df.columns if _date_like(df[c])), None)



_Y = r"((?:19|20)\d\d)"
_MONTH_NAMES = "|".join(sorted(MONTHS, key=len, reverse=True))
SPAN_PATTERNS = [  # (regex, kind); the kind decides how group(1)/group(2) become a date range
    (rf"\b(?:q|quarter |kuartal |triwulan |kw)([1-4])(?:\s+of)?\s*(?:tahun\s+)?{_Y}\b", "Q"),
    (rf"\b(?:h|semester |half )([12])(?:\s+of)?\s*(?:tahun\s+)?{_Y}\b", "H"),
    (rf"\b(first|second|1st|2nd) half(?: of)?\s+{_Y}\b", "H"),
    (rf"\b(?:paruh|semester) (pertama|kedua)(?: tahun)?\s+{_Y}\b", "H"),
    (rf"\b({_MONTH_NAMES})\s+{_Y}\b", "M"),
    (rf"\b{_Y}\b", "Y"),
]
_HALF = {"1": 1, "2": 2, "first": 1, "1st": 1, "second": 2, "2nd": 2, "pertama": 1, "kedua": 2}


def mentioned_spans(question: str) -> list[dict]:
    """Periods in the order the question names them: 'Q1 2025', 'second half of 2025', 'Maret 2026', '2024'.

    Each is {"text", "label", "start", "end", "kind"} with ISO dates (both ends included). Overlapping matches
    are dropped, so 'Q1 2025' is not also the year 2025.
    """
    q, spans, taken = question.lower(), [], []
    for pattern, kind in SPAN_PATTERNS:
        for m in re.finditer(pattern, q):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            if kind == "Y":
                y = int(m.group(1))
                start, end, label = f"{y}-01-01", f"{y}-12-31", str(y)
            else:
                y = int(m.group(2))
                if kind == "Q":
                    n = int(m.group(1))
                    first, last, label = 3 * n - 2, 3 * n, f"Q{n} {y}"
                elif kind == "H":
                    n = _HALF[m.group(1)]
                    first, last, label = 6 * n - 5, 6 * n, f"H{n} {y}"
                else:
                    first = last = MONTHS[m.group(1)]
                    label = f"{y}-{first:02d}"
                end_day = (pd.Timestamp(y, last, 1) + pd.offsets.MonthEnd(0)).day
                start, end = f"{y}-{first:02d}-01", f"{y}-{last:02d}-{end_day:02d}"
            spans.append({"text": m.group(0), "label": label, "start": start, "end": end, "kind": kind,
                          "pos": m.start()})
    return sorted(spans, key=lambda x: x["pos"])
