"""Data cleaning (Sect. 3.1 of Hartveld et al. 2018) and our extension.

``msmp+`` (baseline), exactly the three steps of the paper, for the units of its Table 1:
  1. all representations of a unit are transformed into one ('"', 'inches', '-inch' -> 'inch';
     'Hertz', 'Hz', '-hz' -> 'hz');
  2. upper-case characters become lower-case;
  3. spaces and non-alphanumeric tokens in front of the units are removed ('23 Inch' -> '23inch').

``msmp+u`` (MSMP+U, our method, Table 1 of the paper), on top of the baseline:
  * weight 'lbs.', 'lbs', 'pounds', 'lb' -> 'lb'; power 'watts', 'watt', 'w' -> 'w';
    luminance 'nits', 'nit', 'cd/m2' -> 'nit' (only directly after a number);
  * parenthetical metric duplicates such as '(15.3 kg)' or '(116.8 cm)' are removed;
  * trailing periods of tokens are removed ('diag.' -> 'diag').

Every record is cleaned on its own, so the cost is linear in the number of products.
"""
import re

MODES = ("msmp+", "msmp+u", "raw")   # raw: lower case only (MSM input as in the MSM paper)

# --- baseline (Table 1 of the MSMP+ paper) ---
_INCH_SYMBOLS = re.compile(r'"|\'\'|”|″')
_INCH_WORD = re.compile(r"\binches\b")
_HZ_WORD = re.compile(r"\bhertz\b")
_GLUE = re.compile(r"(\d)[\s\-]+(inch|hz)\b")

# --- extension ---
_EXTRA_UNITS = [
    (re.compile(r"(\d)[\s\-]*(?:pounds?|lbs?)\.?(?![a-z0-9])"), r"\1lb"),
    (re.compile(r"(\d)[\s\-]*(?:watts?|w)(?![a-z0-9/])"), r"\1w"),
    (re.compile(r"(\d)[\s\-]*(?:nits?|cd/m2|cd/m²)(?![a-z0-9])"), r"\1nit"),
]
_METRIC_PARENS = re.compile(r"\(\s*\d+(?:\.\d+)?\s*(?:kg|g|cm|mm|m)\b[^)]*\)")
_TRAILING_PERIOD = re.compile(r"(?<=[a-z0-9])\.(?=\s|$)")


def clean_text(text, mode="msmp+"):
    if mode not in MODES:
        raise ValueError(f"unknown cleaning mode: {mode}")
    s = str(text).lower()                       # step 2 (order does not matter)
    if mode == "raw":
        return " ".join(s.split())
    s = _INCH_SYMBOLS.sub("inch", s)            # step 1
    s = _INCH_WORD.sub("inch", s)
    s = _HZ_WORD.sub("hz", s)
    s = _GLUE.sub(r"\1\2", s)                   # step 3
    if mode == "msmp+u":
        s = _METRIC_PARENS.sub(" ", s)
        for rx, rep in _EXTRA_UNITS:
            s = rx.sub(rep, s)
        s = _TRAILING_PERIOD.sub("", s)
    return " ".join(s.split())


def clean_key(key):
    return " ".join(str(key).lower().replace(":", " ").split())
