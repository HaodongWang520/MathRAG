from __future__ import annotations

import hashlib
import html
import json
import logging
import random
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# 普通词：字母开头（允许数字与撇号），或纯数字
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9']+|\d+(?:\.\d+)?")
# 只匹配真正的 HTML 标签，避免吃掉 "a < b > c"
TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
WS_RE = re.compile(r"\s+")
# $...$ / $$...$$ / \(...\) / \[...\]
FORMULA_RE = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def strip_html(text: str) -> str:
    text = str(text or "")
    text = TAG_RE.sub(" ", text)
    text = html.unescape(text)
    return WS_RE.sub(" ", text).strip()


def normalize_latex(expr: str) -> str:
    """把公式压成一个可比对的紧凑串。只做保守规范化，避免改变语义。"""
    s = str(expr or "").strip()
    s = re.sub(r"\\(left|right|displaystyle|textstyle|limits|nolimits)\b", "", s)
    s = re.sub(r"\\[,;:!]", "", s)
    s = re.sub(r"\\(quad|qquad)", " ", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\leq", "<=").replace("\\geq", ">=").replace("\\neq", "!=")
    s = s.replace("\\{", "{").replace("\\}", "}")
    s = re.sub(r"\s+", "", s)
    return s.lower()[:80]


def tokenize(text: str) -> list[str]:
    """数学文本分词：公式变成一个独立 token（fml+规范串），普通词照常切。"""
    out: list[str] = []

    def _repl(match: re.Match) -> str:
        expr = next((g for g in match.groups() if g), "")
        norm = normalize_latex(expr)
        if norm:
            out.append("fml" + norm)
            out.append("formula")
        return " "

    rest = FORMULA_RE.sub(_repl, str(text or ""))
    rest = TAG_RE.sub(" ", rest)
    out.extend(w.lower() for w in TOKEN_RE.findall(rest))
    return out


def formula_stats(text: str) -> tuple[int, int]:
    tokens = tokenize(text)
    n_formula = sum(1 for t in tokens if t.startswith("fml"))
    return n_formula, len(tokens)


def query_type(text: str) -> str:
    """粗分查询类型，用于分层报告。"""
    n_formula, n_tokens = formula_stats(text)
    if n_formula >= 2 and n_tokens and n_formula / n_tokens > 0.08:
        return "symbolic"
    return "natural"


def short_hash(text: str, n: int = 16) -> str:
    return hashlib.md5(str(text).encode("utf-8")).hexdigest()[:n]


def save_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, set):
        return sorted(obj)
    return str(obj)


def chunked(seq: Iterable, size: int):
    buf = []
    for item in seq:
        buf.append(item)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def truncate(text: str, max_chars: int) -> str:
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    return text[:max_chars]
