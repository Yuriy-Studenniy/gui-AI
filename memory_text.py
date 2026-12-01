"""Small dependency-free lexical normalizer for multilingual memory search.

This is deliberately not a semantic embedding model. It only reduces common
Russian inflections and simple English endings so related word forms can meet
in the first-pass retrieval index.
"""
from __future__ import annotations

import re
from typing import Any

_RUSSIAN_SUFFIXES = tuple(sorted({
    "иями", "ями", "ами", "иями", "остью", "остями", "ение", "ения",
    "иями", "его", "ого", "ему", "ому", "иях", "иях", "иями",
    "алась", "алось", "ались", "ался", "ились", "илась", "илось",
    "ившийся", "авшийся", "ывшийся", "ующий", "ющая", "ющее",
    "ировать", "ировать", "овать", "евать", "ывать", "ивать",
    "аться", "яться", "иться", "ыться", "аться", "яться",
    "иями", "иями", "ями", "ами", "ией", "иям", "иях",
    "авший", "явший", "ивший", "ывший", "авшись", "ившись",
    "али", "яла", "яли", "ала", "ило", "или", "ало", "али",
    "ешь", "ете", "ишь", "ите", "ают", "яют", "уют", "ют",
    "ать", "ять", "ить", "ыть", "еть", "уть", "ти", "ть",
    "ала", "яла", "ило", "или", "ало", "али", "ался", "ился",
    "ает", "яет", "ует", "ит", "ат", "ят", "ет", "ут",
    "ал", "ял", "ил", "ыл", "ел", "ла", "ли", "ло",
    "ами", "ями", "ах", "ях", "ом", "ем", "ам", "ям",
    "ого", "ему", "ому", "ией", "ия", "ии", "ие", "ые",
    "ый", "ий", "ой", "ая", "яя", "ое", "ее", "ую", "юю",
    "ым", "им", "ых", "их", "ам", "ям", "ах", "ях",
    "а", "я", "ы", "и", "у", "ю", "е", "о", "ь",
}, key=len, reverse=True))
_ENGLISH_SUFFIXES = ("ingly", "edly", "ing", "ed", "ies", "es", "s")


def normalize_search_token(token: str) -> str:
    value = str(token or "").casefold()
    if len(value) <= 4:
        return value
    if re.fullmatch(r"[а-яё]+", value):
        for suffix in _RUSSIAN_SUFFIXES:
            stem = value[:-len(suffix)]
            if value.endswith(suffix) and len(stem) >= 4:
                return stem
    elif re.fullmatch(r"[a-z]+", value):
        for suffix in _ENGLISH_SUFFIXES:
            stem = value[:-len(suffix)]
            if value.endswith(suffix) and len(stem) >= 4:
                return stem
    return value


def search_tokens(value: Any, *, minimum_length: int = 2) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in re.findall(r"[\w'-]+", str(value or ""), flags=re.UNICODE):
        token = normalize_search_token(raw)
        if len(token) < max(1, int(minimum_length)) or token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result
