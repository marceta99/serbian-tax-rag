"""Serbian text normalization: Cyrillic to Latin, plain quotes, single spaces."""

import re

_LOWER = dict(
    zip("абвгдђежзијклмнопрстћуфхцчш", "abvgdđežzijklmnoprstćufhcčš", strict=True)
) | {"љ": "lj", "њ": "nj", "џ": "dž"}
_TO_LATIN = str.maketrans(
    _LOWER
    | {c.upper(): lat.capitalize() for c, lat in _LOWER.items()}
    | dict.fromkeys("„“”«»", '"')
    | {"\uf0b7": "•"}  # bullet in Word's Symbol font
)
# Љ is "Lj" in "Љубав" but "LJ" in "ЉУБАВ"
_CAPS_DIGRAPH = re.compile(r"[ЉЊЏ](?=[А-ЯЂЈЉЊЋЏ])|(?<=[А-ЯЂЈЉЊЋЏ])[ЉЊЏ](?![а-яђјљњћџ])")


def to_latin(text: str) -> str:
    text = _CAPS_DIGRAPH.sub(lambda m: _LOWER[m[0].lower()].upper(), text)
    return text.translate(_TO_LATIN)


def normalize(text: str) -> str:
    """Keeps line breaks, because one line is one paragraph."""
    lines = (" ".join(line.split()) for line in to_latin(text).split("\n"))
    return "\n".join(line for line in lines if line)
