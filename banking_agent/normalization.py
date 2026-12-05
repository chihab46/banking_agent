"""Conservative parsing of customer-provided spans. No model or bank lookups."""
from __future__ import annotations

import datetime as dt
from decimal import Decimal, InvalidOperation
import re
import unicodedata

from data.banking_schema import CITY_ALIASES


def ascii_digits(text: str) -> str:
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)


def fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", ascii_digits(text)).casefold()
    return " ".join("".join(c for c in text if not unicodedata.combining(c) and c != "ـ").split())


def _aliases(groups: dict[int, str]) -> dict[str, int]:
    return {fold(word): n for n, words in groups.items() for word in words.split("|")}


_DIGITS = _aliases({
    0: "zero|zéro|sifr|sefr|صفر",
    1: "un|une|wahed|wa7ed|wahd|واحد",
    2: "deux|jouj|juj|جوج|اثنين|اثنان",
    3: "trois|tlata|tleta|تلاتة|ثلاثة",
    4: "quatre|reb3a|rb3a|rbe3a|ربعة|أربعة",
    5: "cinq|khamsa|خمسة",
    6: "six|setta|sitta|ستة",
    7: "sept|seb3a|sb3a|سبعة",
    8: "huit|tmenya|tmnya|تمنية|ثمانية",
    9: "neuf|tes3a|tse3a|ts3a|تسعة",
})
_SMALL = {**_DIGITS, **_aliases({
    3: "tlet|tlat|ثلاث|تلات",
    4: "reb3|rbe3|reb3at|ربع|أربع",
    5: "khams|khamsat|خمس", 6: "sett|sttat|ست", 7: "seb3|sb3|seb3at|سبع",
    8: "tmen|tmenyat|tmnyat|ثمان|تمن|تمنية", 9: "tes3|tes3at|تسع",
    10: "dix|3chra|3echra|عشرة|عشر",
    11: "onze|حداش|7dach", 12: "douze|تناش|tnach",
    13: "treize|تلطاش|tlettach", 14: "quatorze|ربعطاش|rbe3tach",
    15: "quinze|خمسطاش|khmstach", 16: "seize|سطاش|settach",
    20: "vingt|vingts|3chrin|3echrin|عشرين",
    30: "trente|tlatin|ثلاثين|تلاتين",
    40: "quarante|reb3in|rbe3in|ربعين|أربعين",
    50: "cinquante|khamsin|خمسين",
    60: "soixante|settin|ستين",
    70: "seb3in|سبعين", 80: "tmanin|تمانين|ثمانين",
    90: "tes3in|تسعين",
    100: "mya|miya|meya|مية|مائة|مئة",
    200: "mitin|mitayn|ميتين|مئتين",
    300: "teltmya|tletmya|tlatmya|تلتمية|تلاتمية|ثلاثمائة",
    400: "reb3mya|rbe3mya|ربعمية|أربعمائة",
    500: "khamsmya|khmsmya|خمسمية|خمسمائة",
    600: "settmya|sttmya|ستمية|ستمائة",
    700: "seb3mya|سبعمية|سبعمائة",
    800: "tmenmya|tmanmya|تمنمية|ثمانمائة",
    900: "tes3mya|تسعمية|تسعمائة",
    2000: "alfin|alfayn|ألفين|الفين",
})}
_SCALES = {fold(w): v for v, words in {
    100: ("cent", "cents"),
    1000: ("mille", "milles", "alf", "alaf", "ألف", "الف", "آلاف", "الاف"),
    1000000: ("million", "millions", "مليون"),
}.items() for w in words}


def _tokens(text: str) -> list[str]:
    # Arabic conjunctions are often attached, e.g. وخمسين.
    tokens = re.split(r"[\s\-]+", fold(text))
    known = _SMALL.keys() | _SCALES.keys()
    return [t[1:] if t.startswith("و") and t not in known and t[1:] in known else t
            for t in tokens if t not in ("", "w", "et", "و")]


def parse_digits(text: str, *, phone: bool = False) -> str | None:
    text = ascii_digits(text.strip())
    if re.fullmatch(r"[\d\s+().*/xX-]+", text):
        value = re.sub(r"\D", "", text)
    else:
        tokens = _tokens(text)
        if not tokens or any(t not in _DIGITS for t in tokens):
            return None
        value = "".join(str(_DIGITS[t]) for t in tokens)
    if phone:
        if value.startswith("00212"):
            value = "0" + value[5:]
        elif value.startswith("212"):
            value = "0" + value[3:]
        return value if re.fullmatch(r"0[67][0-9]{8}", value) else None
    return value if re.fullmatch(r"[0-9]{4}", value) else None


def parse_number_words(text: str) -> int | None:
    if re.search(r"[+*/.,]|(?:^|\d)\s*-|-\s*\d", text.strip()):
        return None
    tokens = _tokens(text)
    if not tokens:
        return None
    total = group = 0
    i = 0
    while i < len(tokens):
        word = tokens[i]
        # quatre-vingt(s), including quatre-vingt-dix.
        if word == "quatre" and i + 1 < len(tokens) and tokens[i + 1] in ("vingt", "vingts"):
            group += 80
            i += 2
            continue
        if word in _SCALES:
            scale = _SCALES[word]
            if scale == 100:
                group = (group or 1) * scale
            else:
                total += (group or 1) * scale
                group = 0
        elif word in _SMALL:
            group += _SMALL[word]
        elif re.fullmatch(r"[0-9]+", word):
            group += int(word)
        else:
            return None
        i += 1
    return total + group


def parse_amount(text: str) -> float | None:
    text = fold(text).strip()
    text = text.replace("٬", ",").replace("٫", ".")
    text = re.sub(r"\s*(?:dh|dhs|mad|dirhams?|درهم|دراهم)\s*$", "", text).strip()
    numeric = None
    if re.fullmatch(r"[0-9]+(?:[,.][0-9]{1,2})?", text):
        numeric = text.replace(",", ".")
    elif re.fullmatch(r"[0-9]{1,3}(?:[. ][0-9]{3})+(?:,[0-9]{1,2})?", text):
        numeric = text.replace(".", "").replace(" ", "").replace(",", ".")
    elif re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]{1,2})?", text):
        numeric = text.replace(",", "")
    elif re.fullmatch(r"[0-9]{1,3}(?: [0-9]{3})+(?:\.[0-9]{1,2})?", text):
        numeric = text.replace(" ", "")
    if numeric is not None:
        try:
            value = Decimal(numeric)
        except InvalidOperation:
            return None
    else:
        words = parse_number_words(text)
        if words is None:
            return None
        value = Decimal(words)
    return float(value) if value.is_finite() and 0 < value <= 1000000 else None


_WEEKDAYS = {fold(word): day for day, words in enumerate([
    "lundi|tnin|tnine|التنين|الاثنين|الإثنين|تنين",
    "mardi|tlata|الثلاثاء|التلات|التلاتة",
    "mercredi|larb3|lareb3|larb3a|الاربعاء|الأربعاء|الاربع|الربعا",
    "jeudi|khmis|lkhmis|الخميس",
    "vendredi|jem3a|jme3a|ljem3a|الجمعة|الجمعه",
    "samedi|sebt|ssebt|السبت",
    "dimanche|l7ed|l7ad|7ed|الحد|الاحد|الأحد",
]) for word in words.split("|")}
_MONTHS = {fold(word): month for month, words in enumerate([
    "janvier|janv|يناير", "fevrier|février|fevr|فبراير",
    "mars|مارس", "avril|avr|أبريل|ابريل", "mai|ماي|مايو",
    "juin|يونيو|يونيوز", "juillet|juil|يوليوز|يوليو",
    "aout|août|غشت|أغسطس", "septembre|sept|شتنبر|سبتمبر",
    "octobre|oct|أكتوبر|اكتوبر", "novembre|nov|نونبر|نوفمبر",
    "decembre|décembre|dec|دجنبر|ديسمبر",
], 1) for word in words.split("|")}


def _dated(day: int, month: int, year: int | None, today: dt.date) -> dt.date | None:
    years = [year] if year is not None else [today.year, today.year - 1]
    for candidate_year in years:
        try:
            candidate = dt.date(candidate_year, month, day)
        except ValueError:
            continue
        if candidate <= today:
            return candidate
    return None


def parse_date(text: str, today: str) -> str | None:
    """Resolve a single date expression; unknown/ambiguous expressions stay missing."""
    reference = dt.date.fromisoformat(today)
    text = fold(text).strip(" .,!?؟")
    # Strip date-introducing words before parsing any kind of date expression.
    for _ in range(3):
        text = re.sub(r"^(?:c'etait|c’était|نهار|nhar|le|f)\s+", "", text)
    candidate = None
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text):
        try:
            candidate = dt.date.fromisoformat(text)
        except ValueError:
            return None
    elif m := re.fullmatch(r"([0-9]{1,2})[/.-]([0-9]{1,2})(?:[/.-]([0-9]{4}))?", text):
        candidate = _dated(int(m[1]), int(m[2]), int(m[3]) if m[3] else None, reference)
    elif m := re.fullmatch(r"([0-9]{1,2})(?:er)?\s+([^\W\d_]+)(?:\s+([0-9]{4}))?", text):
        month = _MONTHS.get(m[2])
        if month:
            candidate = _dated(int(m[1]), month, int(m[3]) if m[3] else None, reference)
    else:
        if text in ("aujourd'hui", "aujourd’hui", "ce matin", "lyoum", "liyoum", "had sbah", "اليوم", "هاد الصباح"):
            candidate = reference
        elif text in ("hier", "lbare7", "lbar7", "lbarih", "البارح", "البارحة", "بارح"):
            candidate = reference - dt.timedelta(days=1)
        elif text in ("avant-hier", "avant hier", "9bel lbare7", "قبل البارح"):
            candidate = reference - dt.timedelta(days=2)
        elif text in _WEEKDAYS:
            days = (reference.weekday() - _WEEKDAYS[text]) % 7 or 7
            candidate = reference - dt.timedelta(days=days)
        else:
            match = re.fullmatch(r"(?:il y a|9bel|qbel|قبل|منذ)\s+(.+?)\s+(?:jours?|iyam|ayam|ايام|يوم|أيام)", text)
            if match:
                days = int(match[1]) if match[1].isdigit() else parse_number_words(match[1])
                if days is not None and 0 <= days <= 365:
                    candidate = reference - dt.timedelta(days=days)
    if candidate is None or not 0 <= (reference - candidate).days <= 365:
        return None
    return candidate.isoformat()


_CITY_LOOKUP = {fold(k): v for k, v in CITY_ALIASES.items()}


def normalize_span(field: str, value: str, today: str):
    if field == "full_name":
        return value.strip()
    if field == "cin":
        return re.sub(r"\s+", "", ascii_digits(value)).upper()
    if field == "phone":
        return parse_digits(value, phone=True)
    if field == "card_last4":
        return parse_digits(value)
    if field == "amount_mad":
        return parse_amount(value)
    if field == "incident_date":
        return parse_date(value, today)
    if field == "city":
        city = fold(value)
        result = _CITY_LOOKUP.get(city)
        if result is None and city.startswith(("f", "ف", "ب")):
            result = _CITY_LOOKUP.get(city[1:].strip())
        return result
    if field == "incident_type":
        return value
    raise ValueError(f"Unknown field: {field}")
