import unittest

from banking_agent.normalization import normalize_span, parse_amount, parse_date, parse_digits


class NormalizationTests(unittest.TestCase):
    def test_amount_formats_and_spoken_numbers(self):
        cases = {
            "1.500 DH": 1500, "1 500 DH": 1500, "250,50 DH": 250.5,
            "1.250,50 MAD": 1250.5, "1,250.50": 1250.5,
            "1 250.50": 1250.5, "١٬٢٥٠٫٥٠ درهم": 1250.5,
            "alf w khamsmya": 1500, "tmenyat alaf w seb3mya w khamsin": 8750,
            "سبع آلاف و ميتين درهم": 7200, "ألف وخمسمية": 1500,
            "سبع آلاف و تلتمية و خمسين درهم": 7350,
            "seb3at alaf w seb3mya w khamsin dirham": 7750,
            "sttat alaf w tlatmya w khamsin dirham": 6350,
            "reb3at alaf w tmenmya w khamsin dirham": 4850,
            "khamsat alaf w tlatmya w khamsin dirham": 5350,
            "tlat alaf w sttmya w khamsin dirham": 3650,
            "mille cinq cents": 1500, "quatre-vingt-dix-neuf": 99,
            "deux cent soixante et onze": 271,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_amount(text), expected)

    def test_invalid_or_ambiguous_amounts_stay_missing(self):
        for text in ("0", "-50", "1000001", "NaN", "Infinity", "1.2.3", "environ mille", "1500 ou 2500", "1500-2500"):
            with self.subTest(text=text):
                self.assertIsNone(parse_amount(text))

    def test_phone_prefixes_spoken_digits_and_leading_zeros(self):
        cases = {
            "+212612345678": "0612345678", "00212 612345678": "0612345678",
            "06.12.34.56.78": "0612345678", "٠٦١٢٣٤٥٦٧٨": "0612345678",
            "sifr setta jouj tmenya tlata seb3a reb3a sifr tes3a jouj": "0628374092",
            "صفر ستة جوج تمنية تلاتة سبعة ربعة صفر تسعة جوج": "0628374092",
            "صفر ستة واحد جوج تلاتة ربعة خمسة ستة سبعة تمنية": "0612345678",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_digits(text, phone=True), expected)
        self.assertEqual(parse_digits("**** 0042"), "0042")
        for text in ("06123456789", "0512345678", "0612345678 ou 0712345678"):
            self.assertIsNone(parse_digits(text, phone=True))
        self.assertIsNone(parse_digits("42"))

    def test_dates_use_record_today_and_strictly_previous_weekday(self):
        cases = {
            "اليوم": "2026-12-05", "hier": "2026-12-04", "lbare7": "2026-12-04",
            "avant-hier": "2026-12-03", "قبل 3 أيام": "2026-12-02",
            "9bel 6 iyam": "2026-11-29", "il y a trois jours": "2026-12-02",
            "samedi": "2026-11-28", "نهار التنين": "2026-11-30", "nhar l7ed": "2026-11-29",
            "18/09": "2026-09-18", "12 mars": "2026-03-12", "12 دجنبر": "2025-12-12",
            "C'était le 18/09": "2026-09-18", "نهار 4 مارس": "2026-03-04",
            "had sbah": "2026-12-05", "nhar larb3a": "2026-12-02",
            "2026-12-04": "2026-12-04",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_date(text, "2026-12-05"), expected)

    def test_invalid_future_and_old_dates_stay_missing(self):
        for text in ("demain", "2026-12-06", "2025-12-04", "31/02", "قبل 366 أيام", "hier ou lundi"):
            with self.subTest(text=text):
                self.assertIsNone(parse_date(text, "2026-12-05"))
        self.assertEqual(parse_date("29/02", "2025-02-28"), "2024-02-29")

    def test_canonical_cities_and_exact_names(self):
        for text, city in (("Casa", "Casablanca"), ("ftanja", "Tanger"), ("فالرباط", "Rabat"), ("FES", "Fès")):
            self.assertEqual(normalize_span("city", text, "2026-12-05"), city)
        self.assertIsNone(normalize_span("city", "Paris", "2026-12-05"))
        self.assertEqual(normalize_span("full_name", "هاجر التازي", "2026-12-05"), "هاجر التازي")
