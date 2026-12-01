import unittest

from memory_text import normalize_search_token, search_tokens


class MemoryTextTests(unittest.TestCase):
    def test_common_russian_verb_forms_share_search_stem(self):
        forms = ("помог", "помогал", "помогала", "помогли")
        normalized = {normalize_search_token(value) for value in forms}
        self.assertEqual(normalized, {"помог"})

    def test_common_english_verb_forms_share_search_stem(self):
        forms = ("help", "helped", "helping", "helps")
        normalized = {normalize_search_token(value) for value in forms}
        self.assertEqual(normalized, {"help"})

    def test_short_tokens_are_not_aggressively_stemmed(self):
        for value in ("дом", "кот", "нам", "тот"):
            self.assertEqual(normalize_search_token(value), value)

    def test_search_tokens_deduplicates_normalized_forms(self):
        self.assertEqual(search_tokens("помогал, помогли, помог"), ["помог"])


if __name__ == "__main__":
    unittest.main()
