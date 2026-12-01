import json
import tempfile
import unittest
from pathlib import Path

from semantic_memory_preference import (
    load_semantic_memory_search_preference,
    save_semantic_memory_search_preference,
)


class SemanticMemoryPreferenceTests(unittest.TestCase):
    def test_missing_setting_defaults_to_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            self.assertFalse(load_semantic_memory_search_preference(path))

    def test_preference_survives_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            save_semantic_memory_search_preference(path, True)
            self.assertTrue(load_semantic_memory_search_preference(path))

            save_semantic_memory_search_preference(path, False)
            self.assertFalse(load_semantic_memory_search_preference(path))

    def test_malformed_setting_defaults_to_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text("{broken", encoding="utf-8")
            self.assertFalse(load_semantic_memory_search_preference(path))

    def test_persistence_contains_only_boolean_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            save_semantic_memory_search_preference(path, True)
            stored = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(stored, {"enabled": True})
            self.assertEqual(set(stored), {"enabled"})


if __name__ == "__main__":
    unittest.main()
