import tempfile
import unittest
from pathlib import Path

from prompt_manager import (
    PINNED_SECTION_IDS,
    compose_system_prompt,
    default_prompt_config,
    load_prompt_config,
    normalize_prompt_config,
    save_prompt_config,
    normalize_prompt_config,
)


class PromptManagerTests(unittest.TestCase):
    def test_default_layer_order(self):
        config = default_prompt_config("BASE CHAT", "BASE MC", "IDENTITY", "RUNTIME TRUTH")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "prompt.json"
            save_prompt_config(config, path)
            text = compose_system_prompt(
                "BASE CHAT",
                {
                    "character_core": "CHARACTER",
                    "relationship": "RELATIONSHIP",
                    "persistent_memory": "MEMORY",
                    "session_summary": "SESSION",
                    "retrieved_memories": "RETRIEVED",
                    "mode_notes": "TOOLS",
                },
                config_path=path,
            )
        tokens = [
            "IDENTITY",
            "RUNTIME TRUTH",
            "CHARACTER",
            "RELATIONSHIP",
            "MEMORY",
            "SESSION",
            "RETRIEVED",
            "BASE CHAT",
            "TOOLS",
        ]
        self.assertEqual([text.index(x) for x in tokens], sorted(text.index(x) for x in tokens))

    def test_custom_reorder_is_honoured_below_builtin_hierarchy(self):
        config = default_prompt_config("BASE", "MC", "IDENTITY", "TRUTH")
        custom_a = {"id": "custom_a", "name": "Custom A", "kind": "custom", "scope": "all", "enabled": True, "content": "CUSTOM A"}
        custom_b = {"id": "custom_b", "name": "Custom B", "kind": "custom", "scope": "all", "enabled": True, "content": "CUSTOM B"}
        config["sections"].extend([custom_a, custom_b])
        config["sections"].remove(custom_b)
        config["sections"].insert(config["sections"].index(custom_a), custom_b)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "prompt.json"
            save_prompt_config(config, path)
            text = compose_system_prompt("BASE", {}, config_path=path)
        self.assertLess(text.index("IDENTITY"), text.index("TRUTH"))
        self.assertLess(text.index("TRUTH"), text.index("BASE"))
        self.assertLess(text.index("CUSTOM B"), text.index("CUSTOM A"))

    def test_saved_builtin_order_is_preserved_while_foundations_stay_pinned(self):
        config = default_prompt_config("BASE", "MC", "IDENTITY", "TRUTH")
        # A saved architectural decision may intentionally place operational
        # instructions before character/memory context.
        config["sections"].reverse()
        config["sections"].insert(0, {
            "id": "custom_note", "name": "Custom", "kind": "custom",
            "scope": "all", "enabled": True, "content": "CUSTOM",
        })
        normalized = normalize_prompt_config(
            config,
            fallback=default_prompt_config("BASE", "MC", "IDENTITY", "TRUTH"),
        )
        ids = [x["id"] for x in normalized["sections"]]
        self.assertEqual(ids[:2], list(PINNED_SECTION_IDS))
        self.assertLess(ids.index("mode_notes"), ids.index("minecraft_instructions"))
        self.assertLess(ids.index("minecraft_instructions"), ids.index("character_core"))
        self.assertGreater(ids.index("custom_note"), ids.index("character_core"))

    def test_builtin_reordering_is_used_when_composing_system_prompt(self):
        config = default_prompt_config("BASE", "MC", "IDENTITY", "TRUTH")
        relationship = next(x for x in config["sections"] if x["id"] == "relationship")
        config["sections"].remove(relationship)
        config["sections"].insert(
            config["sections"].index(next(x for x in config["sections"] if x["id"] == "character_core")),
            relationship,
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "prompt.json"
            save_prompt_config(config, path)
            text = compose_system_prompt(
                "BASE",
                {"character_core": "CHARACTER", "relationship": "RELATIONSHIP"},
                config_path=path,
            )
        self.assertLess(text.index("IDENTITY"), text.index("TRUTH"))
        self.assertLess(text.index("TRUTH"), text.index("RELATIONSHIP"))
        self.assertLess(text.index("RELATIONSHIP"), text.index("CHARACTER"))

    def test_foundations_stay_first_but_can_be_disabled_independently(self):
        config = default_prompt_config("BASE", "MC", "IDENTITY", "TRUTH")
        identity = next(x for x in config["sections"] if x["id"] == "character_identity")
        truth = next(x for x in config["sections"] if x["id"] == "runtime_truth")
        identity["enabled"] = False
        truth["enabled"] = False
        identity["scope"] = "chat"
        truth["scope"] = "minecraft"
        config["sections"].remove(identity)
        config["sections"].remove(truth)
        config["sections"].extend([truth, identity])

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "prompt.json"
            saved = save_prompt_config(config, path)
            loaded = load_prompt_config(path)
            without_foundations = compose_system_prompt("BASE", {}, config_path=path)

            self.assertEqual(tuple(x["id"] for x in saved["sections"][:2]), PINNED_SECTION_IDS)
            self.assertEqual(tuple(x["id"] for x in loaded["sections"][:2]), PINNED_SECTION_IDS)
            self.assertFalse(loaded["sections"][0]["enabled"])
            self.assertFalse(loaded["sections"][1]["enabled"])
            self.assertEqual(loaded["sections"][0]["scope"], "all")
            self.assertEqual(loaded["sections"][1]["scope"], "all")
            self.assertNotIn("IDENTITY", without_foundations)
            self.assertNotIn("TRUTH", without_foundations)
            self.assertIn("BASE", without_foundations)

            loaded["sections"][0]["enabled"] = True
            save_prompt_config(loaded, path)
            identity_only = compose_system_prompt("BASE", {}, config_path=path)

        self.assertIn("IDENTITY", identity_only)
        self.assertNotIn("TRUTH", identity_only)

    def test_legacy_v50_identity_is_migrated_and_preserved_as_disabled_backup(self):
        legacy_text = "V — CHARACTER AND VOICE v5.0.\n\nOld user-customised identity text."
        legacy = {
            "version": 1,
            "sections": [
                {"id": "main_instructions", "name": "Main", "kind": "text", "scope": "chat", "enabled": True, "content": "BASE"},
                {"id": "character_identity", "name": "Old identity", "kind": "text", "scope": "all", "enabled": True, "content": legacy_text},
                {"id": "relationship", "name": "Relationship", "kind": "dynamic", "scope": "all", "enabled": True, "content": ""},
            ],
        }
        defaults = default_prompt_config("BASE", "MC", "NEW IDENTITY", "NEW TRUTH")
        migrated = normalize_prompt_config(legacy, fallback=defaults)
        ids = [x["id"] for x in migrated["sections"]]
        self.assertEqual(ids[:2], ["character_identity", "runtime_truth"])
        self.assertEqual(migrated["sections"][0]["content"], "NEW IDENTITY")
        backup = next(x for x in migrated["sections"] if x["id"] == "legacy_identity_backup")
        self.assertFalse(backup["enabled"])
        self.assertEqual(backup["content"], legacy_text)

    def test_legacy_v51_identity_is_migrated_and_preserved_as_disabled_backup(self):
        legacy_text = "V — IDENTITY CORE v5.1.\\n\\nOld saved v5.1 identity text with local edits."
        legacy = {
            "version": 1,
            "sections": [
                {"id": "character_identity", "name": "Old identity", "kind": "text", "scope": "all", "enabled": True, "content": legacy_text},
                {"id": "runtime_truth", "name": "Truth", "kind": "text", "scope": "all", "enabled": True, "content": "TRUTH"},
            ],
        }
        defaults = default_prompt_config("BASE", "MC", "V — IDENTITY CORE v6.1.\\n\\nNEW IDENTITY", "NEW TRUTH")
        migrated = normalize_prompt_config(legacy, fallback=defaults)
        identity = next(x for x in migrated["sections"] if x["id"] == "character_identity")
        backup = next(x for x in migrated["sections"] if x["id"] == "legacy_identity_backup")
        self.assertEqual(identity["content"], "V — IDENTITY CORE v6.1.\\n\\nNEW IDENTITY")
        self.assertFalse(backup["enabled"])
        self.assertEqual(backup["content"], legacy_text)

    def test_legacy_v60_identity_is_migrated_to_v61_and_preserved(self):
        legacy_text = "V — IDENTITY CORE v6.0.\\n\\nOld compact identity with local edits."
        previous_backup = "V — IDENTITY CORE v5.1.\\n\\nOlder saved backup."
        defaults = default_prompt_config(
            "BASE", "MC", "V — IDENTITY CORE v6.1.\\n\\nNEW COMPACT IDENTITY", "NEW TRUTH"
        )
        legacy = {
            "version": 2,
            "sections": [
                {"id": "character_identity", "name": "Identity", "kind": "text",
                 "scope": "all", "enabled": True, "content": legacy_text},
                {"id": "runtime_truth", "name": "Truth", "kind": "text",
                 "scope": "all", "enabled": True, "content": "TRUTH"},
                {"id": "legacy_identity_backup", "name": "v5.1 backup", "kind": "custom",
                 "scope": "all", "enabled": False, "content": previous_backup},
            ],
        }
        migrated = normalize_prompt_config(legacy, fallback=defaults)
        identity = next(x for x in migrated["sections"] if x["id"] == "character_identity")
        backup = next(x for x in migrated["sections"] if x["id"] == "legacy_identity_v60_backup")
        old_backup = next(x for x in migrated["sections"] if x["id"] == "legacy_identity_backup")
        self.assertEqual(identity["content"], "V — IDENTITY CORE v6.1.\\n\\nNEW COMPACT IDENTITY")
        self.assertFalse(backup["enabled"])
        self.assertEqual(backup["content"], legacy_text)
        self.assertEqual(old_backup["content"], previous_backup)

    def test_legacy_main_prompt_is_replaced_and_preserved_as_backup(self):
        old_main = "Ты — V. Твоя личность, характер и голос определяются общим профилем V и Character Core; пользовательские дополнения."
        legacy = {
            "version": 1,
            "sections": [
                {"id": "main_instructions", "name": "Main", "kind": "text", "scope": "chat", "enabled": True, "content": old_main},
            ],
        }
        defaults = default_prompt_config("NEW OPERATIONAL RULES", "MC", "IDENTITY", "TRUTH")
        migrated = normalize_prompt_config(legacy, fallback=defaults)
        main = next(x for x in migrated["sections"] if x["id"] == "main_instructions")
        backup = next(x for x in migrated["sections"] if x["id"] == "legacy_main_prompt_backup")
        self.assertEqual(main["content"], "NEW OPERATIONAL RULES")
        self.assertFalse(backup["enabled"])
        self.assertEqual(backup["content"], old_main)

    def test_nonlegacy_custom_identity_text_is_preserved(self):
        config = default_prompt_config("BASE", "MC", "DEFAULT IDENTITY", "TRUTH")
        identity = next(x for x in config["sections"] if x["id"] == "character_identity")
        identity["content"] = "Авторские дополнительные определения личности."
        normalized = normalize_prompt_config(config, fallback=default_prompt_config("BASE", "MC", "DEFAULT IDENTITY", "TRUTH"))
        self.assertEqual(normalized["sections"][0]["content"], "Авторские дополнительные определения личности.")

    def test_disabled_dynamic_and_custom_text(self):
        config = default_prompt_config("BASE", "MC", "IDENTITY", "TRUTH")
        next(x for x in config["sections"] if x["id"] == "relationship")["enabled"] = False
        config["sections"].append({
            "id": "custom_note",
            "name": "Custom",
            "kind": "custom",
            "scope": "all",
            "enabled": True,
            "content": "CUSTOM",
        })
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "prompt.json"
            save_prompt_config(config, path)
            text = compose_system_prompt("BASE", {"relationship": "RELATIONSHIP"}, config_path=path)
        self.assertNotIn("RELATIONSHIP", text)
        self.assertIn("CUSTOM", text)
        self.assertIn("IDENTITY", text)
        self.assertIn("TRUTH", text)

    def test_chat_and_minecraft_scopes(self):
        config = default_prompt_config("CHAT ONLY", "MC ONLY", "IDENTITY", "TRUTH")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "prompt.json"
            save_prompt_config(config, path)
            chat = compose_system_prompt("CHAT ONLY", {}, scope="chat", config_path=path)
            mc = compose_system_prompt("MC ONLY", {}, scope="minecraft", config_path=path)
        self.assertIn("CHAT ONLY", chat)
        self.assertNotIn("MC ONLY", chat)
        self.assertIn("MC ONLY", mc)
        self.assertNotIn("CHAT ONLY", mc)
        self.assertIn("IDENTITY", mc)
        self.assertIn("TRUTH", mc)

    def test_config_loads_from_disk_with_both_foundations(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "prompt.json"
            save_prompt_config(default_prompt_config("BASE", "MC", "ID", "TRUTH"), path)
            loaded = load_prompt_config(path)
        self.assertEqual(loaded["version"], 2)
        self.assertEqual([x["id"] for x in loaded["sections"][:2]], list(PINNED_SECTION_IDS))
        self.assertTrue(all(x["enabled"] for x in loaded["sections"][:2]))

    def test_architecture_override_replaces_only_identity_layer(self):
        config = default_prompt_config("BASE", "MC", "IDENTITY", "TRUTH")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "prompt.json"
            save_prompt_config(config, path)
            text = compose_system_prompt("BASE", {}, architecture_context="OVERRIDE", config_path=path)
        self.assertTrue(text.startswith("OVERRIDE"))
        self.assertLess(text.index("RUNTIME TRUTH") if "RUNTIME TRUTH" in text else text.index("TRUTH"), text.index("BASE"))


if __name__ == "__main__":
    unittest.main()
