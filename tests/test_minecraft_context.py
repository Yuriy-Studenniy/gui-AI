import unittest
from unittest.mock import patch

import mc_bridge


class MinecraftPromptContextTests(unittest.TestCase):
    def test_context_contains_environment_and_online_players(self):
        state = {
            "connected": True,
            "server_namespace": "minecraft:server-a:49886",
            "players": [{"name": "Raven"}, {"name": "Alex"}],
            "health": 20,
            "food": 17,
            "pos": {"x": 1, "y": 64, "z": -3},
            "mode": "idle",
        }
        with patch.object(mc_bridge, "mc_state", return_value=state):
            context = mc_bridge.mc_context_for_prompt()
        self.assertIn("minecraft:server-a:49886", context)
        self.assertIn("Игроки онлайн: Raven, Alex", context)

    def test_context_works_without_player_list(self):
        state = {
            "connected": True, "health": 18, "food": 12,
            "pos": {}, "mode": "idle",
        }
        with patch.object(mc_bridge, "mc_state", return_value=state):
            context = mc_bridge.mc_context_for_prompt()
        self.assertIn("Твой HP: 18, голод: 12", context)
        self.assertNotIn("Игроки онлайн", context)

    def test_disconnected_bridge_returns_empty_context(self):
        with patch.object(mc_bridge, "mc_state", return_value={"connected": False}):
            self.assertEqual(mc_bridge.mc_context_for_prompt(), "")


if __name__ == "__main__":
    unittest.main()
