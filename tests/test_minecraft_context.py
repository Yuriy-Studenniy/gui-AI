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

    def setUp(self):
        mc_bridge.mc_reset_event_cursor()

    def tearDown(self):
        mc_bridge.mc_reset_event_cursor()

    def test_first_poll_starts_at_latest_and_does_not_backfill_old_events(self):
        response = unittest.mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "session_id": "session-a", "latest_cursor": 7,
            "next_cursor": 7, "events": [], "overflow": False,
        }
        with patch.object(mc_bridge.requests, "get", return_value=response) as get:
            result = mc_bridge.mc_experience_events()
        self.assertEqual(result["events"], [])
        self.assertEqual(get.call_args.kwargs["params"]["after"], "latest")

    def test_existing_memory_database_can_replay_buffered_events_from_cursor_zero(self):
        response = unittest.mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "session_id": "session-a",
            "latest_cursor": 2,
            "next_cursor": 2,
            "events": [{"event_id": "session-a:1"}, {"event_id": "session-a:2"}],
            "overflow": False,
        }
        with patch.object(mc_bridge.requests, "get", return_value=response) as get:
            result = mc_bridge.mc_experience_events(replay_on_start=True)
        self.assertEqual(len(result["events"]), 2)
        self.assertEqual(get.call_args.kwargs["params"]["after"], "0")

    def test_explicit_journal_id_is_preferred_over_legacy_session_id(self):
        response = unittest.mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "journal_id": "stable-journal-id",
            "session_id": "legacy-field-value",
            "latest_cursor": 0,
            "next_cursor": 0,
            "events": [],
            "overflow": False,
        }
        with patch.object(mc_bridge.requests, "get", return_value=response):
            result = mc_bridge.mc_experience_events()
        self.assertEqual(result["session_id"], "stable-journal-id")

    def test_next_poll_uses_last_cursor_and_returns_only_new_events(self):
        responses = []
        first = unittest.mock.Mock()
        first.raise_for_status.return_value = None
        first.json.return_value = {
            "session_id": "session-a", "latest_cursor": 7,
            "next_cursor": 7, "events": [], "overflow": False,
        }
        second = unittest.mock.Mock()
        second.raise_for_status.return_value = None
        second.json.return_value = {
            "session_id": "session-a", "latest_cursor": 9,
            "next_cursor": 9,
            "events": [{"event_id": "session-a:8"}, {"event_id": "session-a:9"}],
            "overflow": False,
        }
        responses.extend([first, second])
        with patch.object(mc_bridge.requests, "get", side_effect=responses) as get:
            mc_bridge.mc_experience_events()
            result = mc_bridge.mc_experience_events()
        self.assertEqual([x["event_id"] for x in result["events"]],
                         ["session-a:8", "session-a:9"])
        self.assertEqual(get.call_args.kwargs["params"]["after"], "7")

    def test_bridge_session_restart_resets_cursor_to_new_session(self):
        first = unittest.mock.Mock()
        first.raise_for_status.return_value = None
        first.json.return_value = {
            "session_id": "session-a", "latest_cursor": 20,
            "next_cursor": 20, "events": [], "overflow": False,
        }
        restarted = unittest.mock.Mock()
        restarted.raise_for_status.return_value = None
        restarted.json.return_value = {
            "session_id": "session-b", "latest_cursor": 2,
            "next_cursor": 2, "events": [{"event_id": "session-b:1"}],
            "overflow": False,
        }
        with patch.object(mc_bridge.requests, "get", side_effect=[first, restarted]) as get:
            mc_bridge.mc_experience_events()
            result = mc_bridge.mc_experience_events()
        self.assertEqual(result["session_id"], "session-b")
        self.assertEqual(result["events"][0]["event_id"], "session-b:1")
        self.assertEqual(get.call_args.kwargs["params"]["session_id"], "session-a")

    def test_event_buffer_overflow_is_reported(self):
        response = unittest.mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "session_id": "session-a", "latest_cursor": 300,
            "next_cursor": 50, "events": [{"event_id": "session-a:50"}],
            "overflow": True,
        }
        # Establish the cursor/session first.
        seed = unittest.mock.Mock()
        seed.raise_for_status.return_value = None
        seed.json.return_value = {
            "session_id": "session-a", "latest_cursor": 0,
            "next_cursor": 0, "events": [], "overflow": False,
        }
        with patch.object(mc_bridge.requests, "get", side_effect=[seed, response]):
            mc_bridge.mc_experience_events()
            result = mc_bridge.mc_experience_events()
        self.assertTrue(result["overflow"])

    def test_disconnected_bridge_returns_empty_context(self):
        with patch.object(mc_bridge, "mc_state", return_value={"connected": False}):
            self.assertEqual(mc_bridge.mc_context_for_prompt(), "")

    def test_mc_state_caches_server_namespace(self):
        response = unittest.mock.Mock()
        response.json.return_value = {
            "connected": True,
            "server_namespace": "minecraft:example.org:25565",
        }
        with patch.object(mc_bridge.requests, "get", return_value=response):
            state = mc_bridge.mc_state()
        self.assertTrue(state["connected"])
        self.assertEqual(mc_bridge.mc_server_namespace(), "minecraft:example.org:25565")

    def test_mc_state_clears_namespace_after_connection_error(self):
        response = unittest.mock.Mock()
        response.json.return_value = {
            "connected": True,
            "server_namespace": "minecraft:example.org:25565",
        }
        with patch.object(mc_bridge.requests, "get", return_value=response):
            mc_bridge.mc_state()
        with patch.object(mc_bridge.requests, "get", side_effect=TimeoutError()):
            state = mc_bridge.mc_state()
        self.assertFalse(state["connected"])
        self.assertEqual(mc_bridge.mc_server_namespace(), "")


if __name__ == "__main__":
    unittest.main()
