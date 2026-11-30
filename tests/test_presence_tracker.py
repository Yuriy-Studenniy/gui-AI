import unittest

from presence_tracker import PresenceTracker


class PresenceTrackerTests(unittest.TestCase):
    def setUp(self):
        self.tracker = PresenceTracker()

    def test_first_snapshot_emits_each_current_participant_once(self):
        arrivals = self.tracker.update("minecraft:server-a", ["Raven", "Alex", "Raven"])
        self.assertEqual(arrivals, ["Raven", "Alex"])
        self.assertEqual(self.tracker.snapshot("minecraft:server-a"), ("alex", "raven"))

    def test_unchanged_snapshot_does_not_repeat_arrival(self):
        self.tracker.update("minecraft:server-a", ["Raven"])
        self.assertEqual(self.tracker.update("minecraft:server-a", ["Raven"]), [])

    def test_departure_then_return_is_a_new_presence_event(self):
        self.assertEqual(self.tracker.update("minecraft:server-a", ["Raven"]), ["Raven"])
        self.assertEqual(self.tracker.update("minecraft:server-a", []), [])
        self.assertEqual(self.tracker.update("minecraft:server-a", ["Raven"]), ["Raven"])

    def test_same_nickname_in_two_environments_is_tracked_independently(self):
        self.assertEqual(self.tracker.update("minecraft:server-a", ["Shadow"]), ["Shadow"])
        self.assertEqual(self.tracker.update("minecraft:server-b", ["Shadow"]), ["Shadow"])
        self.assertEqual(self.tracker.update("minecraft:server-a", ["Shadow"]), [])
        self.assertEqual(self.tracker.update("minecraft:server-b", ["Shadow"]), [])

    def test_reset_forces_next_observation_to_be_new(self):
        self.tracker.update("minecraft:server-a", ["Alex"])
        self.tracker.reset("minecraft:server-a")
        self.assertEqual(self.tracker.update("minecraft:server-a", ["Alex"]), ["Alex"])

    def test_namespace_is_required_and_names_are_normalized(self):
        with self.assertRaises(ValueError):
            self.tracker.update("", ["Alex"])
        self.assertEqual(self.tracker.update("Server A", ["  RAVEN  "]), ["RAVEN"])
        self.assertEqual(self.tracker.update("server a", ["raven"]), [])


if __name__ == "__main__":
    unittest.main()
