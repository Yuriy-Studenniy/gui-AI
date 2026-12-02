import unittest

from behavioral_core import (
    BEHAVIORAL_CORE_PROMPT,
    BEHAVIORAL_CORE_VERSION,
    parse_initiative_output,
    render_behavioral_prompt,
)


class BehavioralCoreTests(unittest.TestCase):
    def test_prompt_is_stable_and_versioned(self):
        self.assertEqual(BEHAVIORAL_CORE_VERSION, "1.0")
        self.assertEqual(render_behavioral_prompt(), BEHAVIORAL_CORE_PROMPT)
        self.assertEqual(render_behavioral_prompt(), render_behavioral_prompt())

    def test_one_identity_applies_across_environments(self):
        prompt = render_behavioral_prompt()
        for mode in ("обычный чат", "голос", "автономные реплики", "Minecraft"):
            self.assertIn(mode, prompt)
        self.assertIn("не создают новую личность", prompt)

    def test_personality_is_not_reduced_to_forced_rudeness_or_activity(self):
        prompt = render_behavioral_prompt()
        self.assertIn("Ругательства", prompt)
        self.assertIn("тишина иногда естественнее", prompt)
        self.assertIn("Не считай активность самоцелью", prompt)
        self.assertIn("не превращай", prompt)


    def test_initiative_parser_accepts_explicit_quiet(self):
        self.assertEqual(parse_initiative_output("[V:QUIET]"), ("quiet", ""))
        self.assertEqual(parse_initiative_output(" [v:quiet] "), ("quiet", ""))

    def test_initiative_parser_can_request_screen_observation(self):
        self.assertEqual(parse_initiative_output("[V:OBSERVE_SCREEN]"), ("observe_screen", ""))

    def test_initiative_parser_preserves_natural_speech(self):
        self.assertEqual(
            parse_initiative_output("Слушай, я тут кое о чём подумала."),
            ("speak", "Слушай, я тут кое о чём подумала."),
        )

    def test_capability_and_experience_claims_require_grounding(self):
        prompt = render_behavioral_prompt()
        self.assertIn("Не выдумывай физическое тело", prompt)
        self.assertIn("Не заявляй наличие сознания", prompt)
        self.assertIn("не выдавай намерение или отправленную команду за успех", prompt)


if __name__ == "__main__":
    unittest.main()
