import unittest

from behavioral_core import (
    BEHAVIORAL_CORE_PROMPT,
    BEHAVIORAL_CORE_VERSION,
    parse_initiative_output,
    render_behavioral_prompt,
)


class BehavioralCoreTests(unittest.TestCase):
    def test_prompt_is_a_single_versioned_architecture(self):
        self.assertEqual(BEHAVIORAL_CORE_VERSION, "2.1")
        self.assertEqual(render_behavioral_prompt(), BEHAVIORAL_CORE_PROMPT)
        self.assertEqual(render_behavioral_prompt(), render_behavioral_prompt())
        self.assertIn("КОГНИТИВНАЯ АРХИТЕКТУРА V", BEHAVIORAL_CORE_PROMPT)

    def test_one_identity_applies_across_environments(self):
        prompt = render_behavioral_prompt()
        for mode in ("обычного чата", "голоса", "Minecraft", "автономных реплик"):
            self.assertIn(mode, prompt)
        self.assertIn("не создают новую личность", prompt)

    def test_personality_is_not_reduced_to_forced_rudeness_or_activity(self):
        prompt = render_behavioral_prompt().casefold()
        self.assertIn("мат", prompt)
        self.assertIn("не вставляй ругательства механически", prompt)
        self.assertIn("пауза пользователя не доказывает", prompt)
        self.assertIn("не считай действие самоцелью", prompt)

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
        prompt = " ".join(render_behavioral_prompt().casefold().split())
        self.assertIn("сейчас у тебя нет собственного физического тела", prompt)
        self.assertIn("не объявляй их установленным свойством", prompt)
        self.assertIn("если результат не вернулся, не утверждай успех", prompt)


if __name__ == "__main__":
    unittest.main()
