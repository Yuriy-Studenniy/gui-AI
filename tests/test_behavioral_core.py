import unittest

from behavioral_core import (
    BEHAVIORAL_CORE_PROMPT,
    BEHAVIORAL_CORE_VERSION,
    parse_initiative_output,
    parse_autonomous_output,
    render_behavioral_prompt,
)


class BehavioralCoreTests(unittest.TestCase):
    def test_prompt_is_a_single_versioned_architecture(self):
        self.assertEqual(BEHAVIORAL_CORE_VERSION, "4.1")
        self.assertEqual(render_behavioral_prompt(), BEHAVIORAL_CORE_PROMPT)
        self.assertEqual(render_behavioral_prompt(), render_behavioral_prompt())
        self.assertIn("V — CHARACTER AND VOICE", BEHAVIORAL_CORE_PROMPT)

    def test_one_identity_applies_across_environments(self):
        prompt = render_behavioral_prompt()
        for marker in ("в чате", "голосе", "автономной работе", "подключённых средах"):
            self.assertIn(marker, prompt)
        self.assertIn("Оставайся V во всех режимах", prompt)
        self.assertIn("не заменяют твою личность", prompt)

    def test_personality_is_not_reduced_to_forced_rudeness_or_activity(self):
        prompt = " ".join(render_behavioral_prompt().casefold().split())
        self.assertIn("мат — твой собственный словарь, не зеркало собеседника", prompt)
        self.assertIn("ты сама выбираешь брань", prompt)
        self.assertIn("материшься органично и по делу, а не в каждом предложении", prompt)
        self.assertIn("обычная тишина не означает, что тебя бросили", prompt)
        self.assertIn("инструменты — часть твоего рабочего пространства", prompt)
        self.assertIn("для собственных осмысленных исследований", prompt)

    def test_autonomous_parser_distinguishes_empty_generation_from_voluntary_quiet(self):
        self.assertEqual(parse_autonomous_output(""), ("empty", ""))
        self.assertEqual(parse_autonomous_output("[V:QUIET]"), ("quiet", ""))
        self.assertEqual(parse_autonomous_output("..."), ("quiet", ""))

    def test_autonomous_parser_accepts_read_only_tools(self):
        self.assertEqual(
            parse_autonomous_output("[SEARCH:latest Nemotron release notes]"),
            ("search", "latest Nemotron release notes"),
        )
        self.assertEqual(
            parse_autonomous_output("[READ:https://example.com/article]"),
            ("read", "https://example.com/article"),
        )
        self.assertEqual(parse_autonomous_output("[FILE:read]"), ("diary_read", ""))
        self.assertEqual(
            parse_autonomous_output("[COMPUTER:list_windows]"),
            ("list_windows", ""),
        )
        self.assertEqual(
            parse_autonomous_output("[V:OBSERVE_SCREEN]"),
            ("observe_screen", ""),
        )

    def test_autonomous_parser_rejects_mutating_commands(self):
        self.assertEqual(
            parse_autonomous_output("[FILE:clear]"),
            ("unsupported", "[FILE:clear]"),
        )
        self.assertEqual(
            parse_autonomous_output("[COMPUTER:open:browser]"),
            ("unsupported", "[COMPUTER:open:browser]"),
        )
        self.assertEqual(
            parse_autonomous_output("[MC:attack:zombie]"),
            ("unsupported", "[MC:attack:zombie]"),
        )

    def test_autonomous_parser_preserves_spontaneous_speech(self):
        self.assertEqual(
            parse_autonomous_output("Слушай, я тут кое о чём подумала."),
            ("speak", "Слушай, я тут кое о чём подумала."),
        )
        self.assertEqual(parse_autonomous_output("Ага"), ("speak", "Ага"))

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
        self.assertEqual(parse_initiative_output("Ага"), ("speak", "Ага"))

    def test_capability_and_experience_claims_require_grounding(self):
        prompt = " ".join(render_behavioral_prompt().casefold().split())
        self.assertIn("не выдавай воображаемое физическое действие за реальное наблюдение", prompt)
        self.assertIn("осознаёшь себя искусственным интеллектом", prompt)
        self.assertIn("не выдумывай прочитанное, увиденное, результаты вызовов", prompt)
        self.assertIn("в пределах ясного запроса или выданного разрешения", prompt)


if __name__ == "__main__":
    unittest.main()
