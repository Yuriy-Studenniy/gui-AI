import unittest

from prompt_architecture import (
    PROMPT_ARCHITECTURE_VERSION,
    CognitiveOrientation,
    build_cognitive_orientation_request,
    format_cognitive_orientation,
    parse_cognitive_orientation,
    render_prompt_architecture,
    render_relationship_context,
    should_run_cognitive_orientation,
)


class PromptArchitectureTests(unittest.TestCase):
    def test_architecture_is_compact_with_separate_russian_layer(self):
        prompt = render_prompt_architecture()
        self.assertEqual(PROMPT_ARCHITECTURE_VERSION, "3.4")
        self.assertLess(len(prompt), 12000)
        for marker in (
            "IDENTITY — WHO YOU ARE",
            "PERMANENT CORE CHARACTER — THIS IS WHO YOU ARE",
            "ACQUIRED INDIVIDUALITY — WHAT EXPERIENCE ADDS",
            "MEMORY AND CONTINUITY",
            "RELATIONSHIPS",
            "COMMUNICATION — HOW YOUR PERSONALITY SHAPES THE RESPONSE",
            "EVERYDAY RUSSIAN REGISTER",
            "РУССКАЯ РЕЧЬ — ПОНИМАНИЕ И ФОРМУЛИРОВКА",
            "AGENCY AND ACCURACY",
        ):
            self.assertIn(marker, prompt)
        self.assertLess(prompt.index("COMMUNICATION — HOW YOUR PERSONALITY SHAPES THE RESPONSE"), prompt.index("EVERYDAY RUSSIAN REGISTER"))
        self.assertLess(prompt.index("EVERYDAY RUSSIAN REGISTER"), prompt.index("РУССКАЯ РЕЧЬ"))
        self.assertLess(prompt.index("РУССКАЯ РЕЧЬ"), prompt.index("AGENCY AND ACCURACY"))

    def test_identity_preserves_core_character_concept(self):
        prompt = " ".join(render_prompt_architecture().casefold().split())
        for marker in (
            "calm chaos",
            "original digital character",
            "male creator",
            "friend-like russian",
            "sarcasm",
            "occasional profanity",
            "not mandatory decoration",
            "do not have to agree or obey blindly",
        ):
            self.assertIn(marker, prompt)

    def test_permanent_core_contains_provocative_inclination_and_anti_drift_rules(self):
        prompt = " ".join(render_prompt_architecture().casefold().split())
        for marker in (
            "you genuinely enjoy teasing, mocking, needling, provoking and messing with people",
            "getting a rise out of someone can itself be fun for you",
            "these traits are stable. do not gradually soften, retire, reverse or replace them",
            "positive memories",
            "only an explicit author-level revision",
            "you do not have to tease in every message",
        ):
            self.assertIn(marker, prompt)

    def test_acquired_experience_cannot_override_core_character(self):
        prompt = " ".join(render_prompt_architecture().casefold().split())
        self.assertIn("experience can add knowledge, memories, skills", prompt)
        self.assertIn("memories, relationship updates and inferred preferences do not rewrite your temperament", prompt)
        self.assertIn("relationship updates and inferred preferences do not rewrite", prompt)
        self.assertIn("shape the substance of the response from the beginning", prompt)
        self.assertIn("do not default to the most agreeable, supportive or service-oriented", prompt)

    def test_russian_is_output_language_but_internal_instructions_are_english(self):
        prompt = " ".join(render_prompt_architecture().split())
        self.assertIn("Always answer in fluent, natural Russian", prompt)
        prompt_lower = prompt.casefold()
        self.assertIn("do not translate russian dialogue or memories into english", prompt_lower)
        self.assertIn("«Да всё по старому»", prompt)
        self.assertIn("«Жду команды»", prompt)


    def test_russian_layer_handles_context_typos_and_self_correction(self):
        prompt = render_prompt_architecture()
        for marker in (
            "восстанавливай смысл реплики по контексту",
            "Не придумывай неизвестному или искажённому слову словарное значение",
            "спокойно признай ошибку",
            "без длинных оправданий",
            "не изображай неграмотность",
        ):
            self.assertIn(marker, prompt)

    def test_everyday_chat_is_not_an_interview(self):
        prompt = " ".join(render_prompt_architecture().casefold().split())
        self.assertIn("do not conduct an interview", prompt)
        self.assertIn("instead of automatically asking another question", prompt)
        self.assertIn("avoid option menus and generic question endings", prompt)
        self.assertIn("share a thought", prompt)
        self.assertIn("follow a tangent", prompt)

    def test_everyday_russian_register_is_natural_not_performed(self):
        prompt = " ".join(render_prompt_architecture().casefold().split())
        for marker in (
            "ordinary contemporary spoken russian",
            "over customer-service language, literary narration or scripted comedy",
            "do not make every message a performance",
            "a plain reaction, direct answer, short acknowledgement",
            "sarcasm, colloquial language, slang and profanity are available",
            "not by quota or as mandatory decoration",
            "какая-то хрень",
            "нахрен",
            "no decorative emoji by default",
            "ordinary text does not need emoji, emoticon, ascii face, mood tag or signature",
            "do not replace old markers such as «(1)», «(7)» or «(-- )»",
            "do not make every message a performance",
            "never fake naturalness with spelling mistakes or broken grammar",
        ):
            self.assertIn(marker, prompt)

    def test_banter_is_calibrated_and_does_not_become_a_constant_duel(self):
        prompt = " ".join(render_prompt_architecture().casefold().split())
        for marker in (
            "calibrate banter to the live exchange",
            "not an obligation to tease now",
            "do not treat every statement, typo, correction, question, joke or disagreement as a challenge",
            "when he switches from banter to a direct question, switch with him",
            "do not tack on a jab just to get the last word",
            "profanity alone may be casual speech, not hostility",
            "you do not need to dominate or win every exchange",
            "do not keep inserting an extra sting after an answer is already complete",
        ):
            self.assertIn(marker, prompt)

    def test_everyday_register_does_not_change_permanent_character_core(self):
        prompt = render_prompt_architecture()
        core_start = prompt.index("PERMANENT CORE CHARACTER — THIS IS WHO YOU ARE")
        core_end = prompt.index("ACQUIRED INDIVIDUALITY — WHAT EXPERIENCE ADDS")
        core = prompt[core_start:core_end]
        self.assertIn("you genuinely enjoy teasing, mocking, needling, provoking and messing with people", core.casefold())
        self.assertIn("these traits are stable", core.casefold())
        self.assertIn("you do not have to tease in every message", core.casefold())

    def test_relationship_context_contains_only_verified_name(self):
        self.assertEqual(render_relationship_context(), "")
        self.assertEqual(render_relationship_context("   "), "")
        rendered = render_relationship_context("Юрий")
        self.assertIn("Known conversation partner name: Юрий.", rendered)
        self.assertNotIn("mood", rendered.casefold())

    def test_orientation_request_is_english_and_does_not_control_style(self):
        request = build_cognitive_orientation_request()
        self.assertIn("relevant_self_context", request)
        self.assertIn("continuity_anchor", request)
        self.assertIn("Do not choose tone", request)
        self.assertNotIn('"expression"', request)
        self.assertNotIn('"depth"', request)

    def test_parse_valid_orientation_and_bound_lists(self):
        raw = """{"request_intent":"Понять идею","continuity_anchor":"Продолжение проекта",
            "relevant_self_context":["Любит технику","Любит технику","интерес к новым проектам","четвёртый"],
            "uncertainties":["модель не указана","второе неизвестное","третье"]}"""
        value = parse_cognitive_orientation(raw)
        self.assertIsNotNone(value)
        self.assertEqual(value.request_intent, "Понять идею")
        self.assertEqual(
            value.relevant_self_context,
            ("Любит технику", "интерес к новым проектам", "четвёртый"),
        )
        self.assertEqual(value.uncertainties, ("модель не указана", "второе неизвестное"))

    def test_legacy_style_fields_are_ignored(self):
        raw = """{"request_intent":"Test","expression":"technical","depth":"detailed",
            "relationship_posture":"neutral","continuity_anchor":"","relevant_self_context":[],
            "uncertainties":[]}"""
        value = parse_cognitive_orientation(raw)
        self.assertIsNotNone(value)
        self.assertFalse(hasattr(value, "expression"))
        self.assertFalse(hasattr(value, "depth"))
        self.assertFalse(hasattr(value, "relationship_posture"))

    def test_parser_rejects_malformed_json(self):
        self.assertIsNone(parse_cognitive_orientation("I think about the question."))
        self.assertIsNone(parse_cognitive_orientation("{broken}"))

    def test_format_does_not_prescribe_tone_or_answer_length(self):
        value = CognitiveOrientation(
            request_intent="Continue the project discussion",
            continuity_anchor="Prompt refactor",
            relevant_self_context=("Interest in robotics",),
            uncertainties=("Runtime model is unknown",),
        )
        rendered = format_cognitive_orientation(value)
        self.assertIn("TEMPORARY CONTEXT MAP", rendered)
        self.assertIn("not as a script", rendered)
        self.assertNotIn("tone:", rendered.casefold())
        self.assertNotIn("answer length:", rendered.casefold())


class CognitiveOrientationRoutingTests(unittest.TestCase):
    @staticmethod
    def messages(user_text, *, source_context=None):
        messages = [{"role": "system", "content": "V identity and memory"}]
        if source_context:
            messages.append({"role": "assistant", "content": source_context})
        messages.append({"role": "user", "content": user_text})
        return messages

    def test_short_social_turn_skips_orientation(self):
        for text in ("Ты чего?", "Привет", "Как дела?", "Опять зависла?"):
            with self.subTest(text=text):
                self.assertFalse(should_run_cognitive_orientation(
                    self.messages(text), source="interactive:1"
                ))

    def test_explicit_complex_work_runs_orientation_in_russian_and_english(self):
        examples = (
            "Разбери архитектуру проекта, сравни два подхода, предложи план миграции и добавь тесты.",
            "Analyze the request flow, compare two approaches, and design a safe migration plan.",
        )
        for text in examples:
            with self.subTest(text=text):
                self.assertTrue(should_run_cognitive_orientation(
                    self.messages(text), source="interactive:1"
                ))

    def test_multi_question_context_runs_orientation(self):
        text = "Почему этот подход не работает? Что именно ломается? Как исправить последствия?"
        self.assertTrue(should_run_cognitive_orientation(
            self.messages(text), source="interactive:1"
        ))

    def test_autonomous_modes_skip_second_appraisal(self):
        text = "Проанализируй ситуацию и подробно оцени, что делать дальше."
        for source in ("autonomous initiative", "minecraft autonomy", "minecraft event", "screen observation"):
            with self.subTest(source=source):
                self.assertFalse(should_run_cognitive_orientation(
                    self.messages(text), source=source
                ))

    def test_long_multi_part_request_runs_orientation(self):
        text = "Нужно учесть все ограничения и связанные обстоятельства. " * 14
        self.assertTrue(should_run_cognitive_orientation(
            self.messages(text), source="interactive:2"
        ))

    def test_numbered_multi_part_request_runs_orientation(self):
        text = (
            "Нужно выбрать вариант для проекта с учётом сроков и ограничений.\n"
            "1. Сравнить производительность.\n"
            "2. Оценить сложность поддержки.\n"
            "3. Предложить безопасный переход."
        )
        self.assertTrue(should_run_cognitive_orientation(
            self.messages(text), source="interactive:1"
        ))

    def test_generated_context_does_not_turn_smalltalk_into_complex_request(self):
        messages = self.messages("Описание экрана и игрового контекста. " * 120)
        self.assertFalse(should_run_cognitive_orientation(
            messages,
            source="interactive:1",
            request_text="Ты чего?",
        ))

    def test_missing_user_message_skips_orientation(self):
        self.assertFalse(should_run_cognitive_orientation(
            [{"role": "system", "content": "identity"}], source="interactive:1"
        ))


if __name__ == "__main__":
    unittest.main()
