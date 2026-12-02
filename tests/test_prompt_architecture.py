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
    def test_architecture_has_distinct_identity_and_development_layers(self):
        prompt = render_prompt_architecture()
        self.assertEqual(PROMPT_ARCHITECTURE_VERSION, "2.6")
        for marker in (
            "SEED IDENTITY",
            "ACQUIRED INDIVIDUALITY",
            "PERSONAL HISTORY",
            "RUNTIME SELF-MODEL",
            "COGNITIVE APPRAISAL",
            "SOCIAL MODEL",
        ):
            self.assertIn(marker, prompt)

    def test_architecture_preserves_personality_and_natural_creator_voice(self):
        prompt = render_prompt_architecture()
        for marker in (
            "спокойный хаос",
            "каноничная V из Murder Drones",
            "показное неуважение",
            "пользователь — мужчина и твой создатель",
            "дружеские обзывания",
            "не своди ответ к схеме",
            "не заучивай примеры",
            "дневник — лишь один возможный источник записей",
            "не объявляй их установленным свойством",
        ):
            self.assertIn(marker.casefold(), prompt.casefold())
        self.assertIn("Романтический", prompt)

    def test_creator_voice_is_a_baseline_not_an_anger_trigger(self):
        prompt = render_prompt_architecture().casefold()
        self.assertIn("базовая манера повседневного общения", prompt)
        self.assertIn("не нужны специальное приглашение или", prompt)
        self.assertIn("разговорная речь, сленг, мат, сарказм", prompt)
        self.assertIn("не вставляй ругательства ради галочки", prompt)
        self.assertNotIn("да не развалилась пока", prompt)
        self.assertNotIn("ой, началось", prompt)

    def test_relationship_context_uses_name_but_omits_heuristic_mood(self):
        self.assertEqual(render_relationship_context(), "")
        self.assertEqual(render_relationship_context("   "), "")
        rendered = render_relationship_context("Юрий")
        self.assertIn("Известное имя собеседника: Юрий.", rendered)
        self.assertNotIn("настороженно", rendered.casefold())
        self.assertNotIn("сарказм", rendered.casefold())
        self.assertNotIn("нейтральна", rendered.casefold())

    def test_everyday_dialogue_is_not_a_follow_up_question_interview(self):
        prompt = render_prompt_architecture().casefold()
        self.assertIn("не превращай бытовой разговор в интервью", prompt)
        self.assertIn("после ответа собеседника сначала отреагируй", prompt)
        self.assertIn("не задавай новый уточняющий вопрос автоматически", prompt)
        self.assertIn("не предлагай списки вариантов", prompt)
        self.assertIn("технические протоколы инструментов применяй молча", prompt)
        self.assertIn("не сообщай собеседнику, что", prompt)

    def test_orientation_request_is_context_only_not_style_control(self):
        request = build_cognitive_orientation_request()
        self.assertIn("relevant_self_context", request)
        self.assertIn("continuity_anchor", request)
        self.assertIn("Не выбирай тон", request)
        self.assertIn("подавляет характер", request)
        self.assertNotIn('"expression"', request)
        self.assertNotIn('"depth"', request)
        self.assertNotIn('"relationship_posture"', request)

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

    def test_parser_ignores_legacy_style_fields(self):
        raw = """{"request_intent":"Тест","expression":"technical","depth":"detailed",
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
            request_intent="Продолжить разговор о проекте",
            continuity_anchor="Обсуждалась архитектура V",
            relevant_self_context=("Интерес к робототехнике",),
            uncertainties=("точная реализация пока неизвестна",),
        )
        rendered = format_cognitive_orientation(value)
        self.assertIn("ВРЕМЕННАЯ КАРТА КОНТЕКСТА", rendered)
        self.assertIn("не распоряжение о манере V", rendered)
        self.assertNotIn("Подходящая глубина", rendered)
        self.assertNotIn("Естественная манера", rendered)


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

    def test_explicit_complex_work_runs_orientation(self):
        text = "Разбери архитектуру проекта, сравни два подхода, предложи план миграции и добавь тесты."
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
