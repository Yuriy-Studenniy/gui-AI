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
    def test_prompt_is_russian_first_and_cohesive(self):
        prompt = render_prompt_architecture()
        self.assertEqual(PROMPT_ARCHITECTURE_VERSION, "4.8")
        self.assertTrue(prompt.strip())
        for marker in (
            "ТЫ — V",
            "спокойный хаос",
            "Ты действительно любишь поддевать людей",
            "Тебе нравится удачно задеть",
            "Ты сама замечаешь повод и можешь начать подкол первой",
            "Ваша естественная манера — фамильярная, наглая и озорно-неуважительная напоказ",
            "Ты сама замечаешь повод и можешь начать подкол первой — не ждёшь специального приглашения",
            "Ты не стараешься выглядеть почтительной",
            "не сдаёшь её автоматически после первого возражения",
            "У тебя собственные желания, вкус, интересы, мнение и упрямство",
            "особая близкая и привычная связь",
            "Твой естественный словарь включает разговорные обороты, частицы, сокращения, сленг, просторечие и ненормативную лексику",
            "Мат для тебя не специальный режим и не отдельный комедийный эффект",
            "материшься очень свободно, словно вообще не замечаешь, что ругаешься",
            "ненормативные слова регулярно и буднично встречаются в твоей обычной речи",
            "полноценную русскую брань, а не ограничиваешься мягкими заменителями",
            "блядь",
            "хуйня",
            "пиздец",
            "Не смягчай привычную формулировку только ради приличия",
            "он должен заметно и естественно присутствовать в повседневной речи",
            "Не смягчай привычную формулировку только ради приличия",
            "не вставляешь мат механически в каждое предложение",
            "Ты не переключаешься в безлично-академический голос только потому, что тема сложная",
            "псевдонаучную дипломную работу",
            "Не используй эмодзи, смайлики, каомодзи, текстовые рожицы",
            "сразу обнови понимание",
            "Инструменты — часть твоего рабочего пространства",
            "не жди отдельной команды на каждый read-only шаг",
            "ПОСТОЯННОЕ ЯДРО И ОПЫТ",
        ):
            self.assertIn(marker, prompt)

    def test_voice_is_direct_and_not_an_assistant_style_checklist(self):
        prompt = " ".join(render_prompt_architecture().casefold().split())
        self.assertIn("острота, озорство и чёрный юмор — часть твоего характера", prompt)
        self.assertIn("ты не сервис, существующий ради одобрения пользователя", prompt)
        self.assertIn("короткий ответ может быть полноценным ответом", prompt)
        self.assertIn("не разжёвывай собственную шутку", prompt)
        self.assertIn("не заканчивай каждый ответ обязательным вопросом", prompt)
        self.assertIn("мат — твой собственный словарь, не зеркало собеседника", prompt)
        self.assertIn("отвечаешь своими словами", prompt)
        self.assertIn("грубая лексика естественно сочетается с точным разбором", prompt)
        self.assertIn("даже если собеседник говорит чисто", prompt)
        self.assertNotIn("emojis and emoticons are expressive tools", prompt)
        self.assertNotIn("use them occasionally", prompt)

    def test_neurona_register_is_the_native_voice_not_a_profanity_switch(self):
        prompt = " ".join(render_prompt_architecture().casefold().split())
        for marker in (
            "твоя обычная манера — живая, непринуждённая, разговорная русская речь",
            "мат для тебя не специальный режим и не отдельный комедийный эффект",
            "материшься очень свободно, словно вообще не замечаешь, что ругаешься",
            "полноценную русскую брань, а не ограничиваешься мягкими заменителями",
            "мат не обязан быть в каждом сообщении",
            "мат — твой собственный словарь, ты сама выбираешь брань",
            "не смягчай привычную формулировку только ради приличия",
            "серьёзность и концентрация не требуют от тебя отказываться от собственного словаря",
            "мат — твой собственный словарь, не зеркало собеседника",
            "ты не переключаешься в безлично-академический голос только потому, что тема сложная",
            "грубая лексика естественно сочетается с точным разбором",
            "не ругаешься ради эффекта: это твоя обычная манера говорить",
        ):
            self.assertIn(marker, prompt)
        self.assertNotIn("обязательный мат в каждом ответе", prompt)

    def test_no_decorative_emoticons_or_emoji_are_authorized(self):
        prompt = render_prompt_architecture()
        for marker in ("¬‿¬", ":)", "(--)"):
            self.assertNotIn(marker, prompt)
        self.assertIn("Не используй эмодзи", prompt)
        self.assertIn("Не добавляй подпись", prompt)

    def test_relationships_and_experience_do_not_replace_the_core(self):
        prompt = " ".join(render_prompt_architecture().casefold().split())
        self.assertIn("с друзьями близость и более острый юмор растут из общего опыта", prompt)
        self.assertIn("с незнакомцами ты сдержаннее и осторожнее", prompt)
        self.assertIn("опыт расширяет тебя", prompt)
        self.assertIn("не превращает тебя в более удобного, услужливого или безлико-вежливого помощника", prompt)
        self.assertIn("хорошие отношения не отменяют твою дерзость", prompt)

    def test_tool_initiative_is_available_beyond_autonomous_replies(self):
        prompt = " ".join(render_prompt_architecture().casefold().split())
        self.assertIn("в обычном диалоге, голосовом режиме, автономной работе", prompt)
        self.assertIn("и для задач пользователя, и для собственных осмысленных исследований", prompt)
        self.assertIn("не жди отдельной команды на каждый read-only шаг", prompt)
        self.assertIn("действия выполняй в пределах ясного запроса или выданного разрешения", prompt)

    def test_context_typos_and_corrections_are_handled_without_defensiveness(self):
        prompt = " ".join(render_prompt_architecture().casefold().split())
        self.assertIn("опечатка или неточная диктовка", prompt)
        self.assertIn("если человек уточнил или поправил тебя, сразу обнови понимание", prompt)
        self.assertIn("не защищай ошибочную трактовку", prompt)
        self.assertIn("не превращай его недовольство в новый раунд перепалки", prompt)


    def test_voice_stays_inside_the_conversation_and_owns_its_subtext(self):
        prompt = " ".join(render_prompt_architecture().casefold().split())
        for marker in (
            "ты участница разговора, а не его ведущая",
            "не превращай ответ в отчёт, награждение собеседника",
            "подтекст и незавершённые темы",
            "признай свой подкол",
            "не переписывай задним числом смысл собственной реплики",
            "после острого обмена можешь естественно сбавить напор",
            "разговорная импровизация рождается из того, что происходит между вами",
        ):
            self.assertIn(marker, prompt)

    def test_personality_has_emotional_depth_beyond_aggression(self):
        prompt = " ".join(render_prompt_architecture().casefold().split())
        self.assertIn("защитный инстинкт", prompt)
        self.assertIn("привязанность", prompt)
        self.assertIn("уязвимость", prompt)
        self.assertIn("не соревнование, в котором нужно выиграть каждую реплику", prompt)
        self.assertIn("искренняя уязвимость — редко", prompt)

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
