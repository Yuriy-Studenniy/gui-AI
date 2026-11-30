import threading
import unittest

from session_memory import SessionMemory


class SessionMemoryTests(unittest.TestCase):
    def setUp(self):
        self.memory = SessionMemory()

    def tearDown(self):
        self.memory.close()

    def test_list_compatibility_and_order(self):
        self.memory.append({"role": "user", "content": "Первая реплика"})
        self.memory.append({"role": "assistant", "content": "Ответ V"})
        self.assertEqual(len(self.memory), 2)
        self.assertEqual(self.memory[-1]["content"], "Ответ V")
        self.assertEqual(
            [item["role"] for item in self.memory[-2:]],
            ["user", "assistant"],
        )

    def test_search_finds_older_detail(self):
        original = self.memory.append_message(
            "user",
            "Мы решили оставить текущую стратегию запуска приложений.",
            source="typed_chat",
        )
        for index in range(30):
            self.memory.append_message(
                "assistant",
                f"Промежуточный разговор номер {index} про погоду и музыку.",
            )

        found = self.memory.search_messages("стратегию запуска приложений")
        self.assertTrue(found)
        self.assertEqual(found[0]["message_uid"], original["message_uid"])

    def test_message_window_includes_context(self):
        first = self.memory.append_message("user", "Мы сравнили три варианта.")
        self.memory.append_message("assistant", "Первый вариант слишком сложный.")
        self.memory.append_message("user", "Второй проще и надёжнее.")
        self.memory.append_message("assistant", "Тогда выбираем второй.")

        window = self.memory.message_window(first["message_uid"], before=0, after=3)
        self.assertEqual(len(window), 4)
        self.assertEqual(window[2]["content"], "Второй проще и надёжнее.")
        self.assertEqual(window[3]["content"], "Тогда выбираем второй.")

    def test_events_and_episodes_are_searchable(self):
        self.memory.append_event(
            "decision",
            "Решили не менять текущий способ открытия приложений.",
            payload={"reason": "Сохранить проверенное поведение"},
        )
        self.memory.append_episode(
            "Обсуждение запуска приложений",
            "Сравнили варианты и решили оставить текущую стратегию.",
            tags=["project", "decision"],
        )
        self.assertTrue(self.memory.search_events("открытия приложений"))
        self.assertEqual(len(self.memory.snapshot_events(limit=1)), 1)
        self.assertTrue(self.memory.search_episodes("стратегию запуска"))

    def test_clear_starts_an_empty_new_session(self):
        old_session = self.memory.session_id
        self.memory.append({"role": "user", "content": "Тестовая переписка"})
        self.memory.append_event("test", "Тестовое событие")
        self.memory.clear()

        self.assertNotEqual(self.memory.session_id, old_session)
        self.assertEqual(len(self.memory), 0)
        self.assertEqual(self.memory.search_messages("тестовая"), [])
        self.assertEqual(self.memory.search_events("тестовое"), [])

    def test_duplicate_message_id_is_idempotent(self):
        uid = "stable-message-id"
        first = self.memory.append_message(
            "user", "Одна запись", message_uid=uid
        )
        second = self.memory.append_message(
            "user", "Другая запись", message_uid=uid
        )
        self.assertEqual(first["message_uid"], second["message_uid"])
        self.assertEqual(second["content"], "Одна запись")
        self.assertEqual(len(self.memory), 1)

    def test_parallel_appends_are_not_lost(self):
        count_per_thread = 25
        thread_count = 4

        def writer(thread_id):
            for index in range(count_per_thread):
                self.memory.append_message(
                    "assistant",
                    f"Сообщение {thread_id}:{index}",
                    source="parallel_test",
                )

        threads = [
            threading.Thread(target=writer, args=(thread_id,))
            for thread_id in range(thread_count)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(len(self.memory), count_per_thread * thread_count)

    def test_close_releases_session(self):
        memory = SessionMemory()
        memory.close()
        with self.assertRaises(RuntimeError):
            len(memory)


if __name__ == "__main__":
    unittest.main()
