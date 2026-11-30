# V Core — тестирование памяти, контекста и Character Core

## Автоматические проверки

Из корня репозитория запусти:

    py -m py_compile portable_v5_nvidia.py session_memory.py episode_consolidation.py context_builder.py character_core.py
    py -m unittest discover -s tests -v

Последний CI:
- run [46500867950](https://github.com/Yuriy-Studenniy/gui-AI/actions/runs/46500867950)
- commit: 8d2900794011e289544f9749b1da9d4cddfb45ec
- компиляция пяти Python-модулей: passed;
- 37 unit-тестов: passed;
- Ubuntu / Python 3.11;
- GUI, NVIDIA API, голос и Minecraft runtime в CI не запускаются.

### Распределение тестов

- test_session_memory.py: 8 тестов хранилища и поиска сообщений/событий.
- test_episode_consolidation.py: 8 тестов JSON-консолидации, source links, retry и session reset.
- test_context_builder.py: 9 тестов порядка слоёв, очистки пустых слоёв, ролей и режимных инструкций.
- test_character_core.py: 12 тестов профиля, provenance/confidence, дублей/конфликтов claims, session state, reset и лимитов.

## Session Memory — Windows-подтверждение

Пользователь подтвердил:
- поиск старых сообщений;
- создание эпизода после 12 новых видимых сообщений;
- retrieval созданного эпизода в следующий запрос.

Диагностика эпизодов:
- [EPISODE] Порог достигнут — набрано 12 сообщений;
- [EPISODE] Ответ модели получен — NVIDIA вернула ответ;
- [EPISODE] СОЗДАН — эпизод записан в in-memory store;
- [EPISODE] Retrieval: в контекст добавлено эпизодов: 1 — сводка передана модели.

Эпизоды хранятся в SQLite :memory:, исчезают при закрытии процесса и очистке чата, не пишутся в memory.json.

## Unified Context Builder — Windows-подтверждение

Пользователь подтвердил запуск приложения с новой веткой и появление строки [CONTEXT] Собран общий контекст при обычном запросе. Строка выводит число recent messages, наличие основных слоёв, размер retrieved context и число mode/tool правил; текст переписки не печатается.

Unified Context Builder используется основным ask_model(), generate_reaction(), App.auto_speak() и Minecraft hunger/danger/autonomy paths. Mode-specific system prompts и tool policy остаются отдельными.

## Character Core — архитектура

character_core.py добавляет:
- стабильный identity profile V;
- записи belief/preference/interest/value с provenance/confidence/status;
- объединение повторного evidence для одинакового тезиса;
- сохранение разных/конфликтующих формулировок отдельно;
- session-local focus and motives;
- зеркало mood/energy из legacy relationship state.

Ограничения первой версии:
- claims не извлекаются автоматически из переписки;
- нет model-driven belief revision;
- нет записи claims в файлы/SQLite;
- record_claim() существует как программный API и пока не открыт модели;
- relationship.json остаётся источником истины для mood/energy/trust;
- тестовые реплики не превращаются в постоянные факты V.

## Windows live-test для feature/character-core

Активная ветка: feature/character-core.

1. Обновить portable_v5_nvidia.py и добавить рядом character_core.py.
2. Оставить существующие session_memory.py, episode_consolidation.py и context_builder.py.
3. Добавить tests/test_character_core.py в текущую папку tests; обновить tests/test_context_builder.py.
4. Запустить команды из раздела автоматических проверок. Ожидается Ran 37 tests и OK.
5. Запустить приложение из PowerShell: py portable_v5_nvidia.py.
6. Отправить обычное сообщение. Ожидаемая строка диагностики: [CONTEXT] ... character=yes/0 claims; relationship=... . Это подтверждает, что ядро включено даже при пустом реестре claims.
7. Проверить, что обычный стиль V и текущее настроение не изменились непредсказуемо, а старый поиск/эпизодическая память работают.
8. Проверить одну автономную реплику. При доступном Minecraft-мосте — одну игровую реакцию, убедившись, что его system prompt и команды не изменились.
9. Очистить чат и убедиться, что session claims/focus/motives очищаются; стабильный профиль остаётся. Сейчас реестр claims по умолчанию пуст, поэтому проверка reset mainly относится к программным тестам.

Не считать CI проверкой Windows GUI, NVIDIA API, голосовых устройств или Minecraft. После этой live-проверки проектировать только контролируемый путь обновления убеждений, не обучать их на каждой случайной реплике.
