# Управление долговременной памятью V

**Статус:** первая версия реализована в feature/character-core; ожидает Windows-проверки на копии пользовательской базы.  
**Текущая ветка:** feature/character-core.

## 1. Зачем нужен отдельный редактор

Personal Experience Memory уже записывает reviewed events и curated memories и использует их при сборке контекста. Отдельный просмотрщик умеет показывать записи, статусы, provenance, source events и status history, но открывает базу только для чтения.

Следующий этап — дать пользователю возможность исправлять ошибки памяти без прямого редактирования SQLite и без потери истории происхождения.

## 2. Что считается воспоминанием

Запись personal_memories включает:
- неизменяемый memory_id;
- memory_type, title, summary, content;
- source type/ref;
- confidence и significance;
- status;
- occurred_at и recorded_at;
- tags и metadata;
- связи с entities и исходными experience events.

experience_events и source links — доказательная основа. Редактор первой версии не меняет и не удаляет их.

## 3. Возможности первого редактора

### Исправление содержания

Разрешено редактировать:
- title;
- summary;
- content;
- tags.

Не разрешено в первом срезе:
- менять memory ID, тип источника, source_ref, occurred_at/recorded_at;
- менять confidence/significance как будто это вывод reviewer;
- менять entity/source-event links;
- редактировать исходный experience event или raw transcript;
- менять Seed Identity / stable Character Core.

Каждая правка требует непустую причину и атомарно сохраняет:
1. snapshot значения до правки;
2. новые значения;
3. время и источник действия (manual);
4. reason/change note.

Если сохранение аудита не удалось, сама правка также откатывается.

### Управление статусом

Первый UI должен позволять:
- **Подтвердить / активировать** — перевести проверенное воспоминание в active;
- **Оспорить** — перевести в contested, чтобы его не использовал обычный retrieval;
- **Отозвать** — перевести в retracted, сохранив запись и её provenance;
- **Вернуть в работу** — переводить обратно только с явным выбором статуса и причиной.

Каждое изменение статуса использует существующий memory_status_history. Системные и ручные действия различаются по reason/source conventions.

## 4. Ревизии и откат

Новая таблица content revisions хранит append-only снимки. Старые ревизии никогда не перезаписываются.

Откат не удаляет и не редактирует прошлую ревизию: выбранный исторический snapshot применяется как новое текущее содержимое и записывается очередной ревизией с причиной вроде revert_to_revision:<id>.

Перед update хранилище сравнивает фактическое текущее содержимое с версией, на которой основана открытая форма. Если запись изменилась конкурентно, сохранение прекращается с конфликтом; UI перечитывает актуальную запись и предлагает пользователю сверить изменения.

## 5. Индексы и семантический кеш

Обновление title/summary/content/tags обязано:
- обновлять FTS5 индекс в той же транзакции (или гарантированным update trigger);
- удалять embedding vectors, чей text hash больше не соответствует текущему memory text;
- не вызывать NVIDIA endpoint автоматически в момент ручного редактирования;
- оставлять semantic indexing на следующую штатную activation/reindex процедуру, если opt-in включён.

Изменение только статуса не меняет текстовый индекс и embedding content, но retrieval и World State должны немедленно учитывать новый статус.

## 6. Надёжность и границы

- По умолчанию просмотрщик остаётся read-only.
- Запись включается явным действием пользователя; база должна быть доступна на запись.
- Все изменения выполняются транзакционно.
- Физическое DELETE из personal_memories не предоставляется.
- Исходные experience events не редактируются.
- Duplicate merge, массовые операции и ручная правка entity/relationship graphs не входят в первый срез.
- Ошибка отдельной операции не должна ломать просмотр/обычный GUI V.
- Рекомендуется тестировать изменения на копии базы до пользовательского Windows live-test.

## 7. План реализации и тестирования

1. Схема content revision history и migration для старых SQLite файлов.
2. Store API для edit/revert с optimistic concurrency и атомарным аудитом.
3. Корректная синхронизация FTS и invalidation embedding vectors.
4. Runtime wrappers без открытия БД на read-only startup path.
5. Viewer edit dialogs, status controls и revision history pane.
6. Unit tests на временных SQLite: migration, successful update, no-op, invalid input, rollback, concurrent conflict, audit write failure, FTS refresh, embedding invalidation, status changes, revert.
7. Windows UI test на резервной копии реальной базы.

См. также [MEMORY_DESIGN.md](MEMORY_DESIGN.md) и [ROADMAP.md](ROADMAP.md).


## 8. Реализованная первая версия (коммиты 6524103, 85edd16 и ae28d38)

- Таблица memory_content_revisions ведёт исходный снимок и последующие content revisions. Существующие записи получают baseline snapshot при миграции; повторное открытие не создаёт дубликаты baseline.
- Ревизии защищены SQLite triggers от UPDATE и DELETE.
- PersonalMemoryStore.update_memory_content() изменяет только title, summary, content и tags; в той же транзакции добавляет запись истории и удаляет vectors для этой memory.
- FTS5 update trigger синхронизирует поисковый индекс при изменении текстовых полей.
- expected_current обеспечивает optimistic concurrency и возвращает MemoryRevisionConflict при устаревшей форме.
- PersonalMemoryStore.revert_memory_revision() сохраняет выбранную старую версию новой revision; прошлые ревизии не трогает.
- Memory Viewer стартует read-only. Кнопка «Включить редактирование» показывает предупреждение и просит подтверждение; после этого доступны правка содержимого, изменение статуса с обязательной причиной, просмотр истории и откат с обязательной причиной.
- Изменение статуса проходит через существующую memory_status_history. Статусы и содержимое аудируются раздельно.
- Автоматическое удаление memories, правка исходных events, relationship profiles, entity links и merge дубликатов не добавлялись.

**Автоматическая проверка:** commit 85edd16 запускал Personal experience memory tests и Session Memory Core; оба workflow завершились success на Ubuntu/Python 3.11. Последующий commit ae28d38 повторно выполнил personal-memory workflow: unit tests прошли, а шаг Compile memory modules and memory viewer проверил синтаксис memory_viewer.py и нового тестового модуля. Windows UI, file locking с работающим V, реальная пользовательская база и удобство Tkinter UI не подтверждены CI.


## 9. Явные связи между воспоминаниями

Первый срез memory lifecycle добавляет directed relations:
- `supports` — одна запись подтверждает другую; статусы не меняются;
- `contradicts` — записи конфликтуют; обе автоматически переводятся в `contested`, чтобы не подавать каждую как бесспорную;
- `superseded_by` — исходная/старая запись заменена выбранной новой; исходная получает `superseded`, новая не активируется автоматически;
- `duplicate_of` — исходная запись вручную помечена дубликатом целевой; исходная получает `superseded`, но обе записи и их evidence остаются в БД.

Каждая связь хранит направление, тип, источник, причину, время и статус. История active/retracted является append-only. Снять связь можно только с причиной; отзыв связи не возвращает автоматически статусы воспоминаний — это отдельное решение пользователя.

В Memory Viewer связи видны в read-only режиме, а создавать/отзывать их можно только после явного включения режима редактирования. В контекст V передаются только действующие связи вместе с причиной. Автоматического NLP/LLM-обнаружения конфликта, авто-merge и выбора истинной версии пока нет.

**Автоматическая проверка:** commit `79602be4f24b0912c301262c990089b15755421d`; Personal Experience и Session Memory Core workflows завершились success. В каждом выполнено 237 Python unit tests; personal-memory workflow также проверил синтаксис Memory Viewer и Minecraft journal tests. Windows GUI ещё не проверялся.
