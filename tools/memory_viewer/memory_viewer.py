#!/usr/bin/env python3
"""Desktop viewer/editor for V's personal_experience.sqlite3 database.

The default mode is strictly read-only. Writing is available only after the
user explicitly enables edit mode and confirms the selected database.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any
from urllib.parse import quote


TYPE_LABELS = {
    "episode": "Эпизод",
    "knowledge": "Знание",
    "skill": "Навык",
    "preference": "Предпочтение",
    "relationship": "Отношение",
    "task": "Задача",
    "observation": "Наблюдение",
    "reflection": "Размышление",
}
STATUS_LABELS = {
    "tentative": "Предварительное",
    "active": "Активное",
    "contested": "Спорное",
    "superseded": "Устаревшее",
    "retracted": "Отозванное",
}
SOURCE_LABELS = {
    "user_report": "Сообщение пользователя",
    "assistant_action": "Действие V",
    "environment_observation": "Наблюдение среды",
    "tool_result": "Результат инструмента",
    "model_inference": "Вывод модели",
    "manual": "Ручная запись",
}
RELATION_LABELS = {
    "supports": "Подтверждает",
    "contradicts": "Противоречит",
    "superseded_by": "Заменено записью",
    "duplicate_of": "Дубликат записи",
}


def project_root() -> Path:
    """The viewer lives in <project>/tools/memory_viewer/."""
    return Path(__file__).resolve().parents[2]


def default_database_path() -> Path:
    return project_root() / "personal_experience.sqlite3"


def json_pretty(value: Any) -> str:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            return value
    try:
        return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


class MemoryViewer:
    def __init__(self, root: tk.Tk, database_path: Path | None = None) -> None:
        self.root = root
        self.connection: sqlite3.Connection | None = None
        self.store: Any = None
        self._revision_conflict_type: type[Exception] = RuntimeError
        self.database_path: Path | None = None
        self.all_memories: list[dict[str, Any]] = []
        self.visible_memories: list[dict[str, Any]] = []
        self._selected_memory_id: str | None = None

        self.root.title("V — просмотр долговременной памяти")
        self.root.geometry("1280x800")
        self.root.minsize(980, 620)
        self._configure_style()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        if database_path is not None:
            self.open_database(database_path, show_error=True)
        else:
            self._set_empty_state()

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Treeview", rowheight=27, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))
        style.configure("TButton", padding=(8, 5))
        style.configure("Header.TLabel", font=("Segoe UI", 13, "bold"))
        style.configure("Muted.TLabel", foreground="#666666")
        style.configure("Stat.TLabel", font=("Segoe UI", 9))

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(header, text="Долговременная память V", style="Header.TLabel").pack(
            side="left"
        )
        self.readonly_badge = ttk.Label(header, text="ТОЛЬКО ЧТЕНИЕ", style="Muted.TLabel")
        self.readonly_badge.pack(side="right")

        db_bar = ttk.Frame(outer)
        db_bar.pack(fill="x", pady=(0, 8))
        self.db_label_var = tk.StringVar(value="База данных не открыта")
        ttk.Label(db_bar, textvariable=self.db_label_var).pack(
            side="left", fill="x", expand=True
        )
        ttk.Button(db_bar, text="Открыть базу…", command=self.choose_database).pack(
            side="right"
        )
        self.edit_toggle_button = ttk.Button(
            db_bar, text="Включить редактирование",
            command=self.toggle_edit_mode, state="disabled",
        )
        self.edit_toggle_button.pack(side="right", padx=(0, 8))

        self.edit_controls = ttk.Frame(outer)
        self.edit_button = ttk.Button(
            self.edit_controls, text="ИСПРАВИТЬ ЗАПИСЬ",
            command=self.edit_selected_memory, state="disabled",
        )
        self.edit_button.pack(side="left")
        self.status_button = ttk.Button(
            self.edit_controls, text="ИЗМЕНИТЬ СТАТУС",
            command=self.change_selected_status, state="disabled",
        )
        self.status_button.pack(side="left", padx=(8, 0))
        self.history_button = ttk.Button(
            self.edit_controls, text="ВЕРСИИ / ОТКАТ",
            command=self.show_content_history, state="disabled",
        )
        self.history_button.pack(side="left", padx=(8, 0))
        self.relations_button = ttk.Button(
            self.edit_controls, text="СВЯЗИ",
            command=self.show_memory_relations, state="disabled",
        )
        self.relations_button.pack(side="left", padx=(8, 0))
        self.link_button = ttk.Button(
            self.edit_controls, text="СВЯЗАТЬ ВОСПОМИНАНИЯ",
            command=self.link_selected_memory, state="disabled",
        )
        self.link_button.pack(side="left", padx=(8, 0))
        self.edit_controls.pack(fill="x", pady=(0, 8))

        filters = ttk.Frame(outer)
        filters.pack(fill="x", pady=(0, 8))
        ttk.Label(filters, text="Поиск:").pack(side="left")
        self.search_var = tk.StringVar()
        search = ttk.Entry(filters, textvariable=self.search_var, width=34)
        search.pack(side="left", padx=(6, 12))
        self.search_var.trace_add("write", lambda *_: self.apply_filters())

        ttk.Label(filters, text="Тип:").pack(side="left")
        self.type_var = tk.StringVar(value="Все типы")
        self.type_combo = ttk.Combobox(
            filters,
            textvariable=self.type_var,
            state="readonly",
            width=17,
            values=["Все типы"] + list(TYPE_LABELS.values()),
        )
        self.type_combo.pack(side="left", padx=(6, 12))
        self.type_combo.bind("<<ComboboxSelected>>", lambda _event: self.apply_filters())

        ttk.Label(filters, text="Статус:").pack(side="left")
        self.status_var = tk.StringVar(value="Все статусы")
        self.status_combo = ttk.Combobox(
            filters,
            textvariable=self.status_var,
            state="readonly",
            width=19,
            values=["Все статусы"] + list(STATUS_LABELS.values()),
        )
        self.status_combo.pack(side="left", padx=(6, 12))
        self.status_combo.bind("<<ComboboxSelected>>", lambda _event: self.apply_filters())

        ttk.Button(filters, text="Обновить", command=self.refresh).pack(side="right")

        self.stats_var = tk.StringVar(value="Воспоминаний: 0")
        ttk.Label(outer, textvariable=self.stats_var, style="Stat.TLabel").pack(
            anchor="w", pady=(0, 8)
        )

        panes = ttk.Panedwindow(outer, orient="horizontal")
        panes.pack(fill="both", expand=True)

        list_frame = ttk.Frame(panes, padding=(0, 0, 8, 0))
        detail_frame = ttk.Frame(panes, padding=(8, 0, 0, 0))
        panes.add(list_frame, weight=3)
        panes.add(detail_frame, weight=4)

        columns = ("type", "status", "confidence", "significance", "recorded")
        self.tree = ttk.Treeview(
            list_frame,
            columns=columns,
            show="tree headings",
            selectmode="browse",
        )
        self.tree.heading("#0", text="Воспоминание")
        self.tree.column("#0", width=290, minwidth=160, stretch=True)
        headings = {
            "type": ("Тип", 100),
            "status": ("Статус", 125),
            "confidence": ("Уверенность", 85),
            "significance": ("Значимость", 85),
            "recorded": ("Записано", 145),
        }
        for key, (label, width) in headings.items():
            self.tree.heading(key, text=label)
            self.tree.column(key, width=width, minwidth=65, stretch=(key == "recorded"))
        self.tree.tag_configure("active", foreground="#176b3a")
        self.tree.tag_configure("contested", foreground="#986100")
        self.tree.tag_configure("retracted", foreground="#888888")
        self.tree.tag_configure("superseded", foreground="#777777")
        self.tree.tag_configure("tentative", foreground="#245a91")

        tree_scroll = ttk.Scrollbar(list_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        tree_scroll.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self.on_select)

        ttk.Label(detail_frame, text="Содержимое записи", style="Header.TLabel").pack(
            anchor="w", pady=(0, 6)
        )
        self.details = tk.Text(
            detail_frame,
            wrap="word",
            font=("Segoe UI", 10),
            padx=10,
            pady=9,
            relief="solid",
            borderwidth=1,
            state="disabled",
        )
        detail_scroll = ttk.Scrollbar(
            detail_frame, orient="vertical", command=self.details.yview
        )
        self.details.configure(yscrollcommand=detail_scroll.set)
        self.details.pack(side="left", fill="both", expand=True)
        detail_scroll.pack(side="right", fill="y")
        self.details.tag_configure("title", font=("Segoe UI", 13, "bold"))
        self.details.tag_configure("section", font=("Segoe UI", 10, "bold"), spacing1=10)
        self.details.tag_configure("muted", foreground="#666666")

        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(8, 0))
        self.status_var_bar = tk.StringVar(
            value="База открывается строго в режиме чтения. Данные не изменяются."
        )
        ttk.Label(footer, textvariable=self.status_var_bar, style="Muted.TLabel").pack(
            side="left"
        )

    def _set_empty_state(self, message: str = "Откройте personal_experience.sqlite3.") -> None:
        self._set_details(message)
        self.stats_var.set("Воспоминаний: 0")
        self.status_var_bar.set("База не открыта.")

    def _set_details(self, text: str) -> None:
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", text)
        self.details.configure(state="disabled")

    def choose_database(self) -> None:
        selected = filedialog.askopenfilename(
            parent=self.root,
            title="Выберите базу долговременной памяти V",
            initialdir=str(self.database_path.parent if self.database_path else project_root()),
            filetypes=[
                ("SQLite database", "*.sqlite3 *.sqlite *.db"),
                ("All files", "*.*"),
            ],
        )
        if selected:
            self.open_database(Path(selected), show_error=True)

    def open_database(self, path: Path, *, show_error: bool) -> None:
        candidate = Path(path).expanduser().resolve()
        if not candidate.is_file():
            self._set_empty_state(
                f"Файл не найден:\n{candidate}\n\n"
                "Проверьте путь или нажмите «Открыть базу…»."
            )
            self.db_label_var.set(f"База не найдена: {candidate}")
            if show_error:
                messagebox.showwarning(
                    "База не найдена",
                    f"Не удалось найти файл:\n{candidate}",
                    parent=self.root,
                )
            return

        new_connection: sqlite3.Connection | None = None
        try:
            # mode=ro prevents creation and all database writes. Do not use
            # PersonalMemoryStore here: its constructor may initialise schema.
            uri = candidate.as_uri() + "?mode=ro"
            new_connection = sqlite3.connect(
                uri,
                uri=True,
                timeout=4.0,
                check_same_thread=False,
            )
            new_connection.row_factory = sqlite3.Row
            new_connection.execute("PRAGMA query_only=ON")
            new_connection.execute("PRAGMA busy_timeout=4000")
            exists = new_connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='personal_memories'"
            ).fetchone()
            if exists is None:
                raise ValueError("В выбранной базе нет таблицы personal_memories.")
            new_connection.execute("SELECT memory_id FROM personal_memories LIMIT 1").fetchone()
        except Exception as error:
            if new_connection is not None:
                new_connection.close()
            self._set_empty_state(f"Не удалось открыть базу:\n{error}")
            if show_error:
                messagebox.showerror(
                    "Ошибка открытия базы",
                    f"Файл не удалось прочитать:\n{error}",
                    parent=self.root,
                )
            return

        self._disable_edit_mode(silent=True)
        if self.connection is not None:
            self.connection.close()
        self.connection = new_connection
        self.database_path = candidate
        self.db_label_var.set(str(candidate))
        self.edit_toggle_button.configure(state="normal")
        relation_table = self.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_relations'"
        ).fetchone()
        self.relations_button.configure(state="normal" if relation_table is not None else "disabled")
        self.status_var_bar.set("База открыта в режиме чтения. Запись отключена.")
        self.refresh()

    def refresh(self) -> None:
        if self.connection is None:
            return
        try:
            rows = self.connection.execute(
                """
                SELECT memory_id, memory_type, title, summary, content, source_type,
                       source_ref, confidence, significance, status, occurred_at,
                       recorded_at, tags_json, metadata_json
                FROM personal_memories
                ORDER BY recorded_at DESC, occurred_at DESC
                """
            ).fetchall()
            self.all_memories = [dict(row) for row in rows]
            counts = self.connection.execute(
                "SELECT status, COUNT(*) AS count FROM personal_memories GROUP BY status"
            ).fetchall()
            status_counts = {
                STATUS_LABELS.get(str(row["status"]), str(row["status"])): int(row["count"])
                for row in counts
            }
            order = ["Активное", "Предварительное", "Спорное", "Устаревшее", "Отозванное"]
            summary = [f"Всего: {len(self.all_memories)}"]
            summary.extend(
                f"{label.lower()}: {status_counts.get(label, 0)}" for label in order
                if status_counts.get(label, 0)
            )
            self.stats_var.set("   |   ".join(summary))
            self.apply_filters()
        except sqlite3.Error as error:
            self.status_var_bar.set(f"Ошибка чтения базы: {error}")
            messagebox.showerror("Ошибка чтения", str(error), parent=self.root)

    def apply_filters(self) -> None:
        if self.connection is None:
            return
        needle = self.search_var.get().strip().casefold()
        type_label = self.type_var.get()
        status_label = self.status_var.get()
        type_key = next(
            (key for key, value in TYPE_LABELS.items() if value == type_label), None
        )
        status_key = next(
            (key for key, value in STATUS_LABELS.items() if value == status_label), None
        )

        matches = []
        for memory in self.all_memories:
            if type_key and memory["memory_type"] != type_key:
                continue
            if status_key and memory["status"] != status_key:
                continue
            if needle:
                searchable = " ".join(
                    str(memory.get(key) or "")
                    for key in (
                        "title", "summary", "content", "source_type", "source_ref",
                        "tags_json", "metadata_json",
                    )
                ).casefold()
                if needle not in searchable:
                    continue
            matches.append(memory)

        previous = self._selected_memory_id
        self.visible_memories = matches
        for item in self.tree.get_children():
            self.tree.delete(item)

        for memory in matches:
            status = str(memory.get("status") or "")
            self.tree.insert(
                "",
                "end",
                iid=str(memory["memory_id"]),
                text=str(memory.get("title") or "(без названия)"),
                values=(
                    TYPE_LABELS.get(str(memory.get("memory_type")), memory.get("memory_type", "")),
                    STATUS_LABELS.get(status, status),
                    f'{float(memory.get("confidence") or 0):.0%}',
                    f'{float(memory.get("significance") or 0):.0%}',
                    str(memory.get("recorded_at") or "")[:19].replace("T", " "),
                ),
                tags=(status,),
            )

        mode_text = "Режим редактирования включён." if self.store is not None else "База доступна только для чтения."
        self.status_var_bar.set(f"Показано записей: {len(matches)}. {mode_text}")
        if previous and self.tree.exists(previous):
            self.tree.selection_set(previous)
            self.tree.focus(previous)
            selected_memory = next(
                (item for item in matches if str(item["memory_id"]) == previous), None
            )
            if selected_memory is not None:
                self._show_memory(selected_memory)
        elif matches:
            first = str(matches[0]["memory_id"])
            self.tree.selection_set(first)
            self.tree.focus(first)
            self._show_memory(matches[0])
        else:
            self._selected_memory_id = None
            self._set_details("По заданным условиям ничего не найдено.")

    def on_select(self, _event: tk.Event) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        memory_id = selected[0]
        memory = next(
            (item for item in self.visible_memories if str(item["memory_id"]) == memory_id),
            None,
        )
        if memory is not None:
            self._show_memory(memory)

    def _show_memory(self, memory: dict[str, Any]) -> None:
        self._selected_memory_id = str(memory["memory_id"])
        lines: list[tuple[str, str]] = []

        def section(title: str, body: Any) -> None:
            lines.append((title + "\n", "section"))
            text = str(body or "").strip()
            lines.append(((text if text else "—") + "\n\n", ""))

        title = str(memory.get("title") or "(без названия)")
        lines.append((title + "\n\n", "title"))
        memory_type = TYPE_LABELS.get(
            str(memory.get("memory_type")), str(memory.get("memory_type") or "")
        )
        status = STATUS_LABELS.get(
            str(memory.get("status")), str(memory.get("status") or "")
        )
        section(
            "Свойства",
            f"Тип: {memory_type}\n"
            f"Статус: {status}\n"
            f"Уверенность: {float(memory.get('confidence') or 0):.0%}\n"
            f"Значимость: {float(memory.get('significance') or 0):.0%}\n"
            f"Произошло: {memory.get('occurred_at') or '—'}\n"
            f"Записано: {memory.get('recorded_at') or '—'}\n"
            f"Источник: {SOURCE_LABELS.get(str(memory.get('source_type')), memory.get('source_type', '—'))}\n"
            f"Ссылка источника: {memory.get('source_ref') or '—'}\n"
            f"ID: {memory.get('memory_id')}",
        )
        section("Краткое описание", memory.get("summary"))
        section("Полное содержимое", memory.get("content"))

        try:
            tags = json.loads(memory.get("tags_json") or "[]")
        except (TypeError, ValueError, json.JSONDecodeError):
            tags = []
        section("Теги", ", ".join(str(tag) for tag in tags) if tags else "—")

        if self.connection is not None:
            self._append_related_data(lines, str(memory["memory_id"]))
            self._append_content_revisions(lines, str(memory["memory_id"]))
            self._append_memory_relations(lines, str(memory["memory_id"]))

        try:
            metadata = json.loads(memory.get("metadata_json") or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            metadata = memory.get("metadata_json") or "{}"
        section("Метаданные", json_pretty(metadata))

        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        for text, tag in lines:
            self.details.insert("end", text, tag)
        self.details.configure(state="disabled")

    def _append_related_data(self, lines: list[tuple[str, str]], memory_id: str) -> None:
        assert self.connection is not None

        def section(title: str, body: str) -> None:
            lines.append((title + "\n", "section"))
            lines.append(((body.strip() if body.strip() else "—") + "\n\n", ""))

        entity_rows = self.connection.execute(
            """
            SELECT e.entity_id, e.entity_type, e.canonical_name, me.role
            FROM memory_entities me
            JOIN entities e ON e.entity_id = me.entity_id
            WHERE me.memory_id = ?
            ORDER BY e.canonical_name COLLATE NOCASE
            """,
            (memory_id,),
        ).fetchall()
        entity_text = []
        for entity in entity_rows:
            aliases = self.connection.execute(
                """
                SELECT alias, namespace FROM entity_aliases
                WHERE entity_id = ? ORDER BY alias COLLATE NOCASE
                """,
                (entity["entity_id"],),
            ).fetchall()
            alias_text = ", ".join(
                f'{row["alias"]} [{row["namespace"]}]' if row["namespace"] else row["alias"]
                for row in aliases
            )
            entity_text.append(
                f'{entity["canonical_name"]} ({entity["entity_type"]}; роль: {entity["role"]})'
                + (f"\n  Псевдонимы: {alias_text}" if alias_text else "")
            )
        section("Связанные сущности", "\n".join(entity_text))

        event_rows = self.connection.execute(
            """
            SELECT ev.event_id, ev.event_type, ev.summary, ev.details_json,
                   ev.source_type, ev.source_ref, ev.confidence,
                   ev.observed_at, ev.recorded_at, mse.role
            FROM memory_source_events mse
            JOIN experience_events ev ON ev.event_id = mse.event_id
            WHERE mse.memory_id = ?
            ORDER BY ev.observed_at, ev.recorded_at
            """,
            (memory_id,),
        ).fetchall()
        event_parts = []
        for event in event_rows:
            try:
                details = json_pretty(event["details_json"])
            except Exception:
                details = str(event["details_json"] or "")
            event_parts.append(
                f'Событие: {event["event_type"]}\n'
                f'Роль источника: {event["role"]}\n'
                f'Описание: {event["summary"]}\n'
                f'Источник: {SOURCE_LABELS.get(str(event["source_type"]), event["source_type"])}'
                f' | {event["source_ref"] or "—"}\n'
                f'Уверенность: {float(event["confidence"] or 0):.0%}\n'
                f'Время события: {event["observed_at"] or "—"}\n'
                f'Записано: {event["recorded_at"] or "—"}\n'
                f'ID: {event["event_id"]}\n'
                f'Детали: {details}'
            )
        section("Исходные события", "\n\n".join(event_parts))

        history_rows = self.connection.execute(
            """
            SELECT old_status, new_status, reason, changed_at
            FROM memory_status_history
            WHERE memory_id = ?
            ORDER BY history_id
            """,
            (memory_id,),
        ).fetchall()
        history = []
        for row in history_rows:
            old_status = STATUS_LABELS.get(str(row["old_status"]), row["old_status"] or "—")
            new_status = STATUS_LABELS.get(str(row["new_status"]), row["new_status"])
            history.append(
                f'{row["changed_at"]}: {old_status} → {new_status}'
                + (f'\n  Причина: {row["reason"]}' if row["reason"] else "")
            )
        section("История статуса", "\n".join(history))

    def _selected_memory(self) -> dict[str, Any] | None:
        selected = self.tree.selection()
        if not selected:
            return None
        memory_id = selected[0]
        return next(
            (item for item in self.visible_memories if str(item["memory_id"]) == memory_id),
            None,
        )

    @staticmethod
    def _content_snapshot(memory: dict[str, Any]) -> dict[str, Any]:
        try:
            tags = json.loads(memory.get("tags_json") or "[]")
        except (TypeError, ValueError, json.JSONDecodeError):
            tags = []
        return {
            "title": str(memory.get("title") or ""),
            "summary": str(memory.get("summary") or ""),
            "content": str(memory.get("content") or ""),
            "tags": tags if isinstance(tags, list) else [],
        }

    def toggle_edit_mode(self) -> None:
        if self.store is not None:
            self._disable_edit_mode(silent=False)
            self.refresh()
            return
        self._enable_edit_mode()

    def _enable_edit_mode(self) -> None:
        if self.database_path is None:
            messagebox.showwarning("Нет базы", "Сначала откройте базу памяти.", parent=self.root)
            return
        confirmed = messagebox.askyesno(
            "Включить редактирование",
            "Будет открыт доступ на запись к выбранной SQLite-базе. "
            "Перед продолжением рекомендуется закрыть V и сделать резервную копию.\n\n"
            "Исходные события и связи не редактируются; изменения воспоминаний будут "
            "сохраняться в истории версий. Включить редактирование?",
            parent=self.root,
        )
        if not confirmed:
            return
        try:
            root_path = str(project_root())
            if root_path not in sys.path:
                sys.path.insert(0, root_path)
            from personal_memory_store import MemoryRevisionConflict, PersonalMemoryStore

            self.store = PersonalMemoryStore(self.database_path, timeout=8.0)
            self._revision_conflict_type = MemoryRevisionConflict
        except Exception as error:
            self.store = None
            messagebox.showerror(
                "Не удалось включить редактирование",
                f"База осталась в режиме чтения.\n\n{error}",
                parent=self.root,
            )
            return

        self.readonly_badge.configure(text="РЕДАКТИРОВАНИЕ ВКЛЮЧЕНО")
        self.edit_toggle_button.configure(text="Выключить редактирование")
        for button in (
            self.edit_button, self.status_button, self.history_button, self.link_button
        ):
            button.configure(state="normal")
        self.relations_button.configure(state="normal")
        self.status_var_bar.set(
            "Режим редактирования включён. Все текстовые изменения будут версионироваться."
        )
        self.refresh()

    def _disable_edit_mode(self, *, silent: bool) -> None:
        if self.store is not None:
            try:
                self.store.close()
            except Exception:
                pass
            self.store = None
        self._revision_conflict_type = RuntimeError
        if hasattr(self, "readonly_badge"):
            self.readonly_badge.configure(text="ТОЛЬКО ЧТЕНИЕ")
        if hasattr(self, "edit_toggle_button"):
            self.edit_toggle_button.configure(text="Включить редактирование")
            self.edit_toggle_button.configure(
                state="normal" if self.connection is not None else "disabled"
            )
        for name in ("edit_button", "status_button", "history_button", "link_button"):
            button = getattr(self, name, None)
            if button is not None:
                button.configure(state="disabled")
        if not silent and hasattr(self, "status_var_bar"):
            self.status_var_bar.set("Режим редактирования выключен.")

    def edit_selected_memory(self) -> None:
        if self.store is None:
            return
        memory = self._selected_memory()
        if memory is None:
            messagebox.showinfo("Нет выбора", "Выберите воспоминание в списке.", parent=self.root)
            return
        expected = self._content_snapshot(memory)

        window = tk.Toplevel(self.root)
        window.title("Исправить воспоминание")
        window.geometry("760x700")
        window.minsize(620, 560)
        window.transient(self.root)
        frame = ttk.Frame(window, padding=12)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Заголовок").pack(anchor="w")
        title_var = tk.StringVar(value=expected["title"])
        ttk.Entry(frame, textvariable=title_var).pack(fill="x", pady=(3, 10))

        ttk.Label(frame, text="Краткое описание").pack(anchor="w")
        summary_text = tk.Text(frame, height=4, wrap="word")
        summary_text.pack(fill="x", pady=(3, 10))
        summary_text.insert("1.0", expected["summary"])

        ttk.Label(frame, text="Полное содержимое").pack(anchor="w")
        content_text = tk.Text(frame, height=13, wrap="word")
        content_text.pack(fill="both", expand=True, pady=(3, 10))
        content_text.insert("1.0", expected["content"])

        ttk.Label(frame, text="Теги через запятую").pack(anchor="w")
        tags_var = tk.StringVar(value=", ".join(str(tag) for tag in expected["tags"]))
        ttk.Entry(frame, textvariable=tags_var).pack(fill="x", pady=(3, 10))

        ttk.Label(frame, text="Причина изменения (обязательно)").pack(anchor="w")
        reason_var = tk.StringVar()
        ttk.Entry(frame, textvariable=reason_var).pack(fill="x", pady=(3, 10))

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x")

        def save() -> None:
            if self.store is None:
                messagebox.showwarning("Режим выключен", "Редактирование больше не активно.", parent=window)
                return
            try:
                result = self.store.update_memory_content(
                    str(memory["memory_id"]),
                    title=title_var.get(),
                    summary=summary_text.get("1.0", "end-1c"),
                    content=content_text.get("1.0", "end-1c"),
                    tags=[part.strip() for part in tags_var.get().split(",") if part.strip()],
                    reason=reason_var.get(),
                    expected_current=expected,
                )
            except self._revision_conflict_type as error:
                messagebox.showwarning(
                    "Запись изменилась",
                    f"{error}\n\nЗакройте это окно, обновите список и откройте запись заново.",
                    parent=window,
                )
                return
            except Exception as error:
                messagebox.showerror("Ошибка сохранения", str(error), parent=window)
                return
            if result is None:
                messagebox.showerror("Запись не найдена", "Воспоминание больше не существует.", parent=window)
                return
            window.destroy()
            self.refresh()
            self.status_var_bar.set("Изменение сохранено в истории версий.")

        ttk.Button(buttons, text="Сохранить версию", command=save).pack(side="right")
        ttk.Button(buttons, text="Отмена", command=window.destroy).pack(side="right", padx=(0, 8))
        window.grab_set()

    def change_selected_status(self) -> None:
        if self.store is None:
            return
        memory = self._selected_memory()
        if memory is None:
            messagebox.showinfo("Нет выбора", "Выберите воспоминание в списке.", parent=self.root)
            return

        window = tk.Toplevel(self.root)
        window.title("Изменить статус воспоминания")
        window.geometry("480x250")
        window.transient(self.root)
        frame = ttk.Frame(window, padding=14)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text=f"Текущий статус: {STATUS_LABELS.get(memory['status'], memory['status'])}").pack(anchor="w")
        ttk.Label(frame, text="Новый статус").pack(anchor="w", pady=(12, 0))
        status_var = tk.StringVar(
            value=STATUS_LABELS.get(str(memory["status"]), str(memory["status"]))
        )
        ttk.Combobox(
            frame, textvariable=status_var, state="readonly",
            values=list(STATUS_LABELS.values()),
        ).pack(fill="x", pady=(3, 10))
        ttk.Label(frame, text="Причина изменения (обязательно)").pack(anchor="w")
        reason_var = tk.StringVar()
        ttk.Entry(frame, textvariable=reason_var).pack(fill="x", pady=(3, 12))

        def save_status() -> None:
            if self.store is None:
                return
            if not reason_var.get().strip():
                messagebox.showwarning("Нужна причина", "Укажите причину изменения статуса.", parent=window)
                return
            try:
                status_key = next(
                    (key for key, label in STATUS_LABELS.items() if label == status_var.get()),
                    None,
                )
                if status_key is None:
                    raise ValueError("Выбран неизвестный статус.")
                ok = self.store.set_memory_status(
                    str(memory["memory_id"]), status_key, reason=reason_var.get()
                )
            except Exception as error:
                messagebox.showerror("Ошибка статуса", str(error), parent=window)
                return
            if not ok:
                messagebox.showerror("Запись не найдена", "Воспоминание не найдено.", parent=window)
                return
            window.destroy()
            self.refresh()
            self.status_var_bar.set("Статус изменён; причина добавлена в историю статусов.")

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Сохранить статус", command=save_status).pack(side="right")
        ttk.Button(buttons, text="Отмена", command=window.destroy).pack(side="right", padx=(0, 8))
        window.grab_set()

    def show_content_history(self) -> None:
        if self.store is None:
            return
        memory = self._selected_memory()
        if memory is None:
            messagebox.showinfo("Нет выбора", "Выберите воспоминание в списке.", parent=self.root)
            return
        memory_id = str(memory["memory_id"])
        revisions = self.store.get_memory_content_history(memory_id)

        window = tk.Toplevel(self.root)
        window.title("История версий — " + str(memory.get("title") or memory_id))
        window.geometry("1050x650")
        window.minsize(820, 520)
        window.transient(self.root)
        frame = ttk.Frame(window, padding=10)
        frame.pack(fill="both", expand=True)

        columns = ("kind", "source", "date", "reason")
        tree = ttk.Treeview(frame, columns=columns, show="headings", selectmode="browse", height=10)
        for key, label, width in (
            ("kind", "Операция", 100), ("source", "Источник", 90),
            ("date", "Время", 160), ("reason", "Причина", 520),
        ):
            tree.heading(key, text=label)
            tree.column(key, width=width, minwidth=70, stretch=(key == "reason"))
        tree.pack(fill="x", expand=False)

        preview = tk.Text(frame, height=13, wrap="word", state="disabled")
        preview.pack(fill="both", expand=True, pady=(8, 8))
        by_id = {int(item["revision_id"]): item for item in revisions}

        def show_revision(_event=None) -> None:
            picked = tree.selection()
            if not picked:
                return
            revision = by_id.get(int(picked[0]))
            if revision is None:
                return
            new_values = revision.get("new_values") or {}
            old_values = revision.get("old_values") or {}
            preview.configure(state="normal")
            preview.delete("1.0", "end")
            preview.insert(
                "end",
                f"Версия #{revision['revision_id']} | {revision['revision_type']} | "
                f"{revision['changed_at']}\nИсточник: {revision['source']}\n"
                f"Причина: {revision['reason']}\n\n"
                f"ЗНАЧЕНИЯ ДО:\n{json_pretty(old_values)}\n\n"
                f"ЗНАЧЕНИЯ ПОСЛЕ:\n{json_pretty(new_values)}",
            )
            preview.configure(state="disabled")

        tree.bind("<<TreeviewSelect>>", show_revision)
        for revision in revisions:
            tree.insert(
                "", "end", iid=str(revision["revision_id"]),
                values=(
                    revision["revision_type"], revision["source"],
                    str(revision["changed_at"])[:19].replace("T", " "),
                    revision["reason"],
                ),
            )
        if revisions:
            tree.selection_set(str(revisions[-1]["revision_id"]))
            tree.focus(str(revisions[-1]["revision_id"]))
            show_revision()

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x")

        def revert_selected() -> None:
            if self.store is None:
                return
            picked = tree.selection()
            if not picked:
                return
            revision_id = int(picked[0])
            reason = simpledialog.askstring(
                "Причина отката",
                "Почему нужно вернуть выбранную версию?",
                parent=window,
            )
            if reason is None:
                return
            if not reason.strip():
                messagebox.showwarning("Нужна причина", "Укажите причину отката.", parent=window)
                return
            current = self._selected_memory()
            expected = self._content_snapshot(current) if current is not None else None
            try:
                result = self.store.revert_memory_revision(
                    memory_id, revision_id, reason=reason, expected_current=expected
                )
            except self._revision_conflict_type as error:
                messagebox.showwarning(
                    "Запись изменилась",
                    f"{error}\n\nЗакройте историю, обновите список и повторите откат.",
                    parent=window,
                )
                return
            except Exception as error:
                messagebox.showerror("Ошибка отката", str(error), parent=window)
                return
            if result is None:
                messagebox.showerror("Запись не найдена", "Воспоминание больше не существует.", parent=window)
                return
            window.destroy()
            self.refresh()
            self.status_var_bar.set("Предыдущая версия восстановлена новой записью в истории.")

        ttk.Button(buttons, text="Откатить к выбранной версии", command=revert_selected).pack(side="right")
        ttk.Button(buttons, text="Закрыть", command=window.destroy).pack(side="right", padx=(0, 8))
        window.grab_set()

    def link_selected_memory(self) -> None:
        if self.store is None:
            return
        memory = self._selected_memory()
        if memory is None:
            messagebox.showinfo("Нет выбора", "Выберите воспоминание в списке.", parent=self.root)
            return
        source_id = str(memory["memory_id"])
        candidates = [
            item for item in self.all_memories
            if str(item["memory_id"]) != source_id
        ]
        if not candidates:
            messagebox.showinfo("Нет второй записи", "В базе пока нет другого воспоминания.", parent=self.root)
            return

        window = tk.Toplevel(self.root)
        window.title("Связать воспоминания")
        window.geometry("760x620")
        window.minsize(620, 480)
        window.transient(self.root)
        frame = ttk.Frame(window, padding=12)
        frame.pack(fill="both", expand=True)

        ttk.Label(
            frame, text=f"Исходная запись: {memory.get('title') or source_id}"
        ).pack(anchor="w", pady=(0, 8))
        ttk.Label(frame, text="Найти второе воспоминание").pack(anchor="w")
        search_var = tk.StringVar()
        ttk.Entry(frame, textvariable=search_var).pack(fill="x", pady=(3, 8))

        tree = ttk.Treeview(
            frame, columns=("type", "status", "confidence"),
            show="tree headings", selectmode="browse", height=12,
        )
        tree.heading("#0", text="Воспоминание")
        tree.heading("type", text="Тип")
        tree.heading("status", text="Статус")
        tree.heading("confidence", text="Уверенность")
        tree.column("#0", width=350, minwidth=180, stretch=True)
        tree.column("type", width=110, minwidth=75)
        tree.column("status", width=120, minwidth=85)
        tree.column("confidence", width=90, minwidth=65)
        tree.pack(fill="both", expand=True, pady=(0, 10))

        def fill_candidates(*_args) -> None:
            needle = search_var.get().strip().casefold()
            for item_id in tree.get_children():
                tree.delete(item_id)
            filtered = [
                candidate for candidate in candidates
                if not needle or needle in " ".join(
                    str(candidate.get(key) or "")
                    for key in ("title", "summary", "content", "tags_json")
                ).casefold()
            ]
            for candidate in filtered:
                status = str(candidate.get("status") or "")
                tree.insert(
                    "", "end", iid=str(candidate["memory_id"]),
                    text=str(candidate.get("title") or "(без названия)"),
                    values=(
                        TYPE_LABELS.get(str(candidate.get("memory_type")), candidate.get("memory_type", "")),
                        STATUS_LABELS.get(status, status),
                        f'{float(candidate.get("confidence") or 0):.0%}',
                    ),
                )
        search_var.trace_add("write", fill_candidates)
        fill_candidates()

        ttk.Label(frame, text="Тип связи:").pack(anchor="w")
        relation_var = tk.StringVar(value=RELATION_LABELS["supports"])
        ttk.Combobox(
            frame, textvariable=relation_var, state="readonly",
            values=list(RELATION_LABELS.values()),
        ).pack(fill="x", pady=(3, 6))
        ttk.Label(
            frame,
            text=(
                "«Противоречит» пометит обе записи спорными; "
                "«Заменено» и «Дубликат» пометят исходную запись устаревшей. "
                "Содержимое и источники не удаляются."
            ),
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(0, 8))
        ttk.Label(frame, text="Почему вы связываете эти записи? (обязательно)").pack(anchor="w")
        reason_var = tk.StringVar()
        ttk.Entry(frame, textvariable=reason_var).pack(fill="x", pady=(3, 10))

        def save_relation() -> None:
            if self.store is None:
                return
            selected = tree.selection()
            if not selected:
                messagebox.showwarning("Нет выбора", "Выберите второе воспоминание.", parent=window)
                return
            kind = next(
                (key for key, label in RELATION_LABELS.items() if label == relation_var.get()),
                None,
            )
            if kind is None:
                messagebox.showwarning("Неверная связь", "Выберите тип связи.", parent=window)
                return
            try:
                result = self.store.relate_memories(
                    source_id, selected[0], kind, reason=reason_var.get(), source="manual"
                )
            except Exception as error:
                messagebox.showerror("Не удалось связать записи", str(error), parent=window)
                return
            window.destroy()
            self.refresh()
            self.status_var_bar.set(
                "Связь сохранена. "
                + ("Эта связь уже существовала." if not result.get("created") else "История связи записана.")
            )

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Создать связь", command=save_relation).pack(side="right")
        ttk.Button(buttons, text="Отмена", command=window.destroy).pack(side="right", padx=(0, 8))
        window.grab_set()

    def show_memory_relations(self) -> None:
        memory = self._selected_memory()
        if memory is None or self.connection is None:
            messagebox.showinfo("Нет выбора", "Выберите воспоминание в списке.", parent=self.root)
            return
        memory_id = str(memory["memory_id"])
        try:
            if self.store is not None:
                relations = self.store.list_memory_relations(memory_id)
                relation_history = {
                    int(item["relation_id"]): self.store.get_memory_relation_history(item["relation_id"])
                    for item in relations
                }
            else:
                rows = self.connection.execute(
                    """SELECT r.*, 
                              CASE WHEN r.from_memory_id=? THEN 'outgoing' ELSE 'incoming' END AS direction,
                              CASE WHEN r.from_memory_id=? THEN target.memory_id ELSE source.memory_id END AS related_memory_id,
                              CASE WHEN r.from_memory_id=? THEN target.title ELSE source.title END AS related_title,
                              CASE WHEN r.from_memory_id=? THEN target.status ELSE source.status END AS related_status
                       FROM memory_relations r
                       JOIN personal_memories source ON source.memory_id=r.from_memory_id
                       JOIN personal_memories target ON target.memory_id=r.to_memory_id
                       WHERE r.from_memory_id=? OR r.to_memory_id=?
                       ORDER BY r.created_at,r.relation_id""",
                    (memory_id, memory_id, memory_id, memory_id, memory_id, memory_id),
                ).fetchall()
                relations = [dict(row) for row in rows]
                relation_history = {}
                for relation in relations:
                    history_rows = self.connection.execute(
                        """SELECT old_status,new_status,reason,changed_at
                           FROM memory_relation_history WHERE relation_id=? ORDER BY history_id""",
                        (relation["relation_id"],),
                    ).fetchall()
                    relation_history[int(relation["relation_id"])] = [dict(row) for row in history_rows]
        except sqlite3.Error as error:
            messagebox.showinfo(
                "Связи ещё не поддерживаются этой базой",
                f"Откройте редактирование один раз, чтобы добавить таблицы связей.\n\n{error}",
                parent=self.root,
            )
            return

        window = tk.Toplevel(self.root)
        window.title("Связи воспоминания — " + str(memory.get("title") or memory_id))
        window.geometry("1080x620")
        window.minsize(850, 500)
        window.transient(self.root)
        frame = ttk.Frame(window, padding=10)
        frame.pack(fill="both", expand=True)

        ttk.Label(
            frame,
            text="Направление читается от выбранной записи к связанной. "
                 "Для входящей связи выбрана другая запись, которая ссылается на эту.",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(0, 8))
        tree = ttk.Treeview(
            frame, columns=("direction", "kind", "status", "title", "reason"),
            show="headings", selectmode="browse", height=12,
        )
        headings = (
            ("direction", "Направление", 100),
            ("kind", "Связь", 150),
            ("status", "Статус связи", 105),
            ("title", "Связанная запись", 260),
            ("reason", "Причина", 360),
        )
        for key, label, width in headings:
            tree.heading(key, text=label)
            tree.column(key, width=width, minwidth=75, stretch=(key in {"title", "reason"}))
        tree.pack(fill="both", expand=True)

        def label_direction(value: str) -> str:
            return "Исходящая" if value == "outgoing" else "Входящая"

        for relation in relations:
            direction = str(relation.get("direction") or "outgoing")
            relation_status = str(relation.get("status") or "")
            relation_id = str(relation["relation_id"])
            tree.insert(
                "", "end", iid=relation_id,
                values=(
                    label_direction(direction),
                    RELATION_LABELS.get(str(relation.get("relation_type")), relation.get("relation_type", "")),
                    "Активна" if relation_status == "active" else "Отозвана",
                    relation.get("related_title") or relation.get("related_memory_id"),
                    relation.get("reason") or "",
                ),
            )

        history_text = tk.Text(frame, height=8, wrap="word", state="disabled")
        history_text.pack(fill="both", expand=False, pady=(8, 8))

        def show_history(_event=None) -> None:
            picked = tree.selection()
            if not picked:
                return
            selected_relation = int(picked[0])
            entries = relation_history.get(selected_relation, [])
            history_text.configure(state="normal")
            history_text.delete("1.0", "end")
            if entries:
                history_text.insert(
                    "end",
                    "\n".join(
                        f"{item['changed_at']}: {item['old_status'] or '—'} → {item['new_status']} — {item['reason']}"
                        for item in entries
                    ),
                )
            else:
                history_text.insert("end", "История связи недоступна.")
            history_text.configure(state="disabled")

        tree.bind("<<TreeviewSelect>>", show_history)
        if relations:
            tree.selection_set(str(relations[0]["relation_id"]))
            show_history()

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x")

        def retract_selected() -> None:
            if self.store is None:
                return
            picked = tree.selection()
            if not picked:
                return
            selected_relation = next(
                (item for item in relations if int(item["relation_id"]) == int(picked[0])),
                None,
            )
            if selected_relation is None or selected_relation.get("status") != "active":
                return
            reason = simpledialog.askstring(
                "Причина отзыва связи",
                "Почему эта связь больше не должна считаться действующей?",
                parent=window,
            )
            if reason is None:
                return
            try:
                ok = self.store.retract_memory_relation(int(picked[0]), reason=reason)
            except Exception as error:
                messagebox.showerror("Ошибка", str(error), parent=window)
                return
            if not ok:
                messagebox.showerror("Связь не найдена", "Связь не найдена.", parent=window)
                return
            window.destroy()
            self.refresh()
            self.status_var_bar.set(
                "Связь отозвана. Статусы самих воспоминаний автоматически не менялись."
            )

        retract_state = "normal" if self.store is not None else "disabled"
        ttk.Button(
            buttons, text="ОТОЗВАТЬ СВЯЗЬ",
            command=retract_selected, state=retract_state,
        ).pack(side="left")
        ttk.Button(buttons, text="Закрыть", command=window.destroy).pack(side="right")
        window.grab_set()

    def _append_memory_relations(self, lines: list[tuple[str, str]], memory_id: str) -> None:
        assert self.connection is not None
        try:
            rows = self.connection.execute(
                """SELECT r.relation_id,r.from_memory_id,r.to_memory_id,r.relation_type,
                          r.reason,r.status,r.created_at,source.title AS from_title,target.title AS to_title
                   FROM memory_relations r
                   JOIN personal_memories source ON source.memory_id=r.from_memory_id
                   JOIN personal_memories target ON target.memory_id=r.to_memory_id
                   WHERE r.from_memory_id=? OR r.to_memory_id=?
                   ORDER BY r.created_at,r.relation_id""",
                (memory_id, memory_id),
            ).fetchall()
        except sqlite3.Error:
            rows = []
        summary = []
        for row in rows:
            outgoing = str(row["from_memory_id"]) == memory_id
            related_title = row["to_title"] if outgoing else row["from_title"]
            arrow = "→" if outgoing else "←"
            kind = RELATION_LABELS.get(str(row["relation_type"]), str(row["relation_type"]))
            state = "активна" if row["status"] == "active" else "отозвана"
            summary.append(
                f"#{row['relation_id']} {arrow} {kind} [{state}] {related_title}\n"
                f"  Причина: {row['reason']}"
            )
        lines.append(("Связи с другими воспоминаниями\n", "section"))
        lines.append(
            ((chr(10).join(summary) if summary else "Связей пока нет.")
             + "\n\n", "")
        )

    def _append_content_revisions(self, lines: list[tuple[str, str]], memory_id: str) -> None:
        assert self.connection is not None
        try:
            rows = self.connection.execute(
                """SELECT revision_id,revision_type,source,reason,changed_at
                   FROM memory_content_revisions WHERE memory_id=? ORDER BY revision_id""",
                (memory_id,),
            ).fetchall()
        except sqlite3.Error:
            rows = []
        summary = [
            f"#{row['revision_id']} {row['revision_type']} / {row['source']} — "
            f"{row['changed_at']} ({row['reason']})"
            for row in rows
        ]
        lines.append(("История содержимого\n", "section"))
        lines.append(((chr(10).join(summary) if summary else "История версий ещё не создана.")
                      + "\n\n", ""))

    def close(self) -> None:
        self._disable_edit_mode(silent=True)
        if self.connection is not None:
            try:
                self.connection.close()
            except sqlite3.Error:
                pass
            self.connection = None
        self.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only viewer for V's personal memory.")
    parser.add_argument(
        "--db",
        type=Path,
        default=default_database_path(),
        help="Path to personal_experience.sqlite3",
    )
    args = parser.parse_args()

    root = tk.Tk()
    MemoryViewer(root, args.db)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
