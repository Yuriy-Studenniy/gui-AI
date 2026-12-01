#!/usr/bin/env python3
"""Read-only desktop viewer for V's personal_experience.sqlite3 database.

Uses only the Python standard library. The database is opened with SQLite's
mode=ro flag and PRAGMA query_only=ON; this program never creates or edits it.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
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

        if self.connection is not None:
            self.connection.close()
        self.connection = new_connection
        self.database_path = candidate
        self.db_label_var.set(str(candidate))
        self.status_var_bar.set("База открыта в режиме чтения.")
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

        self.status_var_bar.set(
            f"Показано записей: {len(matches)}. База доступна только для чтения."
        )
        if previous and self.tree.exists(previous):
            self.tree.selection_set(previous)
            self.tree.focus(previous)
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

    def close(self) -> None:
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
