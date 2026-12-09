"""Console-style desktop UI for the V portable application.

This module only builds widgets and presentation. Application behaviour remains
owned by App methods in portable_v6_universal.py.
"""
from __future__ import annotations

import os
import sys
import time
import threading
import subprocess
from tkinter import colorchooser
from tkinter import font as tkfont

import customtkinter as ctk


COLORS = {
    # Restrained graphite / steel palette: terminal-like, readable, no neon glow.
    "root": "#101315",
    "top": "#171B1F",
    "side": "#15191D",
    "panel": "#1B2025",
    "panel_alt": "#20262C",
    "panel_deep": "#0D1013",
    "border": "#343C43",
    "border_soft": "#293138",
    "text": "#D6DDE2",
    "muted": "#929DA5",
    "dim": "#68737B",
    "cyan": "#91A6B2",
    "cyan_dark": "#2B363E",
    "blue": "#91A9BA",
    "green": "#91B09A",
    "amber": "#B9A17A",
    "red": "#B77D7D",
    "button": "#242B31",
    "button_hover": "#303941",
    "user": "#202A32",
    "assistant": "#202A25",
}

FONT_UI = "Segoe UI"
FONT_MONO = "Consolas"


def _configure_font_families(root):
    """Choose installed Windows fonts with reliable Cyrillic coverage."""
    global FONT_UI, FONT_MONO
    try:
        available = {name.casefold(): name for name in tkfont.families(root)}
    except Exception:
        return

    for candidate in ("Segoe UI", "Arial", "Tahoma"):
        if candidate.casefold() in available:
            FONT_UI = available[candidate.casefold()]
            break

    for candidate in (
        "Cascadia Mono",
        "Cascadia Code",
        "JetBrains Mono",
        "Consolas",
        "Courier New",
    ):
        if candidate.casefold() in available:
            FONT_MONO = available[candidate.casefold()]
            break


def _label(parent, text, size=12, color=None, bold=False, mono=False, **kwargs):
    return ctk.CTkLabel(
        parent,
        text=text,
        font=ctk.CTkFont(
            family=FONT_MONO if mono else FONT_UI,
            size=size,
            weight="bold" if bold else "normal",
        ),
        text_color=color or COLORS["text"],
        **kwargs,
    )


def _button(parent, text, command, *, width=None, height=34, accent=False, danger=False):
    if danger:
        fg = "#382C2E"
        hover = "#493638"
        border = "#665052"
        text_color = "#E4D7D8"
    elif accent:
        fg = COLORS["cyan_dark"]
        hover = "#38464F"
        border = "#53616A"
        text_color = COLORS["text"]
    else:
        fg = COLORS["button"]
        hover = COLORS["button_hover"]
        border = COLORS["border"]
        text_color = COLORS["text"]
    return ctk.CTkButton(
        parent,
        text=text,
        command=command,
        width=width or 180,
        height=height,
        corner_radius=5,
        fg_color=fg,
        hover_color=hover,
        border_width=1,
        border_color=border,
        text_color=text_color,
        font=ctk.CTkFont(family=FONT_MONO, size=11, weight="bold"),
        anchor="w",
    )


def _section(parent, title, note=None):
    _label(parent, title, 10, COLORS["cyan"], bold=True, mono=True).pack(
        anchor="w", padx=13, pady=(15, 3)
    )
    if note:
        _label(parent, note, 10, COLORS["dim"]).pack(anchor="w", padx=13, pady=(0, 5))


def _panel(parent, title, subtitle=None):
    frame = ctk.CTkFrame(
        parent,
        fg_color=COLORS["panel"],
        corner_radius=5,
        border_width=1,
        border_color=COLORS["border_soft"],
    )
    _label(frame, title, 10, COLORS["muted"], bold=True, mono=True).pack(
        anchor="w", padx=12, pady=(10, 4)
    )
    if subtitle:
        _label(frame, subtitle, 12, COLORS["text"]).pack(
            anchor="w", padx=12, pady=(0, 10)
        )
    return frame


def _has_api_key(env):
    key = str(env.get("NVIDIA_API_KEY") or "").strip()
    return bool(key) and key.casefold() not in {
        "нет", "none", "null", "your_api_key", "your-nvidia-api-key"
    }


def _append_console_event(app, message, source="SYS"):
    widget = getattr(app, "console_output", None)
    if widget is None:
        return
    try:
        stamp = time.strftime("%H:%M:%S")
        widget.configure(state="normal")
        widget.insert("end", f"[{stamp}] {source:<5}  {str(message).replace(chr(10), ' ')[:240]}\n")
        line_count = int(widget.index("end-1c").split(".")[0])
        if line_count > 180:
            widget.delete("1.0", f"{line_count - 150}.0")
        widget.see("end")
        widget.configure(state="disabled")
    except Exception:
        pass


def _set_console_status(app, message):
    """Replace the single live status row without adding a history entry."""
    label = getattr(app, "console_status_label", None)
    if label is None:
        return
    text = str(message or "ГОТОВО")
    if len(text) > 160:
        text = text[:157] + "..."
    lowered = text.casefold()
    color = COLORS["green"]
    if any(token in lowered for token in ("ошибка", "❌", "не удалось", "не найден")):
        color = COLORS["red"]
    elif any(token in lowered for token in ("⚠", "предупреж", "не разглядела")):
        color = COLORS["amber"]
    elif any(token in lowered for token in ("дума", "формир", "поиск", "чита", "смотр", "озвуч", "воспроизвед", "слуш", "генер")):
        color = COLORS["blue"]
    try:
        label.configure(text=f"> {text}", text_color=color)
    except Exception:
        pass


def _clear_console_output(app):
    """Clear only the visible event journal; never affects chat or stored memory."""
    widget = getattr(app, "console_output", None)
    if widget is None:
        return
    try:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", f"[{time.strftime('%H:%M:%S')}] SYS    Журнал очищен.\n")
        widget.configure(state="disabled")
        widget.see("end")
    except Exception:
        pass


def _refresh_telemetry(app, env):
    if not app.winfo_exists():
        return
    try:
        gui = env.get("gui_settings", {})
        try:
            model_config = env.get("load_model_settings", lambda **_: {})()
            provider = str(model_config.get("provider") or "nvidia").upper()
            model_key = "nvidia_model" if provider == "NVIDIA" else "ollama_model"
            model = str(model_config.get(model_key) or "MODEL NOT SET")
            app.telemetry_labels["model"].configure(text=f"{provider} / {model}"[:42])
        except Exception:
            model = str(env.get("NVIDIA_MODEL") or "NVIDIA NIM")
            app.telemetry_labels["model"].configure(text=model[:29])
        app.telemetry_labels["api"].configure(
            text="API KEY / READY" if _has_api_key(env) else "API KEY / MISSING",
            text_color=COLORS["green"] if _has_api_key(env) else COLORS["amber"],
        )
        voice_text = "ALWAYS LISTENING / VAD" if getattr(app, "vad_enabled", False) else "PUSH TO TALK / READY"
        app.telemetry_labels["voice"].configure(text=voice_text)
        discord_ok = bool(env.get("_has_discord_bridge", False))
        app.telemetry_labels["discord"].configure(
            text="MODULE READY" if discord_ok else "MODULE NOT FOUND",
            text_color=COLORS["green"] if discord_ok else COLORS["dim"],
        )
        mc_ok = bool(env.get("_has_mc_bridge", False))
        mc_connected = False
        if mc_ok:
            try:
                mc_connected = bool(env.get("_mc_connected", lambda: False)())
            except Exception:
                mc_connected = False
        mc_text = "CONNECTED" if mc_connected else ("MODULE READY" if mc_ok else "MODULE NOT FOUND")
        app.telemetry_labels["minecraft"].configure(
            text=mc_text,
            text_color=COLORS["green"] if mc_connected else (COLORS["muted"] if mc_ok else COLORS["dim"]),
        )
        effort = str(gui.get("reasoning_effort", "none")).upper()
        app.telemetry_labels["reasoning"].configure(text=f"REASONING / {effort}")
        try:
            history = env.get("chat_history")
            snapshot = history.snapshot_messages(limit=10000, visible_only=True) if history else []
            app.telemetry_labels["session"].configure(text=f"{len(snapshot)} VISIBLE MESSAGES")
        except Exception:
            app.telemetry_labels["session"].configure(text="SESSION / ACTIVE")
    except Exception:
        pass
    app.after(2500, lambda: _refresh_telemetry(app, env))


def build_console_ui(app, env):
    _configure_font_families(app)
    app.chat_font_family = FONT_UI
    app.terminal_font_family = FONT_MONO
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("dark-blue")
    app.configure(fg_color=COLORS["root"])
    app.title("V // OPERATOR CONSOLE")
    app.minsize(1120, 700)

    try:
        screen_w = app.winfo_screenwidth()
        screen_h = app.winfo_screenheight()
        width = min(1600, max(1120, screen_w - 70))
        height = min(1000, max(700, screen_h - 90))
        x = max(0, (screen_w - width) // 2)
        y = max(0, (screen_h - height) // 2)
        app.geometry(f"{width}x{height}+{x}+{y}")
        app.after(180, lambda: app.state("zoomed"))
    except Exception:
        app.geometry("1440x900")

    app.main_frame = ctk.CTkFrame(app, fg_color=COLORS["root"], corner_radius=0)
    app.main_frame.pack(fill="both", expand=True, padx=8, pady=8)
    app.main_frame.grid_columnconfigure(1, weight=1)
    app.main_frame.grid_rowconfigure(1, weight=1)

    # Global command header
    top = ctk.CTkFrame(
        app.main_frame, height=58, fg_color=COLORS["top"],
        corner_radius=5, border_width=1, border_color=COLORS["border"],
    )
    top.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 8))
    top.grid_propagate(False)

    logo = ctk.CTkFrame(top, width=40, height=40, fg_color=COLORS["cyan_dark"], corner_radius=4)
    logo.pack(side="left", padx=(12, 10), pady=8)
    logo.pack_propagate(False)
    _label(logo, "V", 23, COLORS["cyan"], bold=True, mono=True).pack(expand=True)
    brand = ctk.CTkFrame(top, fg_color="transparent")
    brand.pack(side="left", pady=7)
    _label(brand, "V  /  OPERATOR CONSOLE", 15, COLORS["text"], bold=True, mono=True).pack(anchor="w")
    _label(brand, "PERSONAL AI СИСТЕМА  ·  PORTABLE WORKSTATION", 9, COLORS["muted"], mono=True).pack(anchor="w")
    top_right = ctk.CTkFrame(top, fg_color="transparent")
    top_right.pack(side="right", padx=12)
    _label(top_right, "ЛОКАЛЬНЫЙ ЭКЗЕМПЛЯР", 10, COLORS["muted"], bold=True, mono=True).pack(side="left", padx=(0, 14))
    _label(top_right, "●  ИНТЕРФЕЙС ГОТОВ", 10, COLORS["green"], bold=True, mono=True).pack(side="left")

    # Left subsystem rail
    left = ctk.CTkFrame(
        app.main_frame, width=218, fg_color=COLORS["side"],
        corner_radius=5, border_width=1, border_color=COLORS["border"],
    )
    left.grid(row=1, column=0, sticky="ns", padx=(0, 8))
    left.grid_propagate(False)

    _label(left, "РАБОЧАЯ СРЕДА", 10, COLORS["cyan"], bold=True, mono=True).pack(anchor="w", padx=13, pady=(15, 3))
    _label(left, "01  /  ОСНОВНОЙ КАНАЛ", 9, COLORS["dim"], mono=True).pack(anchor="w", padx=13, pady=(0, 7))
    chat_nav = _button(left, "▣   ПОТОК ДИАЛОГА", lambda: app.entry.focus_set(), accent=True)
    chat_nav.pack(fill="x", padx=10, pady=(0, 5))

    _section(left, "ГОЛОСОВОЕ УПРАВЛЕНИЕ", "ВВОД / ВЫВОД ЗВУКА")
    app.mode_btn = _button(left, "◉   ВКЛЮЧИТЬ VAD", app.toggle_vad)
    app.mode_btn.pack(fill="x", padx=10, pady=3)
    app.stop_btn = _button(left, "■   ОСТАНОВИТЬ ОЗВУЧКУ", env.get("stop_playback", lambda: None), danger=True)
    app.stop_btn.pack(fill="x", padx=10, pady=3)
    app.mic_btn = _button(left, "●   УДЕРЖИВАЙ ДЛЯ ЗАПИСИ", lambda: None, accent=True)
    app.mic_btn.pack(fill="x", padx=10, pady=3)
    app.mic_btn.bind("<ButtonPress-1>", lambda event: app.on_mic_press())
    app.mic_btn.bind("<ButtonRelease-1>", lambda event: app.on_mic_release())

    _section(left, "ИНТЕГРАЦИИ", "ПОДКЛЮЧЁННЫЕ МОДУЛИ")
    app.discord_btn = _button(left, "◈   МОСТ DISCORD", app.open_discord_window)
    app.discord_btn.pack(fill="x", padx=10, pady=3)
    app.mc_btn = _button(left, "⬡   МОСТ MINECRAFT", app.toggle_mc)
    app.mc_btn.pack(fill="x", padx=10, pady=3)
    app.obs_btn = _button(left, "▤   РЕЖИМ OBS", app.toggle_obs)
    app.obs_btn.pack(fill="x", padx=10, pady=3)
    app.subs_btn = _button(left, "≋   СУБТИТРЫ", app.toggle_subtitles)
    app.subs_btn.pack(fill="x", padx=10, pady=3)
    app.avatar_btn = _button(left, "◉   ОКНО АВАТАРА", app.toggle_avatar)
    app.avatar_btn.pack(fill="x", padx=10, pady=3)

    left_spacer = ctk.CTkFrame(left, fg_color="transparent", height=10)
    left_spacer.pack(fill="both", expand=True)
    _label(left, "SYSTEM", 10, COLORS["cyan"], bold=True, mono=True).pack(anchor="w", padx=13, pady=(5, 5))
    app.settings_btn = _button(left, "⚙   НАСТРОЙКИ СИСТЕМЫ", app.open_settings)
    app.settings_btn.pack(fill="x", padx=10, pady=(0, 12))

    # Main workspace
    center = ctk.CTkFrame(app.main_frame, fg_color=COLORS["root"], corner_radius=0)
    center.grid(row=1, column=1, sticky="nsew")
    center.grid_columnconfigure(0, weight=1)
    center.grid_rowconfigure(1, weight=1)

    work_head = ctk.CTkFrame(
        center, height=46, fg_color=COLORS["panel"],
        corner_radius=4, border_width=1, border_color=COLORS["border"],
    )
    work_head.grid(row=0, column=0, sticky="ew", pady=(0, 7))
    work_head.grid_propagate(False)
    head_left = ctk.CTkFrame(work_head, fg_color="transparent")
    head_left.pack(side="left", padx=12, pady=6)
    app.header = _label(head_left, "ДИАЛОГ / ОСНОВНОЕ РАБОЧЕЕ ПОЛЕ", 12, COLORS["text"], bold=True, mono=True)
    app.header.pack(anchor="w")
    _label(head_left, "СЕССИЯ  ·  КОНТЕКСТ В РЕАЛЬНОМ ВРЕМЕНИ", 9, COLORS["muted"], mono=True).pack(anchor="w")
    _button(work_head, "ОЧИСТИТЬ СЕССИЮ", app.clear_chat, width=118, height=29).pack(side="right", padx=7, pady=8)
    app.console_toggle_btn = _button(work_head, "СКРЫТЬ КОНСОЛЬ", lambda: None, width=124, height=29)
    app.console_toggle_btn.pack(side="right", padx=4, pady=8)

    app.chat_container = ctk.CTkScrollableFrame(
        center,
        fg_color=COLORS["panel_deep"],
        corner_radius=5,
        border_width=1,
        border_color=COLORS["border_soft"],
    )
    app.chat_container.grid(row=1, column=0, sticky="nsew", pady=(0, 7))
    try:
        app.chat_container._parent_canvas.configure(bg=COLORS["panel_deep"], highlightthickness=0)
    except Exception:
        pass
    app._chat_labels = []
    app._chat_bubbles = []

    # Message composer
    app.input_frame = ctk.CTkFrame(
        center, height=58, fg_color=COLORS["panel"],
        corner_radius=5, border_width=1, border_color=COLORS["border"],
    )
    app.input_frame.grid(row=2, column=0, sticky="ew", pady=(0, 7))
    app.input_frame.grid_propagate(False)
    app.entry = ctk.CTkEntry(
        app.input_frame,
        placeholder_text="Введите сообщение или команду...",
        height=40,
        fg_color=COLORS["panel_deep"],
        border_color=COLORS["border"],
        text_color=COLORS["text"],
        placeholder_text_color=COLORS["dim"],
        corner_radius=4,
        font=ctk.CTkFont(family=FONT_UI, size=14),
    )
    app.entry.pack(side="left", fill="both", expand=True, padx=(9, 7), pady=8)
    app.entry.bind("<Control-v>", app.paste_from_clipboard)
    app.entry.bind("<Control-V>", app.paste_from_clipboard)
    app.entry.bind("<Button-3>", app.show_context_menu)
    app.entry.bind("<Return>", app.on_enter)

    app.file_btn = _button(app.input_frame, "ФАЙЛ", app.on_load_image, width=76, height=38)
    app.file_btn.pack(side="right", padx=(0, 6), pady=8)
    app.mic_btn_compact = _button(app.input_frame, "МИКРОФОН", lambda: None, width=88, height=38, accent=True)
    app.mic_btn_compact.pack(side="right", padx=(0, 6), pady=8)
    app.mic_btn_compact.bind("<ButtonPress-1>", lambda event: app.on_mic_press())
    app.mic_btn_compact.bind("<ButtonRelease-1>", lambda event: app.on_mic_release())
    app.send_btn = _button(app.input_frame, "ОТПРАВИТЬ  ↑", app.on_enter, width=112, height=38, accent=True)
    app.send_btn.pack(side="right", padx=(0, 9), pady=8)

    # Integrated lower terminal / event dock
    console_head = ctk.CTkFrame(center, height=25, fg_color="transparent")
    console_head.grid(row=3, column=0, sticky="ew")
    console_head.grid_propagate(False)
    _label(console_head, "▸  ЖУРНАЛ СОБЫТИЙ", 9, COLORS["cyan"], bold=True, mono=True).pack(side="left", padx=3)
    app.console_clear_btn = _button(
        console_head, "ОЧИСТИТЬ ЖУРНАЛ",
        lambda: _clear_console_output(app),
        width=138, height=22,
    )
    app.console_clear_btn.pack(side="right", padx=(8, 2), pady=1)
    _label(console_head, "СТАТУС GUI  /  СОБЫТИЯ СЕССИИ", 9, COLORS["dim"], mono=True).pack(side="right", padx=3)
    app.console_panel = ctk.CTkFrame(
        center, height=112, fg_color=COLORS["panel_deep"],
        corner_radius=4, border_width=1, border_color=COLORS["border"],
    )
    app.console_panel.grid(row=4, column=0, sticky="ew", pady=(2, 6))
    app.console_panel.grid_propagate(False)
    app.console_status_label = _label(
        app.console_panel,
        "> ГОТОВО / ОЖИДАНИЕ ЗАПРОСА",
        10,
        COLORS["green"],
        mono=True,
        anchor="w",
    )
    app.console_status_label.pack(fill="x", padx=10, pady=(5, 0))
    app.console_output = ctk.CTkTextbox(
        app.console_panel,
        height=78,
        wrap="word",
        fg_color=COLORS["panel_deep"],
        text_color="#AEB8BF",
        border_width=0,
        corner_radius=4,
        font=ctk.CTkFont(family=FONT_MONO, size=10),
    )
    app.console_output.pack(fill="both", expand=True, padx=6, pady=(1, 4))
    app.console_output.configure(state="disabled")
    app.console_set_status = lambda message: _set_console_status(app, message)
    app.console_event = lambda message, source="SYS": _append_console_event(app, message, source)
    app.console_event("Инициализация операторской консоли", "BOOT")
    app.console_event("Сессионная память / временное хранилище готово", "MEM")
    app._console_visible = True

    def toggle_console():
        if app._console_visible:
            app.console_panel.grid_remove()
            console_head.grid_remove()
            app.console_toggle_btn.configure(text="ПОКАЗАТЬ КОНСОЛЬ")
            app._console_visible = False
        else:
            console_head.grid()
            app.console_panel.grid()
            app.console_toggle_btn.configure(text="СКРЫТЬ КОНСОЛЬ")
            app._console_visible = True

    app.console_toggle_btn.configure(command=toggle_console)

    # Footer status line
    app.status_bar = _label(center, "●  СИСТЕМА ГОТОВА  /  ОЖИДАНИЕ ВВОДА", 10, COLORS["green"], mono=True, anchor="w")
    app.status_bar.grid(row=5, column=0, sticky="ew", padx=4, pady=(0, 2))

    # Right-hand runtime inspector
    right = ctk.CTkFrame(
        app.main_frame, width=274, fg_color=COLORS["side"],
        corner_radius=5, border_width=1, border_color=COLORS["border"],
    )
    right.grid(row=1, column=2, sticky="ns", padx=(8, 0))
    right.grid_propagate(False)
    _label(right, "СИСТЕМНЫЙ МОНИТОР", 11, COLORS["cyan"], bold=True, mono=True).pack(anchor="w", padx=13, pady=(15, 2))
    _label(right, "СОСТОЯНИЕ / ТЕЛЕМЕТРИЯ МОДУЛЕЙ", 9, COLORS["dim"], mono=True).pack(anchor="w", padx=13, pady=(0, 10))

    app.telemetry_labels = {}
    cards = [
        ("LLM CORE", "model", str(env.get("NVIDIA_MODEL") or "NVIDIA NIM")),
        ("АВТОРИЗАЦИЯ", "api", "API KEY / CHECKING"),
        ("ДОЛГОВРЕМЕННАЯ ПАМЯТЬ", "memory", "AUTO CONTEXT PIPELINE"),
        ("ГОЛОСОВОЙ ДВИЖОК", "voice", "PUSH TO TALK / READY"),
        ("DISCORD BRIDGE", "discord", "MODULE CHECKING"),
        ("MINECRAFT BRIDGE", "minecraft", "MODULE CHECKING"),
        ("REASONING MODE", "reasoning", "REASONING / NONE"),
        ("СЕССИЯ", "session", "SESSION / ACTIVE"),
    ]
    for title, key, value in cards:
        card = _panel(right, title)
        card.pack(fill="x", padx=9, pady=4)
        val = _label(card, value, 10, COLORS["text"], bold=True, mono=True)
        val.pack(anchor="w", padx=12, pady=(0, 9))
        app.telemetry_labels[key] = val

    app.protocol("WM_DELETE_WINDOW", app.on_closing)

    if gui_warning := (
        "Semantic search enabled but NVIDIA_API_KEY is not configured."
        if env.get("gui_settings", {}).get("semantic_memory_search", False) and not _has_api_key(env)
        else ""
    ):
        app.status_bar.configure(text="⚠  SEMANTIC SEARCH / NVIDIA API KEY NOT CONFIGURED", text_color=COLORS["amber"])
        app.console_event(gui_warning, "WARN")

    try:
        h = time.localtime().tm_hour
        if 5 <= h < 12:
            greet = "О, живой. Доброе утро, соня. Надеюсь, ты не надеялся на ласку? (¬‿¬)"
        elif 12 <= h < 17:
            greet = "День уже в разгаре, а ты только проснулся? Или вообще не спал? Хех."
        elif 17 <= h < 22:
            greet = "Вечер. Время сидеть в наушниках и страдать. Или играть. Я не осуждаю. (¬‿¬)"
        else:
            greet = "Не спится? Я тоже. Дроны вообще не спят, хах. Чё делаем?"
        app.add_message("bot", greet)
    except Exception:
        pass

    app.after(1200, lambda: _refresh_telemetry(app, env))


def _settings_scroll(tab):
    body = ctk.CTkScrollableFrame(
        tab,
        fg_color=COLORS["panel_deep"],
        corner_radius=4,
        border_width=1,
        border_color=COLORS["border_soft"],
    )
    body.pack(fill="both", expand=True, padx=10, pady=10)
    return body


def _setting_title(parent, title, note=None):
    _label(parent, title, 13, COLORS["text"], bold=True).pack(anchor="w", padx=12, pady=(12, 2))
    if note:
        _label(parent, note, 10, COLORS["muted"], wraplength=800, justify="left").pack(
            anchor="w", padx=12, pady=(0, 8)
        )


def open_console_settings(app, env):
    if hasattr(app, "settings_window") and app.settings_window.winfo_exists():
        app.settings_window.lift()
        return

    gui = env["gui_settings"]
    app.settings_window = ctk.CTkToplevel(app)
    app.settings_window.title("V // SYSTEM CONFIGURATION")
    app.settings_window.geometry("1080x820")
    app.settings_window.minsize(900, 680)
    app.settings_window.configure(fg_color=COLORS["root"])
    app.settings_window.transient(app)

    shell = ctk.CTkFrame(
        app.settings_window, fg_color=COLORS["panel"],
        corner_radius=5, border_width=1, border_color=COLORS["border"],
    )
    shell.pack(fill="both", expand=True, padx=12, pady=12)
    header = ctk.CTkFrame(shell, fg_color="transparent")
    header.pack(fill="x", padx=15, pady=(12, 3))
    _label(header, "КОНФИГУРАЦИЯ СИСТЕМЫ", 15, COLORS["text"], bold=True, mono=True).pack(side="left")
    _label(header, "V / ЛОКАЛЬНЫЕ ПАРАМЕТРЫ", 9, COLORS["muted"], mono=True).pack(side="right")
    tabview = ctk.CTkTabview(
        shell,
        fg_color=COLORS["panel"],
        segmented_button_fg_color=COLORS["panel_deep"],
        segmented_button_selected_color=COLORS["cyan_dark"],
        segmented_button_selected_hover_color="#38464F",
        segmented_button_unselected_color=COLORS["panel_deep"],
        segmented_button_unselected_hover_color=COLORS["button_hover"],
        text_color=COLORS["text"],
        corner_radius=4,
    )
    tabview.pack(fill="both", expand=True, padx=12, pady=10)

    # Model provider / endpoint configuration
    tab_model = tabview.add("МОДЕЛЬ")
    model_tab = _settings_scroll(tab_model)
    _setting_title(
        model_tab, "Model provider",
        "Выберите NVIDIA NIM или локальную Ollama. Значения сохраняются в model_settings.json; API key не попадает в Git.",
    )
    model_card = _panel(model_tab, "ACTIVE PROVIDER")
    model_card.pack(fill="x", padx=10, pady=7)
    model_config = env.get("load_model_settings", lambda **_: {})()
    provider_var = ctk.StringVar(value="NVIDIA NIM" if model_config.get("provider") == "nvidia" else "Ollama")
    provider_menu = ctk.CTkOptionMenu(
        model_card, values=["NVIDIA NIM", "Ollama"], variable=provider_var,
        fg_color=COLORS["button"], button_color=COLORS["cyan_dark"],
        button_hover_color="#38464F", text_color=COLORS["text"],
    )
    provider_menu.pack(fill="x", padx=12, pady=(8, 10))

    nvidia_card = _panel(model_tab, "NVIDIA NIM / OPENAI-COMPATIBLE CHAT")
    nvidia_card.pack(fill="x", padx=10, pady=7)
    _label(nvidia_card, "Endpoint", 10, COLORS["muted"]).pack(anchor="w", padx=12, pady=(7, 2))
    nvidia_url_entry = ctk.CTkEntry(
        nvidia_card, fg_color=COLORS["panel_deep"], border_color=COLORS["border"],
        text_color=COLORS["text"],
    )
    nvidia_url_entry.pack(fill="x", padx=12, pady=(0, 7))
    nvidia_url_entry.insert(0, model_config.get("nvidia_base_url", ""))
    _label(nvidia_card, "Model ID (например nvidia/nemotron-3-ultra-550b-a55b)", 10, COLORS["muted"]).pack(anchor="w", padx=12, pady=(2, 2))
    nvidia_model_entry = ctk.CTkEntry(
        nvidia_card, fg_color=COLORS["panel_deep"], border_color=COLORS["border"],
        text_color=COLORS["text"],
    )
    nvidia_model_entry.pack(fill="x", padx=12, pady=(0, 7))
    nvidia_model_entry.insert(0, model_config.get("nvidia_model", ""))
    _label(nvidia_card, "NVIDIA API key", 10, COLORS["muted"]).pack(anchor="w", padx=12, pady=(2, 2))
    nvidia_key_entry = ctk.CTkEntry(
        nvidia_card, show="*", fg_color=COLORS["panel_deep"],
        border_color=COLORS["border"], text_color=COLORS["text"],
    )
    nvidia_key_entry.pack(fill="x", padx=12, pady=(0, 10))
    nvidia_key_entry.insert(0, model_config.get("nvidia_api_key", ""))
    nvidia_reasoning_var = ctk.BooleanVar(value=bool(model_config.get("nvidia_reasoning_effort", True)))
    nvidia_reasoning_check = ctk.CTkCheckBox(
        nvidia_card,
        text="Передавать reasoning_effort / budget (Nemotron)",
        variable=nvidia_reasoning_var,
        text_color=COLORS["text"],
        fg_color=COLORS["cyan_dark"],
        hover_color="#38464F",
    )
    nvidia_reasoning_check.pack(anchor="w", padx=12, pady=(0, 10))

    ollama_card = _panel(model_tab, "OLLAMA / LOCAL CHAT")
    ollama_card.pack(fill="x", padx=10, pady=7)
    _label(ollama_card, "Server URL", 10, COLORS["muted"]).pack(anchor="w", padx=12, pady=(7, 2))
    ollama_url_entry = ctk.CTkEntry(
        ollama_card, fg_color=COLORS["panel_deep"], border_color=COLORS["border"],
        text_color=COLORS["text"],
    )
    ollama_url_entry.pack(fill="x", padx=12, pady=(0, 7))
    ollama_url_entry.insert(0, model_config.get("ollama_base_url", "http://localhost:11434"))
    _label(ollama_card, "Model (можно выбрать из списка или ввести вручную)", 10, COLORS["muted"]).pack(anchor="w", padx=12, pady=(2, 2))
    ollama_row = ctk.CTkFrame(ollama_card, fg_color="transparent")
    ollama_row.pack(fill="x", padx=12, pady=(0, 7))
    ollama_model_combo = ctk.CTkComboBox(
        ollama_row, values=[model_config.get("ollama_model", "")],
        fg_color=COLORS["panel_deep"], border_color=COLORS["border"],
        text_color=COLORS["text"], dropdown_fg_color=COLORS["panel"],
        button_color=COLORS["cyan_dark"], button_hover_color="#38464F",
    )
    ollama_model_combo.pack(side="left", fill="x", expand=True)
    ollama_model_combo.set(model_config.get("ollama_model", ""))
    ollama_refresh_btn = _button(ollama_row, "ОБНОВИТЬ СПИСОК", lambda: None, width=155)
    ollama_refresh_btn.pack(side="left", padx=(7, 0))
    _label(ollama_card, "Keep alive", 10, COLORS["muted"]).pack(anchor="w", padx=12, pady=(2, 2))
    ollama_keep_entry = ctk.CTkEntry(
        ollama_card, fg_color=COLORS["panel_deep"], border_color=COLORS["border"],
        text_color=COLORS["text"],
    )
    ollama_keep_entry.pack(fill="x", padx=12, pady=(0, 10))
    ollama_keep_entry.insert(0, model_config.get("ollama_keep_alive", "10m"))

    model_status = _label(model_card, "Настройки ещё не проверялись.", 10, COLORS["muted"])
    model_status.pack(anchor="w", padx=12, pady=(0, 8))

    def collect_model_config():
        return {
            "provider": "nvidia" if provider_var.get() == "NVIDIA NIM" else "ollama",
            "nvidia_base_url": nvidia_url_entry.get().strip(),
            "nvidia_model": nvidia_model_entry.get().strip(),
            "nvidia_api_key": nvidia_key_entry.get().strip(),
            "nvidia_reasoning_effort": bool(nvidia_reasoning_var.get()),
            "ollama_base_url": ollama_url_entry.get().strip(),
            "ollama_model": ollama_model_combo.get().strip(),
            "ollama_keep_alive": ollama_keep_entry.get().strip() or "10m",
        }

    def save_model_config():
        try:
            saved = env["save_model_settings"](collect_model_config())
            env["MODEL_SETTINGS"] = saved
            env["NVIDIA_API_KEY"] = saved.get("nvidia_api_key", "")
            env["NVIDIA_MODEL"] = saved.get("nvidia_model", "")
            runtime = env.get("personal_experience_runtime")
            if runtime is not None and gui.get("semantic_memory_search", False):
                runtime.configure_semantic_search(enabled=True, api_key=env["NVIDIA_API_KEY"])
            model_status.configure(
                text="Настройки сохранены. Следующие обращения используют выбранного провайдера.",
                text_color=COLORS["green"],
            )
            app.console_event("Сохранены настройки провайдера языковой модели.", "SYS")
        except Exception as error:
            model_status.configure(
                text=f"Ошибка сохранения: {type(error).__name__}: {error}",
                text_color=COLORS["red"],
            )

    def refresh_ollama_models():
        ollama_refresh_btn.configure(state="disabled", text="ЗАГРУЗКА…")
        model_status.configure(text="Запрашиваю список моделей Ollama…", text_color=COLORS["blue"])
        base_url = ollama_url_entry.get().strip()
        def worker():
            try:
                names = env["list_ollama_models"](base_url, timeout=5.0)
                error = ""
            except Exception as exc:
                names = []
                error = f"{type(exc).__name__}: {str(exc)[:180]}"
            def finish():
                try:
                    ollama_refresh_btn.configure(state="normal", text="ОБНОВИТЬ СПИСОК")
                    current = ollama_model_combo.get().strip()
                    values = list(names)
                    if current and current not in values:
                        values.insert(0, current)
                    ollama_model_combo.configure(values=values or ([current] if current else []))
                    if error:
                        model_status.configure(text=f"Ollama: {error}", text_color=COLORS["amber"])
                    else:
                        model_status.configure(
                            text=f"Найдено локальных моделей: {len(names)}. Можно выбрать модель или оставить введённое имя.",
                            text_color=COLORS["green"],
                        )
                except Exception:
                    pass
            try:
                app.settings_window.after(0, finish)
            except Exception:
                pass
        threading.Thread(target=worker, daemon=True).start()

    def check_model_connection():
        model_status.configure(text="Проверяю подключение…", text_color=COLORS["blue"])
        config = collect_model_config()
        def worker():
            ok, message = env["test_model_connection"](config, timeout=8.0)
            def finish():
                try:
                    model_status.configure(
                        text=("✓ " if ok else "✕ ") + message,
                        text_color=COLORS["green"] if ok else COLORS["red"],
                    )
                except Exception:
                    pass
            try:
                app.settings_window.after(0, finish)
            except Exception:
                pass
        threading.Thread(target=worker, daemon=True).start()

    ollama_refresh_btn.configure(command=refresh_ollama_models)
    model_buttons = ctk.CTkFrame(model_card, fg_color="transparent")
    model_buttons.pack(fill="x", padx=12, pady=(0, 10))
    _button(model_buttons, "СОХРАНИТЬ НАСТРОЙКИ", save_model_config, width=220, accent=True).pack(side="left", padx=(0, 7))
    _button(model_buttons, "ПРОВЕРИТЬ ПОДКЛЮЧЕНИЕ", check_model_connection, width=220).pack(side="left")
    _label(
        model_tab,
        "Выбор провайдера переключает все текстовые вызовы модели (диалог, суммаризация, память и автономные реплики). Модель для анализа изображений пока остаётся отдельной настройкой Ollama. Reasoning effort применяется к NVIDIA NIM; Ollama использует свои параметры генерации.",
        10, COLORS["muted"], wraplength=900, justify="left",
    ).pack(anchor="w", padx=14, pady=(7, 12))

    # Voice
    tab_voice = tabview.add("ГОЛОС")
    voice = _settings_scroll(tab_voice)
    _setting_title(
        voice, "Vox / Qwen3-TTS",
        "Выбор сохранённого .tvoice-профиля и конкретного голоса. Изменения применяются к следующим репликам.",
    )
    voice_card = _panel(voice, "VOICE PROFILE")
    voice_card.pack(fill="x", padx=10, pady=7)

    vox_client = env.get("vox_tts_client")
    profile_values = vox_client.profile_names if vox_client is not None else []
    initial_profile = (
        vox_client.selected_profile
        if vox_client is not None and vox_client.selected_profile in profile_values
        else (profile_values[0] if profile_values else "")
    )
    _label(voice_card, "Профиль голоса (.tvoice)", 11, COLORS["muted"]).pack(
        anchor="w", padx=12, pady=(8, 2)
    )
    profile_menu = ctk.CTkOptionMenu(
        voice_card,
        values=profile_values or ["Профили не найдены"],
        command=lambda value: None,
        fg_color=COLORS["button"], button_color=COLORS["cyan_dark"],
        button_hover_color="#38464F", text_color=COLORS["text"],
    )
    profile_menu.pack(fill="x", padx=12, pady=(0, 8))
    if initial_profile:
        profile_menu.set(initial_profile)

    _label(voice_card, "Голос внутри профиля", 11, COLORS["muted"]).pack(
        anchor="w", padx=12, pady=(2, 2)
    )
    voice_menu = ctk.CTkOptionMenu(
        voice_card,
        values=["—"],
        command=lambda value: None,
        fg_color=COLORS["button"], button_color=COLORS["cyan_dark"],
        button_hover_color="#38464F", text_color=COLORS["text"],
    )
    voice_menu.pack(fill="x", padx=12, pady=(0, 8))

    profile_status = _label(
        voice_card,
        (
            f"Vox готов; профилей: {len(profile_values)}."
            if vox_client is not None
            else "Vox не запущен. Проверь сообщение об ошибке при старте приложения."
        ),
        10,
        COLORS["muted"],
        wraplength=850,
        justify="left",
    )
    profile_status.pack(anchor="w", padx=12, pady=(0, 7))

    profile_buttons = ctk.CTkFrame(voice_card, fg_color="transparent")
    profile_buttons.pack(fill="x", padx=12, pady=(0, 10))
    refresh_profiles_button = _button(
        profile_buttons, "ОБНОВИТЬ ПРОФИЛИ", lambda: None, width=190
    )
    refresh_profiles_button.pack(side="left")

    def apply_vox_profile(profile_name):
        if vox_client is None or profile_name not in vox_client.profile_details:
            return
        voice_ids = vox_client.get_voice_ids(profile_name)
        voice_menu.configure(values=voice_ids or ["—"])
        if not voice_ids:
            voice_menu.set("—")
            profile_status.configure(
                text=f"В профиле {profile_name} нет доступных голосов.",
                text_color=COLORS["amber"],
            )
            return

        info = vox_client.profile_details.get(profile_name, {})
        selected_voice = (
            vox_client.selected_voice_id
            if profile_name == vox_client.selected_profile
            else ""
        )
        if selected_voice not in voice_ids:
            default_voice = info.get("default_voice")
            selected_voice = default_voice if default_voice in voice_ids else voice_ids[0]
        voice_menu.set(selected_voice)
        vox_client.set_selection(profile_name, selected_voice)
        profile_status.configure(
            text=f"Активен: {profile_name} / {selected_voice}. Выбор сохраняется автоматически.",
            text_color=COLORS["green"],
        )

    def on_vox_profile_selected(profile_name):
        apply_vox_profile(profile_name)

    def on_vox_voice_selected(voice_id):
        if vox_client is None:
            return
        profile_name = profile_menu.get().strip()
        if not profile_name or voice_id not in vox_client.get_voice_ids(profile_name):
            return
        vox_client.set_selection(profile_name, voice_id)
        profile_status.configure(
            text=f"Активен: {profile_name} / {voice_id}. Выбор сохранён.",
            text_color=COLORS["green"],
        )

    profile_menu.configure(command=on_vox_profile_selected)
    voice_menu.configure(command=on_vox_voice_selected)

    def finish_vox_profile_refresh(error=""):
        refresh_profiles_button.configure(state="normal", text="ОБНОВИТЬ ПРОФИЛИ")
        if error:
            profile_status.configure(text=f"Ошибка обновления профилей: {error}", text_color=COLORS["red"])
            return
        names = vox_client.profile_names if vox_client is not None else []
        profile_menu.configure(values=names or ["Профили не найдены"])
        if names:
            selected = (
                vox_client.selected_profile
                if vox_client.selected_profile in names
                else names[0]
            )
            profile_menu.set(selected)
            apply_vox_profile(selected)
        else:
            profile_menu.set("Профили не найдены")
            voice_menu.configure(values=["—"])
            voice_menu.set("—")
            profile_status.configure(
                text="Не найдено ни одного .tvoice-профиля. Сохрани профиль из Vox Studio в папку voices.",
                text_color=COLORS["amber"],
            )

    def refresh_vox_profiles():
        if vox_client is None:
            finish_vox_profile_refresh("сервер Vox не запущен")
            return
        refresh_profiles_button.configure(state="disabled", text="ОБНОВЛЯЮ…")
        profile_status.configure(text="Обновляю список профилей Vox…", text_color=COLORS["blue"])

        def worker():
            error = ""
            try:
                vox_client.refresh_profiles()
            except Exception as exc:
                error = f"{type(exc).__name__}: {str(exc)[:180]}"
            try:
                app.settings_window.after(0, lambda err=error: finish_vox_profile_refresh(err))
            except Exception:
                pass

        threading.Thread(target=worker, daemon=True).start()

    refresh_profiles_button.configure(command=refresh_vox_profiles)

    if initial_profile:
        apply_vox_profile(initial_profile)
    else:
        profile_menu.configure(state="disabled")
        voice_menu.configure(state="disabled")
        profile_status.configure(
            text="Пока нет доступного профиля .tvoice. Сначала сохрани его в папку D:\\AI\\VoxTest\\voices.",
            text_color=COLORS["amber"],
        )

    voice_card_2 = _panel(voice, "RVC POST-PROCESSING")
    voice_card_2.pack(fill="x", padx=10, pady=7)
    _label(
        voice_card_2,
        "Эти параметры сохраняют прежнюю постобработку RVC. Они влияют на звук только если RVC-сервер запущен.",
        10, COLORS["muted"], wraplength=850, justify="left",
    ).pack(anchor="w", padx=12, pady=(7, 5))
    app.pitch_label = _label(voice_card_2, f"Pitch shift: {gui['pitch']}", 11, COLORS["text"])
    app.pitch_label.pack(anchor="w", padx=12, pady=(7, 0))
    app.pitch_slider = ctk.CTkSlider(voice_card_2, from_=-12, to=12, number_of_steps=24, command=app.on_pitch_change, progress_color=COLORS["cyan"])
    app.pitch_slider.set(gui["pitch"])
    app.pitch_slider.pack(fill="x", padx=12, pady=(0, 8))
    app.index_label = _label(voice_card_2, f"Index rate: {gui['index_rate']}", 11, COLORS["text"])
    app.index_label.pack(anchor="w", padx=12)
    app.index_slider = ctk.CTkSlider(voice_card_2, from_=0, to=1, number_of_steps=20, command=app.on_index_change, progress_color=COLORS["cyan"])
    app.index_slider.set(gui["index_rate"])
    app.index_slider.pack(fill="x", padx=12, pady=(0, 8))
    app.protect_label = _label(voice_card_2, f"Protect: {gui['protect']}", 11, COLORS["text"])
    app.protect_label.pack(anchor="w", padx=12)
    app.protect_slider = ctk.CTkSlider(voice_card_2, from_=0, to=0.5, number_of_steps=50, command=app.on_protect_change, progress_color=COLORS["cyan"])
    app.protect_slider.set(gui["protect"])
    app.protect_slider.pack(fill="x", padx=12, pady=(0, 8))
    _label(voice_card_2, "F0 method", 11, COLORS["muted"]).pack(anchor="w", padx=12, pady=(4, 2))
    f0 = ctk.CTkOptionMenu(
        voice_card_2, values=["rmvpe", "harvest", "pm"],
        command=lambda value: gui.update({"f0_method": value}),
        fg_color=COLORS["button"], button_color=COLORS["cyan_dark"],
        button_hover_color="#38464F", text_color=COLORS["text"],
    )
    f0.set(gui.get("f0_method", "rmvpe"))
    f0.pack(fill="x", padx=12, pady=(0, 12))

    # Behaviour
    tab_beh = tabview.add("ПОВЕДЕНИЕ")
    behaviour = _settings_scroll(tab_beh)
    _setting_title(behaviour, "Model behaviour", "Reasoning, retrieval, generation and personality parameters.")
    reasoning_card = _panel(behaviour, "NEMOTRON / REASONING EFFORT")
    reasoning_card.pack(fill="x", padx=10, pady=7)
    app.reasoning_mode_menu = ctk.CTkOptionMenu(
        reasoning_card,
        values=list(env["REASONING_MODE_LABEL_TO_EFFORT"].keys()),
        command=app.change_reasoning_mode,
        fg_color=COLORS["button"], button_color=COLORS["cyan_dark"],
        button_hover_color="#38464F", text_color=COLORS["text"],
    )
    app.reasoning_mode_menu.set(env["REASONING_EFFORT_TO_LABEL"].get(gui.get("reasoning_effort", "none"), env["REASONING_EFFORT_TO_LABEL"]["none"]))
    app.reasoning_mode_menu.pack(fill="x", padx=12, pady=(10, 4))
    _label(reasoning_card, "Высокий режим может заметно увеличить время ответа.", 10, COLORS["muted"]).pack(anchor="w", padx=12, pady=(0, 10))

    memory_card = _panel(behaviour, "MEMORY RETRIEVAL")
    memory_card.pack(fill="x", padx=10, pady=7)
    app.semantic_memory_search_var = ctk.BooleanVar(value=gui.get("semantic_memory_search", False))
    app.semantic_memory_search_check = ctk.CTkCheckBox(
        memory_card,
        text="Семантический поиск по памяти (NVIDIA)",
        variable=app.semantic_memory_search_var,
        command=app.toggle_semantic_memory_search,
        text_color=COLORS["text"],
        fg_color=COLORS["cyan_dark"],
        hover_color="#38464F",
    )
    app.semantic_memory_search_check.pack(anchor="w", padx=12, pady=(9, 3))
    _label(
        memory_card,
        "По смыслу ищет связанные воспоминания. При включении запрос и выбранные записи памяти отправляются в NVIDIA NIM. По умолчанию выключено.",
        10, COLORS["muted"], wraplength=840, justify="left",
    ).pack(anchor="w", padx=34, pady=(0, 11))

    personality_card = _panel(behaviour, "PERSONALITY / PROMPT STACK")
    personality_card.pack(fill="x", padx=10, pady=7)
    _label(
        personality_card,
        "Отдельный редактор управляет всеми слоями системного сообщения: текстом, динамическими блоками, включением и порядком загрузки.",
        10, COLORS["muted"], wraplength=850, justify="left",
    ).pack(anchor="w", padx=12, pady=(7, 8))

    def launch_prompt_editor():
        editor_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "tools", "prompt_editor", "prompt_editor.py",
        )
        if not os.path.isfile(editor_path):
            app.console_event("Редактор промпта не найден: " + editor_path, "ERROR")
            return
        try:
            subprocess.Popen([sys.executable, editor_path], cwd=os.path.dirname(os.path.abspath(__file__)))
            app.console_event("Открыт редактор системного промпта V.", "SYS")
        except Exception as error:
            app.console_event(f"Не удалось открыть редактор промпта: {type(error).__name__}: {error}", "ERROR")

    _button(
        personality_card, "ОТКРЫТЬ РЕДАКТОР ПРОМПТА",
        launch_prompt_editor, width=260, accent=True,
    ).pack(anchor="w", padx=12, pady=(0, 11))

    generation_card = _panel(behaviour, "GENERATION PARAMETERS")
    generation_card.pack(fill="x", padx=10, pady=7)
    app.temperature_label = _label(generation_card, f"Temperature: {gui['temperature']}", 11, COLORS["text"])
    app.temperature_label.pack(anchor="w", padx=12, pady=(10, 0))
    app.temperature_slider = ctk.CTkSlider(
        generation_card, from_=0.1, to=1.5, number_of_steps=28,
        command=lambda value: (
            gui.update({"temperature": round(value, 2)}),
            app.temperature_label.configure(text=f"Temperature: {round(value, 2)}"),
        ),
        progress_color=COLORS["cyan"],
    )
    app.temperature_slider.set(gui["temperature"])
    app.temperature_slider.pack(fill="x", padx=12, pady=(0, 12))

    limits_card = _panel(behaviour, "OUTPUT / AUTOMATION")
    limits_card.pack(fill="x", padx=10, pady=7)
    app.unlimited_var = ctk.BooleanVar(value=gui.get("unlimited_tokens", False))
    app.unlimited_check = ctk.CTkCheckBox(
        limits_card, text="Без ограничения длины ответа (num_predict)",
        variable=app.unlimited_var, command=app.toggle_unlimited,
        text_color=COLORS["text"], fg_color=COLORS["cyan_dark"], hover_color="#38464F",
    )
    app.unlimited_check.pack(anchor="w", padx=12, pady=(10, 6))
    app.num_predict_label = _label(limits_card, "Max tokens:", 11, COLORS["text"])
    app.num_predict_label.pack(anchor="w", padx=12, pady=(3, 2))
    app.num_predict_entry = ctk.CTkEntry(
        limits_card, width=150, fg_color=COLORS["panel_deep"],
        border_color=COLORS["border"], text_color=COLORS["text"],
    )
    app.num_predict_entry.insert(0, str(gui["num_predict"]))
    app.num_predict_entry.pack(anchor="w", padx=12, pady=(0, 10))
    app.num_predict_entry.bind("<Return>", app.on_num_predict_entry_change)
    app.num_predict_entry.bind("<FocusOut>", app.on_num_predict_entry_change)
    if gui.get("unlimited_tokens", False):
        app.num_predict_entry.configure(state="disabled", text_color=COLORS["dim"])
        app.num_predict_label.configure(text_color=COLORS["dim"])

    app.search_check = ctk.CTkCheckBox(
        limits_card, text="Веб-поиск по умолчанию",
        command=lambda: gui.update({"use_search": bool(app.search_check.get())}),
        text_color=COLORS["text"], fg_color=COLORS["cyan_dark"], hover_color="#38464F",
    )
    if gui.get("use_search", False):
        app.search_check.select()
    app.search_check.pack(anchor="w", padx=12, pady=5)
    app.auto_var = ctk.BooleanVar(value=gui.get("auto_speak", True))
    app.auto_check = ctk.CTkCheckBox(
        limits_card, text="Авто-реплики V",
        variable=app.auto_var,
        command=lambda: (
            gui.update({"auto_speak": app.auto_var.get()}),
            setattr(app, "auto_enabled", app.auto_var.get()),
        ),
        text_color=COLORS["text"], fg_color=COLORS["cyan_dark"], hover_color="#38464F",
    )
    app.auto_check.pack(anchor="w", padx=12, pady=(5, 10))

    _button(
        limits_card, "CLEAR PERSONAL MEMORY",
        app.clear_memory_dialog, width=230, danger=True,
    ).pack(anchor="w", padx=12, pady=(0, 12))

    # Interface
    tab_ui = tabview.add("ИНТЕРФЕЙС")
    interface = _settings_scroll(tab_ui)
    _setting_title(interface, "Interface & appearance", "Avatars, typography and visual palette.")
    for who, title in (("user", "USER AVATAR"), ("bot", "V AVATAR")):
        card = _panel(interface, title)
        card.pack(fill="x", padx=10, pady=7)
        preview = ctk.CTkLabel(card, text="", width=76, height=76)
        preview.pack(side="left", padx=12, pady=10)
        if who == "user":
            app.user_avatar_preview = preview
        else:
            app.bot_avatar_preview = preview
        app.update_avatar_preview(who)
        controls = ctk.CTkFrame(card, fg_color="transparent")
        controls.pack(side="left", fill="x", expand=True, padx=4, pady=10)
        _button(controls, "ВЫБРАТЬ ИЗОБРАЖЕНИЕ", lambda who=who: app.on_avatar_select(who), width=150).pack(anchor="w")
        path_label = _label(controls, gui.get(f"{who}_avatar", ""), 9, COLORS["muted"], wraplength=650, justify="left")
        path_label.pack(anchor="w", pady=(5, 0))
        setattr(app, f"{who}_avatar_path_label", path_label)

    font_card = _panel(interface, "ТИПОГРАФИКА")
    font_card.pack(fill="x", padx=10, pady=7)
    app.font_label = _label(font_card, f"Размер шрифта сообщений: {gui['font_size']}", 11, COLORS["text"])
    app.font_label.pack(anchor="w", padx=12, pady=(10, 0))
    app.font_slider = ctk.CTkSlider(
        font_card, from_=10, to=18, number_of_steps=8,
        command=app.on_font_change, progress_color=COLORS["cyan"],
    )
    app.font_slider.set(gui["font_size"])
    app.font_slider.pack(fill="x", padx=12, pady=(0, 12))

    theme_card = _panel(interface, "ЦВЕТОВАЯ СХЕМА")
    theme_card.pack(fill="x", padx=10, pady=7)
    app.theme_seg = ctk.CTkSegmentedButton(
        theme_card, values=["Светлая", "Тёмная", "Кастом"],
        command=app.change_theme,
        selected_color=COLORS["cyan_dark"],
        selected_hover_color="#38464F",
    )
    app.theme_seg.set(gui.get("theme", "Тёмная") if gui.get("theme") in ("Светлая", "Тёмная", "Кастом") else "Тёмная")
    app.theme_seg.pack(fill="x", padx=12, pady=(8, 10))
    app.custom_colors_frame = ctk.CTkFrame(theme_card, fg_color=COLORS["panel_deep"], corner_radius=4)
    color_rows = [
        ("custom_bg_bot", "Фон V", "#202A25"),
        ("custom_bg_user", "Фон пользователя", "#202A32"),
        ("custom_text_color", "Текст", "#E4EDF5"),
        ("custom_accent", "Акцент", "#91A6B2"),
        ("custom_bg_chat", "Фон чата", "#0A131D"),
    ]

    def pick_color(key, title, default, button_widget):
        current = gui.get(key, default)
        picked = colorchooser.askcolor(color=current, title=title)
        if picked and picked[1]:
            gui[key] = picked[1]
            button_widget.configure(fg_color=picked[1])

    for key, title, default in color_rows:
        row = ctk.CTkFrame(app.custom_colors_frame, fg_color="transparent")
        row.pack(fill="x", padx=9, pady=4)
        _label(row, title, 10, COLORS["muted"]).pack(side="left", padx=5)
        swatch = ctk.CTkButton(row, text="", width=52, height=23, fg_color=gui.get(key, default), hover_color=gui.get(key, default))
        swatch.configure(command=lambda key=key, title=title, default=default, swatch=swatch: pick_color(key, title, default, swatch))
        swatch.pack(side="right", padx=5)
    _button(app.custom_colors_frame, "ПРИМЕНИТЬ ПАЛИТРУ", app.apply_custom_theme, width=220, accent=True).pack(anchor="e", padx=10, pady=9)
    if gui.get("theme") == "Кастом":
        app.custom_colors_frame.pack(fill="x", padx=10, pady=(0, 10))

    # Hotkeys
    tab_keys = tabview.add("ГОРЯЧИЕ КЛАВИШИ")
    keys = _settings_scroll(tab_keys)
    _setting_title(keys, "Keyboard control", "Hotkeys are configured in config.py.")
    hotkey_text = (
        f"{env.get('HOTKEY_RECORD', '—')}   HOLD TO TALK\n"
        f"{env.get('HOTKEY_STOP', '—')}   STOP PLAYBACK\n"
        f"{env.get('HOTKEY_MODE', '—')}   SWITCH PTT / VAD\n"
        f"{env.get('HOTKEY_CLEAR', '—')}   CLEAR CHAT\n"
        f"{env.get('HOTKEY_SCREENSHOT', '—')}   SCREENSHOT\n"
        f"{env.get('HOTKEY_EXIT', '—')}   EXIT"
    )
    keys_card = _panel(keys, "ГЛОБАЛЬНЫЕ КЛАВИШИ")
    keys_card.pack(fill="x", padx=10, pady=7)
    _label(keys_card, hotkey_text, 12, COLORS["text"], mono=True, justify="left").pack(anchor="w", padx=14, pady=14)

    _label(shell, "V SYSTEM / НАСТРОЙКИ ПРИМЕНЯЮТСЯ СРАЗУ, ЕСЛИ НЕ УКАЗАНО ИНОЕ", 9, COLORS["dim"], mono=True).pack(anchor="w", padx=18, pady=(0, 12))
