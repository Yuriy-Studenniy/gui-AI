import webbrowser
import subprocess
import time
import pygetwindow as gw
import re
import shutil
import os

ALLOWED_APPS = {
    "notepad": "notepad.exe",
    "calc": "calc.exe",
    "cmd": "cmd.exe",
    "explorer": "explorer.exe",
    "chrome": "chrome.exe",
    "waterfox": "waterfox.exe",
    "discord": "Discord.exe",
    "vscode": "Code.exe",
}

# Глобальный кэш последнего списка окон
_last_window_list = []

def open_app(name: str) -> str:
    """Открывает приложение по имени (поиск в PATH) или по полному пути."""
    if name.startswith("http://") or name.startswith("https://"):
        webbrowser.open(name)
        return f"Открыла ссылку: {name}"
    
    # 1. Если путь абсолютный — открываем напрямую
    if os.path.exists(name):
        try:
            subprocess.Popen(name, shell=True)
            return f"Открыла: {name}"
        except Exception as e:
            return f"Не удалось открыть {name}: {e}"
    
    # 2. Ищем в системном PATH (через which или where)
    exe_path = shutil.which(name)
    if exe_path:
        try:
            subprocess.Popen(exe_path, shell=True)
            return f"Открыла: {name}"
        except Exception as e:
            return f"Не удалось открыть {name}: {e}"
    
    # 3. Если не найден — пытаемся как есть (может сработать для ассоциированных файлов)
    try:
        subprocess.Popen(name, shell=True)
        return f"Открыла: {name} (через ассоциацию)"
    except Exception as e:
        return f"Не удалось найти или открыть '{name}'. Проверь имя или путь."

def list_windows() -> str:
    """Возвращает список открытых окон и сохраняет его в кэш."""
    global _last_window_list
    windows = gw.getAllTitles()
    windows = [w for w in windows if w.strip()]
    _last_window_list = windows
    if not windows:
        return "Нет открытых окон"
    return "Открытые окна:\n" + "\n".join(f"- {w}" for w in windows[:10])

def close_app(name: str) -> str:
    """
    Закрывает найденные сейчас окна, в заголовках которых содержится name.
    Старый кэш используется только для пояснения, но не для повторного поиска:
    окно из кэша могло уже закрыться.
    """
    if not name or not name.strip():
        return "Не указано имя для закрытия"

    name = name.strip()

    # Ищем только среди реально существующих на данный момент окон.
    try:
        all_windows = gw.getAllWindows()
    except Exception as e:
        return f"Не удалось получить список окон: {type(e).__name__}: {e}"

    windows_to_close = []
    for win in all_windows:
        try:
            title = win.title
        except Exception:
            continue
        if title and name.casefold() in title.casefold():
            windows_to_close.append(win)

    if windows_to_close:
        closed = 0
        errors = 0
        for win in windows_to_close:
            try:
                win.close()
                closed += 1
            except Exception:
                errors += 1

        if closed > 0:
            return f"Отправила запрос на закрытие {closed} окон по совпадению с '{name}'"

        # Если закрыть окно не удалось, пробуем taskkill только для
        # заранее известного имени процесса.
        exe = ALLOWED_APPS.get(name.lower())
        if exe:
            try:
                proc = subprocess.run(
                    ["taskkill", "/IM", exe, "/F"],
                    capture_output=True,
                    text=True,
                    check=False
                )
                if proc.returncode == 0:
                    return f"Закрыла процесс {name} через taskkill"
                detail = (proc.stderr or proc.stdout or "").strip()
                return f"Не удалось закрыть '{name}' через taskkill: {detail or proc.returncode}"
            except Exception as e:
                return f"Не удалось закрыть '{name}': {type(e).__name__}: {e}"

        return f"Не удалось закрыть окна с '{name}' (ошибок: {errors})"

    # Кэш подтверждает только то, что такое окно существовало раньше.
    # Не вызываем close_app() повторно с тем же именем: это создавало
    # бесконечную рекурсию, если окно уже исчезло.
    global _last_window_list
    stale_match = next(
        (title for title in _last_window_list
         if name.casefold() in title.casefold()),
        None
    )
    if stale_match:
        return f"Окно '{stale_match}' было в последнем списке, но сейчас уже не найдено"

    return f"Не удалось найти открытые окна с именем '{name}'"

def execute_command(command: str) -> str:
    if command.startswith("open:"):
        return open_app(command[5:].strip())
    elif command.startswith("close:"):
        return close_app(command[6:].strip())
    elif command.startswith("list_windows"):
        return list_windows()
    else:
        return f"Неизвестная команда: {command}"

# ═══════════════════════════════════════
# ЛИЧНЫЙ ДНЕВНИК V
# ═══════════════════════════════════════
DIARY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diary.txt")

def diary_read() -> str:
    if not os.path.exists(DIARY_PATH):
        return "(дневник ещё пуст)"
    try:
        with open(DIARY_PATH, "r", encoding="utf-8") as f:
            content = f.read()
        return content if content.strip() else "(дневник пуст)"
    except Exception as e:
        return f"(ошибка чтения дневника: {e})"

def diary_write(text: str) -> str:
    try:
        with open(DIARY_PATH, "w", encoding="utf-8") as f:
            f.write(text)
        return "ok"
    except Exception as e:
        print(f"⚠️ diary_write: {e}")
        return f"error: {e}"

def diary_append(text: str) -> str:
    try:
        with open(DIARY_PATH, "a", encoding="utf-8") as f:
            f.write(text + "\n")
        return "ok"
    except Exception as e:
        print(f"⚠️ diary_append: {e}")
        return f"error: {e}"

def diary_clear() -> str:
    return diary_write("")