from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import sys
import time
import wave
from pathlib import Path
from urllib.parse import quote
from typing import Any

import requests


DEFAULT_VOX_DIR = Path(os.environ.get("VOX_TTS_DIR", r"D:\AI\VoxTest"))
DEFAULT_MODEL_NAME = "Qwen3-TTS-1.7B-Base-Q8.tmod"
DEFAULT_DEVICE = os.environ.get("VOX_TTS_DEVICE", "vulkan:0")


class VoxTTSError(RuntimeError):
    """Raised when the local Vox server or synthesis request fails."""


def estimate_sentence_timings(sentences: list[str], duration_ms: int) -> list[dict[str, Any]]:
    """Estimate sentence boundaries for the existing subtitle timeline."""
    cleaned = [str(sentence).strip() for sentence in sentences if str(sentence).strip()]
    if not cleaned:
        return []

    total_duration = max(0, int(duration_ms))
    vowels = "аеёиоуыэюяaeiouy"
    weights = [
        max(1, sum(1 for char in sentence.lower() if char in vowels) * 10)
        for sentence in cleaned
    ]
    total_weight = sum(weights) or len(weights)

    result: list[dict[str, Any]] = []
    cursor = 0
    for index, (sentence, weight) in enumerate(zip(cleaned, weights)):
        if index == len(cleaned) - 1:
            segment_duration = max(0, total_duration - cursor)
        else:
            segment_duration = int(total_duration * weight / total_weight)
            segment_duration = min(segment_duration, max(0, total_duration - cursor))
        result.append({
            "text": sentence,
            "start_ms": cursor,
            "duration_ms": segment_duration,
        })
        cursor += segment_duration
    return result


class VoxTTSClient:
    """Owns a local Vox HTTP process and exposes profile selection + WAV synthesis."""

    def __init__(
        self,
        base_dir: str | Path | None = None,
        model_file: str | Path | None = None,
        voices_dir: str | Path | None = None,
        device: str = DEFAULT_DEVICE,
        python_exe: str | None = None,
    ) -> None:
        self.base_dir = Path(base_dir or DEFAULT_VOX_DIR).expanduser()
        self.model_file = Path(model_file or os.environ.get(
            "VOX_TTS_MODEL", str(self.base_dir / DEFAULT_MODEL_NAME)
        )).expanduser()
        self.voices_dir = Path(voices_dir or os.environ.get(
            "VOX_TTS_VOICES", str(self.base_dir / "voices")
        )).expanduser()
        self.data_dir = self.base_dir / "v6_gui_data"
        self.log_path = self.base_dir / "vox_v6_server.log"
        self.selection_path = self.base_dir / "v6_tts_selection.json"
        self.device = str(device or DEFAULT_DEVICE)
        configured_python = os.environ.get("VOX_TTS_PYTHON", "").strip()
        preferred_python = Path(r"D:\AI\F5Test\.venv\Scripts\python.exe")
        if python_exe:
            self.python_exe = python_exe
        elif configured_python:
            self.python_exe = configured_python
        elif preferred_python.is_file():
            # Match the environment used by the standalone Vox test launcher.
            self.python_exe = str(preferred_python)
        else:
            self.python_exe = sys.executable

        self.process: subprocess.Popen[Any] | None = None
        self.log_file = None
        self.base_url = ""
        self.secret = secrets.token_urlsafe(24)
        self.model_name = self.model_file.stem
        self.profiles: list[dict[str, Any]] = []
        self.profile_details: dict[str, dict[str, Any]] = {}
        self.selected_profile = ""
        self.selected_voice_id = ""
        self.status_message = "Vox ещё не запущен."
        self._started = False

    @property
    def profile_names(self) -> list[str]:
        return [
            str(row.get("file"))
            for row in self.profiles
            if row.get("file") and str(row.get("file")) in self.profile_details
        ]

    def _free_port(self) -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    def _read_log_tail(self) -> str:
        try:
            if self.log_path.is_file():
                lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                return "\n".join(lines[-35:])
        except OSError:
            pass
        return ""

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        stream: bool = False,
        timeout: float | tuple[float, float] = 15.0,
    ) -> requests.Response:
        if not self.base_url:
            raise VoxTTSError("Vox HTTP-сервер ещё не готов.")
        headers = {"Authorization": f"Bearer {self.secret}"}
        try:
            response = requests.request(
                method,
                self.base_url + path,
                headers=headers,
                json=payload,
                stream=stream,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            raise VoxTTSError(f"Не удалось связаться с Vox: {exc}") from exc

        if not response.ok:
            try:
                body = response.json()
                detail = body.get("error") or body.get("message") or body
            except ValueError:
                detail = response.text[:1200]
            response.close()
            raise VoxTTSError(f"Vox HTTP {response.status_code}: {detail}")
        return response

    def _json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        response = self._request(method, path, payload, timeout=(10, 600))
        try:
            data = response.json()
        except ValueError as exc:
            raise VoxTTSError(f"Vox вернул некорректный JSON для {path}.") from exc
        finally:
            response.close()
        if not isinstance(data, dict):
            raise VoxTTSError(f"Неожиданный ответ Vox для {path}.")
        return data

    def start(self) -> "VoxTTSClient":
        if self._started and self.process and self.process.poll() is None:
            return self

        if not Path(self.python_exe).is_file():
            raise VoxTTSError(f"Python не найден: {self.python_exe}")
        if not self.model_file.is_file():
            raise VoxTTSError(
                "Не найден файл Qwen3-TTS Q8:\n"
                f"{self.model_file}\n\n"
                "Проверь VOX_TTS_DIR или VOX_TTS_MODEL."
            )
        if not self.voices_dir.is_dir():
            raise VoxTTSError(
                "Не найдена папка голосовых профилей:\n"
                f"{self.voices_dir}\n"
                "Сохрани .tvoice-профиль из Vox Studio в эту папку."
            )

        self.data_dir.mkdir(parents=True, exist_ok=True)
        port = self._free_port()
        self.base_url = f"http://127.0.0.1:{port}"
        self.log_file = open(self.log_path, "w", encoding="utf-8", errors="replace")

        command = [
            self.python_exe, "-m", "vox", "web",
            "--models", str(self.model_file),
            "--voices", str(self.voices_dir),
            "--data", str(self.data_dir),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--device", self.device,
            "--secret", self.secret,
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        try:
            self.process = subprocess.Popen(
                command,
                cwd=str(self.base_dir),
                stdout=self.log_file,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=creationflags,
            )

            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise VoxTTSError(
                        "Vox завершился во время запуска.\n\n" + self._read_log_tail()
                    )
                try:
                    health = requests.get(self.base_url + "/health", timeout=1)
                    if health.status_code == 200:
                        break
                except requests.RequestException:
                    time.sleep(0.35)
            else:
                raise VoxTTSError(
                    "Vox не запустился за 60 секунд.\n\n" + self._read_log_tail()
                )

            models = self._json("GET", "/v1/models").get("models", [])
            if not any(row.get("name") == self.model_name for row in models if isinstance(row, dict)):
                raise VoxTTSError(f"Vox не обнаружил модель {self.model_name}.")

            loaded = self._json("POST", "/v1/models/load", {
                "name": self.model_name,
                "device": self.device,
            })
            if loaded.get("error"):
                raise VoxTTSError(str(loaded["error"]))

            self.refresh_profiles()
            self._started = True
            self.status_message = (
                f"Qwen3-TTS Q8 загружена на {self.device}; "
                f"голосовых профилей: {len(self.profile_names)}."
            )
            return self
        except Exception:
            self.close()
            raise

    def refresh_profiles(self) -> list[str]:
        rows = self._json("GET", "/v1/profiles").get("profiles", [])
        details: dict[str, dict[str, Any]] = {}
        valid_rows: list[dict[str, Any]] = []

        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            name = str(row.get("file") or "").strip()
            if not name:
                continue
            try:
                info = self._json("GET", f"/v1/profiles/{quote(name, safe='')}")
            except VoxTTSError as exc:
                print(f"[VOX] Не удалось прочитать профиль {name}: {exc}")
                continue
            if not isinstance(info.get("voices"), dict):
                continue
            details[name] = info
            valid_rows.append(row)

        self.profiles = valid_rows
        self.profile_details = details
        self._restore_selection()
        self.status_message = (
            f"Профилей загружено: {len(self.profile_names)}."
            if self.profile_names else
            f"В папке нет доступных .tvoice-профилей: {self.voices_dir}"
        )
        return self.profile_names

    def _restore_selection(self) -> None:
        saved: dict[str, Any] = {}
        try:
            saved = json.loads(self.selection_path.read_text(encoding="utf-8"))
            if not isinstance(saved, dict):
                saved = {}
        except (OSError, ValueError):
            saved = {}

        names = self.profile_names
        profile = str(saved.get("profile") or "")
        if profile not in names:
            profile = names[0] if names else ""

        voice_ids = self.get_voice_ids(profile)
        voice_id = str(saved.get("voice_id") or "")
        if voice_id not in voice_ids:
            default_voice = self.profile_details.get(profile, {}).get("default_voice")
            voice_id = default_voice if default_voice in voice_ids else (voice_ids[0] if voice_ids else "")

        self.selected_profile = profile
        self.selected_voice_id = voice_id
        if profile and voice_id:
            self.save_selection()

    def get_voice_ids(self, profile: str) -> list[str]:
        info = self.profile_details.get(str(profile), {})
        voices = info.get("voices", {})
        return list(voices.keys()) if isinstance(voices, dict) else []

    def set_selection(self, profile: str, voice_id: str) -> None:
        profile = str(profile or "").strip()
        voice_id = str(voice_id or "").strip()
        if profile not in self.profile_details:
            raise VoxTTSError(f"Неизвестный голосовой профиль: {profile or '(пусто)'}")
        voice_ids = self.get_voice_ids(profile)
        if voice_id not in voice_ids:
            raise VoxTTSError(f"Голос {voice_id or '(пусто)'} отсутствует в профиле {profile}.")
        self.selected_profile = profile
        self.selected_voice_id = voice_id
        self.save_selection()

    def save_selection(self) -> None:
        if not self.selected_profile or not self.selected_voice_id:
            return
        self.selection_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.selection_path.with_suffix(self.selection_path.suffix + ".tmp")
        payload = {
            "profile": self.selected_profile,
            "voice_id": self.selected_voice_id,
        }
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.selection_path)

    def synthesize_wav(
        self,
        text: str,
        output_path: str | Path,
        *,
        profile: str | None = None,
        voice_id: str | None = None,
        language: str = "russian",
    ) -> Path:
        text = str(text or "").strip()
        if not text:
            raise VoxTTSError("Для синтеза передан пустой текст.")
        selected_profile = str(profile or self.selected_profile)
        selected_voice = str(voice_id or self.selected_voice_id)
        if not selected_profile or not selected_voice:
            raise VoxTTSError(
                "Не выбран голосовой профиль. Открой настройки → ГОЛОС и выбери .tvoice-профиль."
            )

        response = self._request(
            "POST",
            "/v1/speak",
            {
                "text": text,
                "model": self.model_name,
                "profile": selected_profile,
                "voice_id": selected_voice,
                "language": language,
                "format": "pcm16",
            },
            stream=True,
            timeout=(15, 600),
        )
        sample_rate = int(response.headers.get("X-Vox-Sample-Rate", "24000"))
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        bytes_written = 0
        pending = b""

        try:
            with wave.open(str(target), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    pending += chunk
                    usable = len(pending) - (len(pending) % 2)
                    if usable:
                        wav_file.writeframesraw(pending[:usable])
                        bytes_written += usable
                        pending = pending[usable:]
                if pending:
                    raise VoxTTSError("Vox вернул неполный PCM16-кадр.")
            if bytes_written <= 0:
                raise VoxTTSError("Vox завершил синтез, но не вернул аудиоданные.")
        except Exception:
            target.unlink(missing_ok=True)
            raise
        finally:
            response.close()

        return target

    def close(self) -> None:
        self._started = False
        process = self.process
        self.process = None
        if process and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=5)
            except Exception:
                try:
                    process.kill()
                    process.wait(timeout=3)
                except Exception:
                    pass
        if self.log_file:
            try:
                self.log_file.close()
            except Exception:
                pass
            self.log_file = None
        self.base_url = ""
