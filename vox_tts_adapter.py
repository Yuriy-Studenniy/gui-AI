from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import queue
import re
import secrets
import socket
import struct
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from urllib.parse import quote, urlsplit
from typing import Any

import requests



DEFAULT_VOX_DIR = Path(os.environ.get("VOX_TTS_DIR", r"D:\AI\VoxTest"))
# Lower-latency default; keep 1.7B available through VOX_TTS_MODEL when needed.
DEFAULT_MODEL_NAME = "Qwen3-TTS-0.6B-Base-Q8.tmod"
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


_SENTENCE_ABBREVIATIONS = {
    "т.", "т.д.", "т.п.", "т.е.", "г.", "ул.", "д.", "им.", "см.", "ст.", "др.", "проф.",
}


def split_tts_text(text: str, max_sentences: int = 2) -> list[str]:
    """Split a finished LLM reply into chunks of up to two complete sentences."""
    source = str(text or "").strip()
    if not source:
        return []

    sentences: list[str] = []
    start = 0
    index = 0
    closing = "\"'»”’)]}"

    while index < len(source):
        char = source[index]
        if char in ".!?…":
            end = index + 1
            while end < len(source) and source[end] in ".!?…":
                end += 1
            while end < len(source) and source[end] in closing:
                end += 1

            at_boundary = end == len(source) or source[end].isspace()
            prefix = source[start:index + 1].lower().rstrip()
            last_token = re.search(r"[\w.]+$", prefix)
            abbreviation = bool(last_token and last_token.group(0) in _SENTENCE_ABBREVIATIONS)

            # A dot inside a decimal or abbreviation is not a sentence boundary.
            decimal_dot = (
                char == "."
                and index > 0
                and index + 1 < len(source)
                and source[index - 1].isdigit()
                and source[index + 1].isdigit()
            )
            if at_boundary and not abbreviation and not decimal_dot:
                piece = source[start:end].strip()
                if piece:
                    sentences.append(piece)
                start = end
                while start < len(source) and source[start].isspace():
                    start += 1
                index = start
                continue
            index = end
            continue

        # A line break is also a safe boundary for paragraphs and list items.
        if char == "\n":
            piece = source[start:index].strip()
            if piece:
                sentences.append(piece)
            start = index + 1
            while start < len(source) and source[start] in "\r\n":
                start += 1
            index = start
            continue
        index += 1

    tail = source[start:].strip()
    if tail:
        sentences.append(tail)

    group_size = max(1, int(max_sentences))
    return [
        " ".join(sentences[offset:offset + group_size])
        for offset in range(0, len(sentences), group_size)
    ]


class _WebSocketClosed(OSError):
    """Raised when a local Vox Duplex WebSocket closes."""


class _DuplexUnavailable(VoxTTSError):
    """Raised only when the server does not expose a usable Duplex endpoint."""


class _LocalWebSocket:
    """Small RFC 6455 client using only Python's standard library."""

    _GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
    _MAX_MESSAGE = 128 << 20

    def __init__(self, url: str, timeout: float = 15.0) -> None:
        parsed = urlsplit(url)
        if parsed.scheme != "ws" or not parsed.hostname:
            raise VoxTTSError("Для Vox Duplex ожидался локальный адрес ws://.")

        port = parsed.port or 80
        self._socket = socket.create_connection((parsed.hostname, port), timeout=timeout)
        self._socket.settimeout(timeout)
        self._buffer = bytearray()
        self._send_lock = threading.Lock()
        self._closed = False

        key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        host = parsed.netloc
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        ).encode("ascii")
        try:
            self._socket.sendall(request)
            response = bytearray()
            while b"\r\n\r\n" not in response:
                block = self._socket.recv(4096)
                if not block:
                    raise _WebSocketClosed("Vox закрыл соединение во время WebSocket handshake.")
                response.extend(block)
                if len(response) > 65536:
                    raise VoxTTSError("Слишком большой HTTP-заголовок WebSocket от Vox.")

            header, remainder = bytes(response).split(b"\r\n\r\n", 1)
            lines = header.decode("latin-1").split("\r\n")
            if not lines or " 101 " not in f" {lines[0]} ":
                raise _DuplexUnavailable(f"Vox отклонил WebSocket: {lines[0] if lines else 'нет ответа'}")
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    name, value = line.split(":", 1)
                    headers[name.strip().lower()] = value.strip()
            expected = base64.b64encode(
                hashlib.sha1(key.encode("ascii") + self._GUID).digest()
            ).decode("ascii")
            if headers.get("sec-websocket-accept") != expected:
                raise _DuplexUnavailable("Vox вернул некорректный Sec-WebSocket-Accept.")
            self._buffer.extend(remainder)
            self._socket.settimeout(None)
        except Exception:
            self._socket.close()
            raise

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self._closed and opcode != 0x8:
            raise _WebSocketClosed("WebSocket уже закрыт.")
        mask = secrets.token_bytes(4)
        size = len(payload)
        first = bytes((0x80 | (opcode & 0x0F),))
        if size < 126:
            header = first + bytes((0x80 | size,))
        elif size < 65536:
            header = first + bytes((0x80 | 126,)) + struct.pack(">H", size)
        else:
            header = first + bytes((0x80 | 127,)) + struct.pack(">Q", size)
        masked = bytes(value ^ mask[index & 3] for index, value in enumerate(payload))
        with self._send_lock:
            self._socket.sendall(header + mask + masked)

    def send_json(self, payload: dict[str, Any]) -> None:
        self._send_frame(
            0x1,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        )

    def _read_exact(self, size: int) -> bytes:
        while len(self._buffer) < size:
            block = self._socket.recv(max(4096, size - len(self._buffer)))
            if not block:
                raise _WebSocketClosed("Соединение с Vox Duplex закрыто.")
            self._buffer.extend(block)
        result = bytes(self._buffer[:size])
        del self._buffer[:size]
        return result

    def recv_message(self) -> tuple[str, bytes]:
        message_opcode: int | None = None
        payload = bytearray()

        while True:
            first, second = self._read_exact(2)
            final = bool(first & 0x80)
            opcode = first & 0x0F
            if first & 0x70:
                raise VoxTTSError("Vox использовал неподдерживаемое WebSocket-расширение.")

            masked = bool(second & 0x80)
            size = second & 0x7F
            if size == 126:
                size = struct.unpack(">H", self._read_exact(2))[0]
            elif size == 127:
                size = struct.unpack(">Q", self._read_exact(8))[0]
            if size > self._MAX_MESSAGE:
                raise VoxTTSError("Vox прислал слишком большой WebSocket-кадр.")

            mask = self._read_exact(4) if masked else b""
            frame = self._read_exact(size) if size else b""
            if mask:
                frame = bytes(value ^ mask[index & 3] for index, value in enumerate(frame))

            if opcode == 0x9:  # ping
                self._send_frame(0xA, frame)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x8:
                raise _WebSocketClosed("Vox завершил WebSocket-сессию.")
            if opcode in (0x1, 0x2):
                if message_opcode is not None:
                    raise VoxTTSError("Некорректная фрагментация WebSocket от Vox.")
                message_opcode = opcode
                payload = bytearray(frame)
            elif opcode == 0x0:
                if message_opcode is None:
                    raise VoxTTSError("Получен WebSocket continuation без начального кадра.")
                payload.extend(frame)
            else:
                raise VoxTTSError(f"Неизвестный WebSocket opcode: {opcode}")

            if len(payload) > self._MAX_MESSAGE:
                raise VoxTTSError("Vox прислал слишком большое WebSocket-сообщение.")
            if final:
                kind = "text" if message_opcode == 0x1 else "binary"
                return kind, bytes(payload)

    def close(self) -> None:
        if not self._closed:
            try:
                self._send_frame(0x8, struct.pack(">H", 1000))
            except OSError:
                pass
            self._closed = True
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._socket.close()
        except OSError:
            pass


class _PCM16OutputQueue:
    """Continuously plays incoming mono PCM16 frames through sounddevice."""

    def __init__(
        self,
        sample_rate: int,
        sounddevice_module=None,
        *,
        blocksize: int = 1024,
        initial_buffer_ms: int = 100,
    ) -> None:
        try:
            import numpy as np
            if sounddevice_module is None:
                import sounddevice as sounddevice_module
        except ImportError as exc:
            raise VoxTTSError(
                "Для потокового воспроизведения нужен установленный sounddevice."
            ) from exc

        self._np = np
        self._sd = sounddevice_module
        self.sample_rate = int(sample_rate)
        self._queue: queue.Queue[bytes] = queue.Queue()
        self._input_done = threading.Event()
        self._drained = threading.Event()
        self._started_event = threading.Event()
        self._state_lock = threading.Lock()
        self._started = False
        self._closed = False
        self._received_samples = 0
        self._start_threshold = max(1, self.sample_rate * max(0, int(initial_buffer_ms)) // 1000)
        self._current = None
        self._current_offset = 0
        self._pending_byte = b""

        self._blocksize = int(blocksize)
        # Do not open the audio device until Vox has actually generated PCM.
        # This lets synthesis start first; an audio-device issue must not prevent
        # the text from ever reaching the TTS engine.
        self._stream = None

    def _start_stream(self) -> None:
        # sounddevice.OutputStream starts when constructed. Create it lazily,
        # only after the first PCM buffer has arrived from Vox.
        with self._state_lock:
            if self._started or self._closed:
                return
            self._started = True
        try:
            self._stream = self._sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self._blocksize,
                callback=self._callback,
            )
            self._started_event.set()
        except Exception as exc:
            with self._state_lock:
                self._started = False
            raise VoxTTSError(
                f"Vox уже начал отдавать аудио, но не удалось открыть выход "
                f"{self.sample_rate} Гц: {exc}"
            ) from exc

    def push(self, data: bytes) -> None:
        if not data:
            return
        with self._state_lock:
            if self._closed:
                return

        payload = self._pending_byte + bytes(data)
        self._pending_byte = payload[-1:] if len(payload) % 2 else b""
        if self._pending_byte:
            payload = payload[:-1]
        if not payload:
            return

        samples = len(payload) // 2
        self._queue.put(payload)
        with self._state_lock:
            self._received_samples += samples
            should_start = self._received_samples >= self._start_threshold
        if should_start:
            self._start_stream()

    def _callback(self, outdata, frames, _time_info, _status) -> None:
        outdata.fill(0)
        # The OutputStream is already running, but do not consume queued PCM
        # until the initial buffer threshold (or end-of-input) is reached.
        if not self._started_event.is_set():
            return
        filled = 0

        while filled < frames:
            if self._current is None:
                try:
                    raw = self._queue.get_nowait()
                except queue.Empty:
                    if self._input_done.is_set():
                        self._drained.set()
                        raise self._sd.CallbackStop
                    break
                self._current = self._np.frombuffer(raw, dtype="<i2")
                self._current_offset = 0

            available = len(self._current) - self._current_offset
            take = min(frames - filled, available)
            if take <= 0:
                self._queue.task_done()
                self._current = None
                self._current_offset = 0
                continue

            outdata[filled:filled + take, 0] = self._current[
                self._current_offset:self._current_offset + take
            ]
            filled += take
            self._current_offset += take

            if self._current_offset >= len(self._current):
                self._queue.task_done()
                self._current = None
                self._current_offset = 0

    def finish_input(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            if self._pending_byte:
                raise VoxTTSError("Vox вернул неполный PCM16-сэмпл.")
            received = self._received_samples
        self._input_done.set()

        if received:
            self._start_stream()
            while not self._drained.wait(0.1):
                with self._state_lock:
                    if self._closed:
                        return
                if not getattr(self._stream, "active", True):
                    raise VoxTTSError("Аудиовыход остановился до окончания воспроизведения.")
            try:
                if self._stream is not None:
                    self._stream.stop()
            except Exception:
                pass

        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        try:
            if self._stream is not None:
                self._stream.close()
        except Exception:
            pass

    def abort(self) -> None:
        self._input_done.set()
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        # The stream may still be unopened if Vox was cancelled before
        # returning its first audio frame.
        try:
            if self._stream is not None:
                self._stream.abort()
        except Exception:
            pass
        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break
        try:
            if self._stream is not None:
                self._stream.close()
        except Exception:
            pass


class _PygamePCMStreamPlayer:
    """Buffers incoming PCM frames and plays them as short WAV clips via one Pygame channel."""

    def __init__(
        self,
        mixer,
        sample_rate: int,
        channel,
        *,
        segment_ms: int = 500,
        initial_buffer_ms: int = 1100,
    ) -> None:
        self._mixer = mixer
        self.sample_rate = int(sample_rate)
        self._channel = channel
        self._segment_samples = max(1, self.sample_rate * int(segment_ms) // 1000)
        self._segment_bytes = self._segment_samples * 2
        self._initial_samples = max(1, self.sample_rate * int(initial_buffer_ms) // 1000)
        self._queue: queue.Queue[tuple[Any, int]] = queue.Queue()
        self._pending = bytearray()
        self._pending_byte = b""
        self._queued_samples = 0
        self._queued_lock = threading.Lock()
        self._play_event = threading.Event()
        self._input_done = threading.Event()
        self._cancel = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(
            target=self._play_loop,
            name="v6-vox-pygame-stream",
            daemon=True,
        )
        self._thread.start()

    def _make_sound(self, pcm: bytes):
        if not pcm or len(pcm) % 2:
            raise VoxTTSError("Vox вернул некорректный PCM16-фрагмент.")
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(pcm)
        wav_buffer.seek(0)
        try:
            return self._mixer.Sound(file=wav_buffer)
        except Exception as exc:
            raise VoxTTSError(f"Не удалось подготовить PCM-фрагмент для Pygame: {exc}") from exc

    def _enqueue_pcm(self, pcm: bytes) -> None:
        if not pcm:
            return
        sound = self._make_sound(pcm)
        samples = len(pcm) // 2
        with self._queued_lock:
            self._queued_samples += samples
            should_start = self._queued_samples >= self._initial_samples
        self._queue.put((sound, samples))
        if should_start:
            self._play_event.set()

    def push(self, data: bytes) -> None:
        if not data or self._cancel.is_set():
            return
        payload = self._pending_byte + bytes(data)
        usable = len(payload) - (len(payload) % 2)
        self._pending_byte = payload[usable:]
        if usable:
            self._pending.extend(payload[:usable])
        while len(self._pending) >= self._segment_bytes:
            pcm = bytes(self._pending[:self._segment_bytes])
            del self._pending[:self._segment_bytes]
            self._enqueue_pcm(pcm)

    def finish_input(self) -> None:
        if self._pending_byte:
            raise VoxTTSError("Vox завершил Duplex с неполным PCM16-сэмплом.")
        if self._pending:
            pcm = bytes(self._pending)
            self._pending.clear()
            self._enqueue_pcm(pcm)
        self._input_done.set()
        # A short reply may not fill the initial buffer; do not hold it hostage.
        self._play_event.set()

    def _play_loop(self) -> None:
        self._play_event.wait()
        while not self._cancel.is_set():
            try:
                sound, samples = self._queue.get(timeout=0.05)
            except queue.Empty:
                if self._input_done.is_set():
                    return
                continue
            try:
                self._channel.play(sound)
                while self._channel.get_busy():
                    if self._cancel.wait(0.01):
                        return
            except Exception as exc:
                self._error = exc
                self._cancel.set()
                return
            finally:
                with self._queued_lock:
                    self._queued_samples = max(0, self._queued_samples - samples)

    def wait(self) -> None:
        self._thread.join()
        if self._error is not None:
            raise VoxTTSError(f"Ошибка потокового воспроизведения Pygame: {self._error}") from self._error

    def abort(self) -> None:
        self._cancel.set()
        self._play_event.set()
        try:
            self._channel.stop()
        except Exception:
            pass
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)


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
        self._stream_lock = threading.Lock()
        self._active_websocket: _LocalWebSocket | None = None
        self._active_player: _PygamePCMStreamPlayer | None = None
        self._active_channel = None
        self._active_response: requests.Response | None = None
        self._active_cancel: threading.Event | None = None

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

        # Create the log before validating paths. Previously path errors happened
        # before the log was opened, leaving an empty file and hiding the cause.
        try:
            self.base_dir.mkdir(parents=True, exist_ok=True)
            self.log_file = open(self.log_path, "w", encoding="utf-8", errors="replace")
        except OSError as exc:
            raise VoxTTSError(
                f"Не удалось создать журнал запуска Vox {self.log_path}: {exc}"
            ) from exc

        def log_startup(message: str) -> None:
            try:
                if self.log_file:
                    self.log_file.write(str(message).rstrip() + "\n")
                    self.log_file.flush()
            except OSError:
                pass

        log_startup("=== V6 Vox startup diagnostics ===")
        log_startup(f"Working directory: {self.base_dir}")
        log_startup(f"Python executable: {self.python_exe}")
        log_startup(f"Python exists: {Path(self.python_exe).is_file()}")
        log_startup(f"Model file: {self.model_file}")
        log_startup(f"Model exists: {self.model_file.is_file()}")
        log_startup(f"Voices directory: {self.voices_dir}")
        log_startup(f"Voices directory exists: {self.voices_dir.is_dir()}")
        log_startup(f"Device: {self.device}")
        log_startup(f"Model name: {self.model_name}")

        try:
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
            log_startup(f"Launching Vox on {self.base_url}")
            log_startup("Command: python -m vox web [model/voices/data arguments omitted]")
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

            self.process = subprocess.Popen(
                command,
                cwd=str(self.base_dir),
                stdout=self.log_file,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=creationflags,
            )
            log_startup(f"Vox process started; PID={self.process.pid}")

            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise VoxTTSError(
                        "Vox завершился во время запуска.\n\n" + self._read_log_tail()
                    )
                try:
                    health = requests.get(self.base_url + "/health", timeout=1)
                    if health.status_code == 200:
                        health.close()
                        log_startup("Health check: OK")
                        break
                    health.close()
                except requests.RequestException:
                    time.sleep(0.35)
            else:
                raise VoxTTSError(
                    "Vox не запустился за 60 секунд.\n\n" + self._read_log_tail()
                )

            models = self._json("GET", "/v1/models").get("models", [])
            if not any(row.get("name") == self.model_name for row in models if isinstance(row, dict)):
                raise VoxTTSError(f"Vox не обнаружил модель {self.model_name}.")

            log_startup(f"Loading model {self.model_name} on {self.device}")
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
            log_startup(f"Vox ready. Profiles: {len(self.profile_names)}")
            return self
        except Exception as exc:
            log_startup(f"STARTUP ERROR: {type(exc).__name__}: {exc}")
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

    def stream_speak(
        self,
        text: str,
        *,
        sounddevice_module=None,
        pygame_module=None,
        max_sentences_per_chunk: int = 2,
    ) -> None:
        """Speak a completed LLM reply through one Vox Duplex session.

        The LLM finishes first. The whole answer is then submitted to one
        persistent model/voice session; PCM frames are buffered and played
        through V6's existing Pygame mixer. HTTP chunking remains as a
        compatibility fallback for older Vox builds without /v1/duplex.
        sounddevice_module and max_sentences_per_chunk remain accepted for
        compatibility with older callers.
        """
        clean_text = str(text or "").strip()
        if not clean_text:
            return
        if not self._started or not self.process or self.process.poll() is not None:
            self.start()

        profile = str(self.selected_profile or "").strip()
        voice_id = str(self.selected_voice_id or "").strip()
        if not profile or not voice_id:
            raise VoxTTSError(
                "Не выбран голосовой профиль Vox. Открой настройки → ГОЛОС и выбери профиль и голос."
            )

        if pygame_module is None:
            try:
                import pygame as pygame_module
            except ImportError as exc:
                raise VoxTTSError(
                    "Для воспроизведения сегментов нужен pygame, используемый аудиосистемой V6."
                ) from exc

        mixer = getattr(pygame_module, "mixer", None)
        if mixer is None or not mixer.get_init():
            raise VoxTTSError(
                "Аудиомикшер pygame не инициализирован. Проверь запуск аудиосистемы V6."
            )

        try:
            self._stream_speak_duplex(clean_text, profile, voice_id, mixer)
        except _DuplexUnavailable as exc:
            print(f"[VOX] Duplex endpoint недоступен ({exc}); переключаюсь на HTTP-режим.")
            self._stream_speak_http(clean_text, mixer, max_sentences_per_chunk)

    def _stream_speak_duplex(
        self,
        clean_text: str,
        profile: str,
        voice_id: str,
        mixer,
    ) -> None:
        channel_count = max(1, int(mixer.get_num_channels()))
        channel = mixer.Channel(channel_count - 1)
        cancel_event = threading.Event()
        websocket = None
        player = None
        playback_completed = False
        received_bytes = 0

        with self._stream_lock:
            self._active_websocket = None
            self._active_player = None
            self._active_channel = channel
            self._active_response = None
            self._active_cancel = cancel_event

        try:
            parsed = urlsplit(self.base_url)
            ws_scheme = "wss" if parsed.scheme == "https" else "ws"
            ws_url = (
                f"{ws_scheme}://{parsed.netloc}/v1/duplex"
                f"?token={quote(self.secret, safe='')}&model={quote(self.model_name, safe='')}"
            )
            try:
                websocket = _LocalWebSocket(ws_url)
            except (OSError, _DuplexUnavailable) as exc:
                raise _DuplexUnavailable(f"не удалось открыть /v1/duplex: {exc}") from exc

            with self._stream_lock:
                self._active_websocket = websocket
            if cancel_event.is_set():
                return

            # Manual commit gives the model the complete finished reply as one
            # utterance. It still emits audio frames incrementally from this
            # single session, with one seed and one selected voice.
            websocket.send_json({
                "type": "start",
                "voice": f"{profile}:{voice_id}",
                "format": "pcm16",
                "commit": "manual",
                "idle_ms": 0,
                "utterance_gap_ms": 0,
                "on_conflict": "keep",
                "language": "russian",
                "seed": secrets.randbits(32) or 1,
            })

            try:
                kind, raw = websocket.recv_message()
            except _WebSocketClosed as exc:
                if cancel_event.is_set():
                    return
                raise VoxTTSError(f"Vox закрыл Duplex до подтверждения готовности: {exc}") from exc

            if kind != "text":
                raise VoxTTSError("Vox Duplex прислал аудио до сообщения ready.")
            try:
                ready = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise VoxTTSError(f"Vox прислал некорректный ответ ready: {exc}") from exc
            if ready.get("type") == "error":
                raise VoxTTSError(f"Vox Duplex: {ready.get('message', 'неизвестная ошибка')}")
            if ready.get("type") != "ready":
                raise VoxTTSError(f"Vox Duplex ожидался ready, получено: {ready.get('type')!r}")

            sample_rate = int(ready.get("sample_rate") or 24000)
            player = _PygamePCMStreamPlayer(
                mixer,
                sample_rate,
                channel,
                segment_ms=500,
                initial_buffer_ms=1100,
            )
            with self._stream_lock:
                self._active_player = player

            print(
                f"[VOX] Duplex готов: один сеанс на весь ответ, "
                f"{len(clean_text)} символов, {sample_rate} Гц."
            )
            if cancel_event.is_set():
                return

            websocket.send_json({"type": "text", "text": clean_text})
            websocket.send_json({"type": "end"})

            server_done = False
            while not cancel_event.is_set():
                try:
                    kind, payload = websocket.recv_message()
                except _WebSocketClosed as exc:
                    if cancel_event.is_set():
                        break
                    raise VoxTTSError(f"Соединение с Vox Duplex оборвалось: {exc}") from exc

                if kind == "binary":
                    if payload:
                        player.push(payload)
                        received_bytes += len(payload)
                    continue

                try:
                    event = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    raise VoxTTSError(f"Vox прислал некорректное Duplex-событие: {exc}") from exc

                event_type = event.get("type")
                if event_type == "error":
                    raise VoxTTSError(f"Vox Duplex: {event.get('message', 'ошибка генерации')}")
                if event_type == "done":
                    server_done = True
                    stats = event.get("stats") or {}
                    print(f"[VOX] Duplex завершил генерацию; статистика: {stats}")
                    break

            if cancel_event.is_set():
                return
            if not server_done:
                raise VoxTTSError("Vox Duplex завершил соединение без события done.")
            if received_bytes <= 0:
                raise VoxTTSError("Vox Duplex завершил генерацию, но не вернул аудиоданные.")

            player.finish_input()
            player.wait()
            if cancel_event.is_set():
                return
            playback_completed = True
            audio_seconds = received_bytes / 2 / sample_rate
            print(
                f"[VOX] Duplex-озвучка завершена: {audio_seconds:.1f} с аудио, "
                f"{received_bytes} байт PCM; одна сессия."
            )
        finally:
            if websocket is not None:
                websocket.close()
            if player is not None and not playback_completed:
                player.abort()
            with self._stream_lock:
                self._active_websocket = None
                self._active_player = None
                self._active_channel = None
                self._active_response = None
                if self._active_cancel is cancel_event:
                    self._active_cancel = None

    def _stream_speak_http(self, clean_text: str, mixer, max_sentences_per_chunk: int) -> None:
        """Compatibility path for Vox builds that predate the Duplex endpoint."""
        profile = str(self.selected_profile or "").strip()
        voice_id = str(self.selected_voice_id or "").strip()
        chunks = split_tts_text(clean_text, max_sentences=max_sentences_per_chunk)
        if not chunks:
            return

        channel_count = max(1, int(mixer.get_num_channels()))
        channel = mixer.Channel(channel_count - 1)
        cancel_event = threading.Event()
        received_bytes = 0
        sounds = []

        with self._stream_lock:
            self._active_websocket = None
            self._active_player = None
            self._active_channel = channel
            self._active_response = None
            self._active_cancel = cancel_event

        try:
            for chunk_index, chunk_text in enumerate(chunks, start=1):
                if cancel_event.is_set():
                    break

                print(f"[VOX] HTTP fallback: синтез фрагмента {chunk_index}/{len(chunks)}...")
                response = self._request(
                    "POST",
                    "/v1/speak",
                    {
                        "text": chunk_text,
                        "model": self.model_name,
                        "profile": profile,
                        "voice_id": voice_id,
                        "language": "russian",
                        "format": "pcm16",
                    },
                    stream=True,
                    timeout=(15, 600),
                )
                with self._stream_lock:
                    self._active_response = response

                try:
                    sample_rate = int(response.headers.get("X-Vox-Sample-Rate", "24000"))
                    pcm_data = bytearray()
                    for audio_block in response.iter_content(chunk_size=64 * 1024):
                        if cancel_event.is_set():
                            break
                        if audio_block:
                            pcm_data.extend(audio_block)
                finally:
                    response.close()
                    with self._stream_lock:
                        if self._active_response is response:
                            self._active_response = None

                if cancel_event.is_set():
                    break
                if not pcm_data:
                    raise VoxTTSError(
                        f"Vox не вернул аудиоданные для фрагмента {chunk_index}/{len(chunks)}."
                    )
                if len(pcm_data) % 2:
                    raise VoxTTSError(
                        f"Vox вернул неполный PCM16-сэмпл во фрагменте {chunk_index}/{len(chunks)}."
                    )

                wav_buffer = io.BytesIO()
                with wave.open(wav_buffer, "wb") as wav_file:
                    wav_file.setnchannels(1)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(sample_rate)
                    wav_file.writeframes(pcm_data)
                wav_buffer.seek(0)
                try:
                    sound = mixer.Sound(file=wav_buffer)
                except Exception as exc:
                    raise VoxTTSError(
                        f"Не удалось подготовить аудио фрагмента {chunk_index}: {exc}"
                    ) from exc

                while channel.get_busy():
                    if cancel_event.wait(0.025):
                        break
                if cancel_event.is_set():
                    break

                try:
                    channel.play(sound)
                except Exception as exc:
                    raise VoxTTSError(
                        f"Не удалось воспроизвести фрагмент {chunk_index} через pygame: {exc}"
                    ) from exc

                sounds.append(sound)
                received_bytes += len(pcm_data)
                duration = getattr(sound, "get_length", lambda: 0.0)()
                print(
                    f"[VOX] HTTP fallback: фрагмент {chunk_index}/{len(chunks)} запущен; "
                    f"{len(pcm_data)} байт PCM, примерно {duration:.1f} с."
                )

            if cancel_event.is_set():
                try:
                    channel.stop()
                except Exception:
                    pass
                return

            if not sounds or received_bytes <= 0:
                raise VoxTTSError("Vox завершил синтез, но не вернул аудиоданные.")

            while channel.get_busy():
                if cancel_event.wait(0.025):
                    break
            if cancel_event.is_set():
                try:
                    channel.stop()
                except Exception:
                    pass
                return

            print(f"[VOX] HTTP fallback: озвучка завершена; получено {received_bytes} байт PCM.")
        except BaseException:
            if cancel_event.is_set():
                try:
                    channel.stop()
                except Exception:
                    pass
            raise
        finally:
            with self._stream_lock:
                self._active_websocket = None
                self._active_player = None
                self._active_channel = None
                self._active_response = None
                if self._active_cancel is cancel_event:
                    self._active_cancel = None

    def stop_streaming(self) -> None:
        """Interrupt the active HTTP request and stop the dedicated Pygame channel."""
        with self._stream_lock:
            websocket = self._active_websocket
            response = self._active_response
            player = self._active_player
            channel = self._active_channel
            cancel_event = self._active_cancel

        if cancel_event is not None:
            cancel_event.set()
        if response is not None:
            try:
                response.close()
            except Exception:
                pass
        if websocket is not None:
            websocket.close()
        if player is not None:
            player.abort()
        if channel is not None:
            try:
                channel.stop()
            except Exception:
                pass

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
        self.stop_streaming()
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
