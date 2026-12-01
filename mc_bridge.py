import requests
import time
import threading

MC_API = "http://localhost:3000"
_LAST_SERVER_NAMESPACE = ""
_MC_EVENT_LOCK = threading.RLock()
_MC_EVENT_SESSION = None
_MC_EVENT_CURSOR = 0

def mc_command(action: str, target: str = "") -> dict:
    try:
        r = requests.post(f"{MC_API}/command", json={"action": action, "target": target}, timeout=30)
        return r.json()
    except Exception as e:
        return {"ok": False, "error": str(e)}

def mc_state() -> dict:
    global _LAST_SERVER_NAMESPACE
    try:
        r = requests.get(f"{MC_API}/state", timeout=3)
        state = r.json()
        _LAST_SERVER_NAMESPACE = (
            str(state.get("server_namespace") or "")
            if state.get("connected") else ""
        )
        return state
    except Exception:
        _LAST_SERVER_NAMESPACE = ""
        return {"connected": False}



def mc_reset_event_cursor() -> None:
    """Treat the next successful poll as a fresh bridge observation."""
    global _MC_EVENT_SESSION, _MC_EVENT_CURSOR
    with _MC_EVENT_LOCK:
        _MC_EVENT_SESSION = None
        _MC_EVENT_CURSOR = 0


def mc_experience_events(limit: int = 50, *, replay_on_start: bool = False) -> dict:
    """Fetch bounded gameplay outcome events without repeating prior cursors."""
    global _MC_EVENT_SESSION, _MC_EVENT_CURSOR
    with _MC_EVENT_LOCK:
        params = {"limit": max(1, min(int(limit), 100))}
        if _MC_EVENT_SESSION is None:
            # Replay only when a durable receipt store already exists; old IDs
            # will be filtered by PersonalMemoryStore before reaching the model.
            params["after"] = "0" if replay_on_start else "latest"
        else:
            params["session_id"] = _MC_EVENT_SESSION
            params["after"] = str(_MC_EVENT_CURSOR)
        try:
            response = requests.get(f"{MC_API}/events", params=params, timeout=3)
            response.raise_for_status()
            payload = response.json()
            session_id = str(payload.get("journal_id") or payload.get("session_id") or "")
            if not session_id:
                return {"events": [], "overflow": False, "session_id": ""}
            events = payload.get("events", [])
            if not isinstance(events, list):
                events = []
            _MC_EVENT_SESSION = session_id
            try:
                _MC_EVENT_CURSOR = max(
                    _MC_EVENT_CURSOR if params.get("session_id") == session_id else 0,
                    int(payload.get("next_cursor", _MC_EVENT_CURSOR) or 0),
                )
            except (TypeError, ValueError):
                pass
            return {
                "events": [item for item in events if isinstance(item, dict)],
                "overflow": bool(payload.get("overflow", False)),
                "session_id": session_id,
                "latest_cursor": int(payload.get("latest_cursor", 0) or 0),
                "next_cursor": _MC_EVENT_CURSOR,
            }
        except Exception as error:
            return {
                "events": [],
                "overflow": False,
                "session_id": _MC_EVENT_SESSION or "",
                "error": type(error).__name__,
            }

def mc_server_namespace() -> str:
    """Namespace from the most recent mc_state() response; no extra HTTP call."""
    return _LAST_SERVER_NAMESPACE

def mc_is_connected() -> bool:
    return mc_state().get("connected", False)

def mc_get_danger() -> list:
    state = mc_state()
    if not state.get("connected"):
        return []
    mobs = state.get("mobs", [])
    danger = []
    for m in mobs:
        if m.get("distance", 999) < 8:
            danger.append(m)
    return danger

def mc_sleep() -> dict:
    return mc_command("sleep")

def mc_wake() -> dict:
    return mc_command("wake")

def mc_interact(block_name: str) -> dict:
    return mc_command("interact", block_name)

def mc_craft(item_name: str, count: int = 1) -> dict:
    return mc_command("craft", f"{item_name}:{count}")

def mc_blocks() -> dict:
    return mc_command("blocks")

def mc_context_for_prompt() -> str:
    state = mc_state()
    if not state.get("connected"):
        return ""

    parts = []
    namespace = state.get("server_namespace")
    if namespace:
        parts.append(f"Среда: {namespace}.")
    players = state.get("players", [])
    player_names = [
        str(item.get("name") or "").strip()
        for item in players
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    ]
    if player_names:
        parts.append("Игроки онлайн: " + ", ".join(player_names[:12]) + ".")
    parts.append(f"Твой HP: {state.get('health', '?')}, голод: {state.get('food', '?')}.")
    p = state.get('pos', {})
    parts.append(f"Ты на координатах X:{p.get('x','?')} Y:{p.get('y','?')} Z:{p.get('z','?')}.")

    mode = state.get('mode', 'idle')
    parts.append(f"Текущий режим: {mode}.")

    if state.get('is_mining'):
        parts.append("Сейчас добываю ресурсы.")

    if state.get('hunger_warning'):
        parts.append("Ты очень голодна, еды нет, ты можешь умереть.")

    mobs = state.get("mobs", [])
    if mobs:
        mob_str = ", ".join([f"{m['name']}({m['distance']}б)" for m in mobs[:4]])
        parts.append(f"Рядом: {mob_str}.")

    blocks = state.get("blocks", [])
    if blocks:
        block_str = ", ".join([f"{b['name']}({b['distance']}б)" for b in blocks[:8]])
        parts.append(f"Блоки рядом: {block_str}.")

    inv = state.get("inventory", [])
    if inv:
        parts.append(f"В инвентаре: {', '.join(inv[:5])}.")

    return "\n".join(parts)