# bot.py — Matrix + LM Studio (with auto-join + E2EE + verbose logging)

import asyncio
import json
import os
import re
import logging
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv
from nio import (
    AsyncClient,
    LoginResponse,
    MatrixRoom,
    RoomMessageText,
    RoomMessageMedia,
    InviteMemberEvent,
    MegolmEvent,              # decrypted encrypted message
    RoomEncryptionEvent,       # raw encrypted (for debugging)
    JoinError,
    AsyncClientConfig,
    GroupSessionStore
)
try:
    from nio.store.database import DefaultStore, SqliteStore, SqliteMemoryStore
except ImportError:
    # Fallback: at minimum, DefaultStore should exist; alias if others are missing
    from nio.store.database import DefaultStore
    SqliteStore = DefaultStore
    SqliteMemoryStore = None

# AsyncClientConfig name differs across versions
try:
    from nio import AsyncClientConfig
except ImportError:
    from nio import ClientConfig as AsyncClientConfig 

# -----------------------------------------------------------------------------
# Logging (turn up to DEBUG while diagnosing)
# -----------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("matrix-bot")
log.setLevel(logging.DEBUG)

# -----------------------------------------------------------------------------
# Config / env
# -----------------------------------------------------------------------------
load_dotenv()

HOMESERVER   = os.getenv("MATRIX_HOMESERVER", "http://localhost:8008")
USER_ID      = os.getenv("MATRIX_USER")
PASSWORD     = os.getenv("MATRIX_PASSWORD")
ACCESS_TOKEN = os.getenv("MATRIX_ACCESS_TOKEN")
LM_BASE      = os.getenv("LMSTUDIO_BASE", "http://localhost:1234/v1")
MODEL        = os.getenv("MODEL", "gpt-4o-mini")
CONTEXT_LEN  = int(os.getenv("CONTEXT_LEN", "12"))
DO_SANITIZE  = os.getenv("SANITIZE", "1") == "1"

# E2EE store — REQUIRED to read encrypted rooms
STORE_PATH   = os.getenv("STORE_PATH", "./nio_store")
DEVICE_ID    = os.getenv("DEVICE_ID", "LMStudioMatrixBot")  # keep stable across restarts

os.makedirs(STORE_PATH, exist_ok=True)  # important on first run

config = AsyncClientConfig(
    encryption_enabled=True,
    store=DefaultStore,        # disk-backed sqlite + key files (recommended)
    store_name="bot.db",       # DB filename inside STORE_PATH
    store_sync_tokens=True,    # persist the /sync token
    pickle_key="",             # optional: passphrase for key material
)

client = AsyncClient(
    HOMESERVER,
    USER_ID,
    device_id=DEVICE_ID,
    store_path=STORE_PATH,     # REQUIRED for disk-backed stores
    config=config,
)


# -----------------------------------------------------------------------------
# Sanitizer (allow letters/digits/whitespace + these specials: <>@!,.;-:"()*^/#)
# -----------------------------------------------------------------------------
ALLOWED_SPECIALS = '<>@!,.;-:"()*^/#'
_SANITIZE_RE = re.compile(rf'[^A-Za-z0-9\s{re.escape(ALLOWED_SPECIALS)}]')

def sanitize_text(s: Optional[str]) -> str:
    if not s:
        return ""
    return _SANITIZE_RE.sub("", s)

# -----------------------------------------------------------------------------
# Simple per-room rolling history (for context)
# -----------------------------------------------------------------------------
RoomHistory = Dict[str, Deque[Tuple[str, str]]]  # room_id -> deque[(role, text)]
history: RoomHistory = defaultdict(lambda: deque(maxlen=CONTEXT_LEN))

def to_role(sender: str, client_user: str) -> str:
    return "assistant" if sender == client_user else "user"

def build_messages(room_id: str, system_prompt: Optional[str] = None) -> List[Dict[str, Any]]:
    msgs: List[Dict[str, Any]] = []
    if system_prompt:
        now = datetime.now(timezone.utc)
        sp = system_prompt.replace("{date}", now.strftime("%B %d %Y")) \
                          .replace("{time}", now.strftime("%H:%M:%S %Z%z"))
        sp += "\nUsernames are Matrix IDs like @user:server."
        msgs.append({"role": "system", "content": sp})
    for role, text in history[room_id]:
        t = text.strip()
        if t:
            msgs.append({"role": role, "content": t})
    return msgs

# -----------------------------------------------------------------------------
# LM Studio chat streaming (OpenAI-compatible /v1/chat/completions with stream)
# -----------------------------------------------------------------------------
async def stream_completion(messages: List[Dict[str, Any]], model: str) -> str:
    url = f"{LM_BASE}/chat/completions"
    payload = {"model": model, "messages": messages, "stream": True}
    out: List[str] = []

    async with httpx.AsyncClient(timeout=60.0) as client:
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                piece = delta.get("content") or ""
                if piece:
                    out.append(piece)
    return "".join(out)

# -----------------------------------------------------------------------------
# Matrix helpers
# -----------------------------------------------------------------------------
async def send_text(client: AsyncClient, room_id: str, body: str) -> str:
    resp = await client.room_send(
        room_id=room_id,
        message_type="m.room.message",
        content={"msgtype": "m.text", "body": body},
        ignore_unverified_devices=True,
    )
    eid = getattr(resp, "event_id", None)
    if isinstance(eid, str):
        return eid
    if isinstance(resp, dict):
        return resp.get("event_id", "")
    return ""

# -----------------------------------------------------------------------------
# Event handlers
# -----------------------------------------------------------------------------
async def on_invite(room: MatrixRoom, event: InviteMemberEvent, client: AsyncClient):
    log.info(f"Invited to room {room.room_id} by {event.sender}. Attempting to join…")
    res = await client.join(room.room_id)
    if isinstance(res, JoinError):
        log.error(f"Join failed: {res}")
    else:
        log.info(f"Joined room {room.room_id}")

async def handle_text_event(client: AsyncClient, room: MatrixRoom, event: RoomMessageText):
    # Ignore our own messages
    if event.sender == client.user:
        return

    log.debug(f"[TEXT] room={room.room_id} sender={event.sender} body={event.body!r}")
    raw = event.body or ""
    text = sanitize_text(raw) if DO_SANITIZE else raw

    # Store the user message
    history[room.room_id].append((to_role(event.sender, client.user), text))
    log.debug(f"history[{room.room_id}] len={len(history[room.room_id])}")

    # Compose prompt
    system_prompt = "You are a helpful, concise assistant for a Matrix chat."
    messages = build_messages(room.room_id, system_prompt=system_prompt)

    # One-shot completion
    try:
        reply = (await stream_completion(messages, MODEL)).strip() or "…"
    except Exception as e:
        log.exception("LM Studio request failed")
        reply = f"(error talking to LM Studio: {e})"

    # Store assistant turn and send
    history[room.room_id].append(("assistant", reply))
    await send_text(client, room.room_id, reply)

# Debug: see decrypted encrypted messages even if they weren't text
async def on_megolm(client: AsyncClient, room: MatrixRoom, event: MegolmEvent):
    # MegolmEvent.content will contain decrypted payload; most clients send m.room.message -> m.text
    body = getattr(event, "body", None) or getattr(event.source.get("content", {}), "body", None)
    log.debug(f"[MEGOLM] room={room.room_id} sender={event.sender} type={event.type} body={body!r}")

# Debug: see raw encrypted events (before decryption)
async def on_encrypted(room: MatrixRoom, event: RoomEncryptionEvent):
    log.debug(f"[ENCRYPTED] room={room.room_id} (ciphertext seen)")

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
async def main():
    if not USER_ID:
        raise RuntimeError("MATRIX_USER is required")

    # IMPORTANT: provide a persistent store_path + stable device_id for E2EE
    client = AsyncClient(
        HOMESERVER,
        USER_ID,
        store_path=STORE_PATH,
        device_id=DEVICE_ID,
    )

    try: 
        # Login or set token
        if ACCESS_TOKEN:
            client.access_token = ACCESS_TOKEN
            client.user_id = USER_ID
            client.device_id = DEVICE_ID
        else:
            lr: LoginResponse = await client.login(PASSWORD, device_name=DEVICE_ID)
            if not isinstance(lr, LoginResponse):
                raise RuntimeError("Login failed")
        log.info(f"Logged in as {USER_ID} on {HOMESERVER} (device_id={client.device_id})")

        # Load E2EE store, upload keys if needed
        await client.load_store()
        await client.keys_upload()
        log.debug("E2EE store loaded and keys uploaded")

        # First sync with full_state=True helps bootstrap device lists / crypto
        log.info("Starting initial sync (full_state=True)…")
        await client.sync(timeout=30000, full_state=True)
        log.info("Initial sync complete")

        # Register callbacks (AsyncClient has no .listener)
        client.add_event_callback(lambda r, e: on_invite(r, e, client), InviteMemberEvent)
        client.add_event_callback(lambda r, e: handle_text_event(client, r, e), RoomMessageText)
        client.add_event_callback(lambda r, e: on_megolm(client, r, e), MegolmEvent)
        client.add_event_callback(on_encrypted, RoomEncryptionEvent)

        # Log joined rooms for sanity
        joined = list(client.rooms.keys())
        log.info(f"Joined rooms: {joined}")

        # Now keep syncing forever
        await client.sync_forever(timeout=30000, full_state=False)
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
