# Voice streaming

End-to-end path for SuperSupport push-to-talk: **panel ↔ Nest WebSocket `/voice` ↔ harness HTTP stream**.

```text
Mic PCM ──WS──► Nest ──Whisper──► transcript
                      │
                      └──HTTP NDJSON──► Harness (tokens + sentence TTS PCM)
                                      │
Panel ◄──WS (delta / status / PCM)── Nest ◄─┘
```

```mermaid
sequenceDiagram
    participant P as Panel
    participant N as Nest /voice
    participant W as OpenRouter Whisper
    participant H as Harness /v1/turn/stream
    participant T as OpenRouter TTS

    P->>N: turn.start
    loop PTT held
        P->>N: binary pcm16 @ 16kHz
        N->>W: live partial (turbo)
        W-->>N: text
        N-->>P: transcript partial=true
    end
    P->>N: turn.end
    N->>W: final STT
    W-->>N: transcript
    N-->>P: transcript + status thinking
    N->>H: runTurn(text, sessionId, userId)
    loop stream
        H-->>N: status / token / audio PCM
        N-->>P: agent.status / agent.delta / binary PCM
    end
    opt harness did not stream audio
        N->>T: synthesizeSpeechStream(reply)
        T-->>N: PCM
        N-->>P: binary PCM
    end
    N-->>P: agent.reply + status ready
```

## Roles

| Layer | Responsibility |
|-------|----------------|
| **Panel** | Capture mic, play PCM, show transcript / tokens / status |
| **Nest** | WS session, live + final STT, proxy harness stream, optional TTS fallback |
| **Harness** | Agent turn, token stream, sentence-level TTS → PCM |

ASR and the chat LLM are **different** OpenRouter models. Whisper can succeed while chat (`OPENROUTER_MODEL`) fails (e.g. Darkbloom).

---

## Uplink (user speaks)

1. Panel connects to `ws://…/voice` (JWT via query/`Authorization`).
2. `session.start` binds `sessionId` (also reflected as `?session_id=` in the URL).
3. Hold PTT → `turn.start` → status `listening`.
4. Mic frames: **pcm16 LE mono @ 16 kHz**, coalesced ~100 ms, sent as **binary** WS messages.
5. Nest keeps a growing buffer. While listening:
   - First Whisper after ~0.5 s of audio
   - Re-run when ~0.4 s of new audio arrives (or on a ~450 ms tick)
   - **Partial model:** `OPENROUTER_STT_PARTIAL_MODEL` (e.g. whisper turbo)
6. Whisper has **no SSE**. Live captions = repeated batch `/audio/transcriptions` calls (PCM wrapped as WAV).
7. Release → `turn.end` → final STT with full model → `transcript` (`partial: false`) → `thinking`.

Too-short audio (&lt; ~0.1 s / 3200 bytes) is rejected.

---

## Downlink (agent answers)

1. Nest calls harness `POST /v1/turn/stream` with:
   - `text`, `session_id`, `user_id` (JWT), `interrupted`
2. Harness NDJSON events (over HTTP):

| `type` | Meaning |
|--------|---------|
| `status` | Tool wait line / progress |
| `token` | Reply text delta |
| `token_clear` | Discard streamed text (e.g. before tools) |
| `audio.start` | `{ format: "pcm16", sampleRate }` (usually 24 kHz) |
| `audio` | `{ data: base64 PCM }` |
| `audio.end` / `audio.abort` | Playback complete / cancelled |
| `final` | `{ reply, session_id }` |
| `error` | Failure |

3. Nest maps those to the panel:

| Nest → panel | Source |
|--------------|--------|
| `agent.status` | harness `status` |
| `agent.delta` / `agent.delta_clear` | tokens |
| `audio.start` + **binary frames** + `audio.end` | TTS PCM (coalesced ~120 ms @ 24 kHz) |
| `agent.reply` | final text |
| `session` | confirmed `sessionId` |

4. Harness TTS: `LiveTtsBridge` feeds token deltas, speaks **sentence-sized** chunks as they form (`live_tts.py` → OpenRouter speech). Tool rounds **cancel** TTS and clear tokens.
5. **Fallback:** if harness did not stream audio but returned text, Nest runs `synthesizeSpeechStream` on the full reply.

Panel playback: pull-driven ScriptProcessor + ring buffer (`audioPlayback.ts`).

---

## Status values (panel)

Typical progression:

`idle` → `connecting` → `ready` → `listening` → `transcribing` → `thinking` → `speaking` → `ready`

Errors → `error`. Cancel → `cancelled` then `ready`.

---

## Interrupt / stop

| Trigger | Effect |
|---------|--------|
| New `turn.start` while busy/speaking | Abort prior turn |
| `turn.cancel` / `agent.stop` | Abort STT / harness fetch / TTS; `audio.end` / `cancelled` |
| Harness tool round | `audio.abort` + token clear (no final speak of status line) |

Nest uses `AbortController` per turn; harness HTTP stream is cancelled on abort.

---

## Formats cheat sheet

| Direction | Format | Rate |
|-----------|--------|------|
| Mic → Nest | pcm16 LE mono | 16 kHz |
| Nest → Whisper | WAV wrapper of that PCM | 16 kHz |
| Harness / Nest → Panel TTS | pcm16 LE mono | 24 kHz (typical) |

---

## Env (relevant)

| Key | Service | Role |
|-----|---------|------|
| `OPENROUTER_STT_MODEL` | Nest | Final Whisper |
| `OPENROUTER_STT_PARTIAL_MODEL` | Nest | Live partials |
| `OPENROUTER_TTS_MODEL` / `VOICE` | Nest + harness | Speech |
| `HARNESS_HTTP_URL` | Nest | Harness base URL |
| `VITE_VOICE_WS_URL` | Panel | Override WS URL |

---

## Code map

| Area | Path |
|------|------|
| PTT + WS client | `app/web/src/voice/usePushToTalk.ts` |
| Mic capture | `app/web/src/voice/audioCapture.ts` |
| Playback | `app/web/src/voice/audioPlayback.ts` |
| WS gateway | `app/api/src/voice/voice.gateway.ts` |
| STT / TTS | `app/api/src/voice/openrouter.service.ts` |
| Harness proxy | `app/api/src/voice/harness.client.ts` |
| Turn + emitters | `agent/harness/turn.py`, `runtime.py` |
| Sentence TTS | `agent/harness/live_tts.py`, `tts.py` |
| Token stream | `agent/harness/graph.py` |

See also: [context-floors.md](./context-floors.md) (what the LLM is sent), [harness-graph.md](./harness-graph.md) (ReAct loop).
