import { useCallback, useEffect, useRef, useState } from "react"
import {
  Room,
  RoomEvent,
  Track,
  type TranscriptionSegment,
} from "livekit-client"
import { authHeaders, clearAuthToken, ensureAuthToken, promptAuthToken } from "./authToken"
import {
  type ChatSession,
  createOrTouchSession,
  createSessionId,
  deleteRemoteSession,
  fetchSessions,
  loadActiveSessionId,
  setActiveSessionId,
} from "./sessions"

/** Survives React remount/HMR so connect()/cleanup can still disconnect. */
let sharedLiveRoom: Room | null = null

export type LiveStatus =
  | "idle"
  | "connecting"
  | "live"
  | "tool"
  | "speaking"
  | "error"

export type LiveMessage = {
  id: string
  role: "user" | "assistant" | "status"
  content: string
  pending?: boolean
}

const API_BASE =
  import.meta.env.VITE_VOICE_API_URL ??
  `${location.protocol}//${location.hostname}:3003`

function newId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`
}

type RoomTokenResponse = {
  url: string
  token: string
  roomName: string
  agentName: string
}

export function useLiveRealtime() {
  const [status, setStatus] = useState<LiveStatus>("idle")
  const [error, setError] = useState<string | null>(null)
  const [messages, setMessages] = useState<LiveMessage[]>([])
  const [sessionId, setSessionId] = useState(() => loadActiveSessionId())
  const [sessions, setSessions] = useState<ChatSession[]>([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [textBusy, setTextBusy] = useState(false)
  const [liveStatus, setLiveStatus] = useState("")

  const roomRef = useRef<Room | null>(null)
  const audioElRef = useRef<HTMLAudioElement | null>(null)
  const sessionIdRef = useRef(sessionId)
  const seenSegRef = useRef<Set<string>>(new Set())

  useEffect(() => {
    sessionIdRef.current = sessionId
  }, [sessionId])

  const refreshSessions = useCallback(async () => {
    try {
      setSessions(await fetchSessions())
    } catch {
      /* ignore */
    }
  }, [])

  const loadHistory = useCallback(async (sid: string) => {
    setHistoryLoading(true)
    try {
      const res = await fetch(
        `${API_BASE}/sessions/${encodeURIComponent(sid)}/history`,
        { headers: authHeaders() },
      )
      if (!res.ok) throw new Error(`History ${res.status}`)
      const data = (await res.json()) as {
        messages?: Array<{ role: string; content: string }>
      }
      const mapped: LiveMessage[] = (data.messages || [])
        .filter((m) => m.role === "user" || m.role === "assistant")
        .map((m) => ({
          id: newId(),
          role: m.role as "user" | "assistant",
          content: m.content,
        }))
      setMessages(mapped)
    } catch {
      setMessages([])
    } finally {
      setHistoryLoading(false)
    }
  }, [])

  useEffect(() => {
    if (sessionId) void loadHistory(sessionId)
  }, [sessionId, loadHistory])

  const appendMsg = useCallback((msg: LiveMessage) => {
    setMessages((prev) => [...prev, msg])
  }, [])

  const appendFinalTranscript = useCallback(
    (role: "user" | "assistant", text: string, segId: string) => {
      const t = text.trim()
      if (!t) return
      const key = `${role}:${segId}:${t}`
      if (seenSegRef.current.has(key)) return
      seenSegRef.current.add(key)
      appendMsg({ id: newId(), role, content: t })
    },
    [appendMsg],
  )

  const cleanup = useCallback(() => {
    const room = roomRef.current || sharedLiveRoom
    roomRef.current = null
    sharedLiveRoom = null
    if (room) {
      try {
        room.disconnect()
      } catch {
        /* ignore */
      }
    }
    if (audioElRef.current) {
      audioElRef.current.srcObject = null
      audioElRef.current.remove()
      audioElRef.current = null
    }
    seenSegRef.current.clear()
  }, [])

  const disconnect = useCallback(() => {
    cleanup()
    setStatus("idle")
    setLiveStatus("")
    setError(null)
  }, [cleanup])

  const connect = useCallback(async () => {
    if (!ensureAuthToken()) {
      setError("Missing JWT — paste a token when prompted")
      setStatus("error")
      return
    }
    cleanup()
    setError(null)
    setStatus("connecting")
    setLiveStatus("Connecting LiveKit…")

    try {
      let sid = sessionIdRef.current
      if (!sid) {
        sid = createSessionId()
        await createOrTouchSession(sid, "New chat")
        setSessionId(sid)
        setActiveSessionId(sid)
        sessionIdRef.current = sid
        await refreshSessions()
      } else {
        await createOrTouchSession(sid)
      }

      const res = await fetch(`${API_BASE}/live/room-token`, {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ sessionId: sid }),
      })
      if (!res.ok) {
        const body = await res.text()
        if (res.status === 401 || res.status === 403) {
          clearAuthToken()
          if (!promptAuthToken()) {
            throw new Error("Missing JWT — paste a token when prompted")
          }
          throw new Error("JWT rejected by Nest — token cleared; click Start live again")
        }
        throw new Error(body || `Room token failed (${res.status})`)
      }
      const creds = (await res.json()) as RoomTokenResponse
      if (!creds.url || !creds.token) {
        throw new Error("Invalid room token response")
      }

      const room = new Room({
        adaptiveStream: true,
        dynacast: true,
      })
      roomRef.current = room
      sharedLiveRoom = room

      const audio = document.createElement("audio")
      audio.autoplay = true
      audioElRef.current = audio

      room.on(RoomEvent.TrackSubscribed, (track) => {
        if (track.kind !== Track.Kind.Audio) return
        const el = track.attach()
        el.autoplay = true
        audioElRef.current = el as HTMLAudioElement
        document.body.appendChild(el)
        void el.play().catch(() => {
          /* gesture already from Connect */
        })
        setStatus("speaking")
        setLiveStatus("Speaking…")
      })

      room.on(RoomEvent.TrackUnsubscribed, (track) => {
        track.detach().forEach((el) => el.remove())
        setStatus("live")
        setLiveStatus("Live — speak anytime")
      })

      room.on(RoomEvent.ActiveSpeakersChanged, (speakers) => {
        const local = room.localParticipant
        const agentSpeaking = speakers.some((p) => p !== local)
        if (agentSpeaking) {
          setStatus("speaking")
          setLiveStatus("Speaking…")
        } else if (roomRef.current) {
          setStatus("live")
          setLiveStatus("Live — speak anytime")
        }
      })

      room.on(
        RoomEvent.TranscriptionReceived,
        (segments: TranscriptionSegment[], participant) => {
          for (const seg of segments) {
            if (!seg.final) continue
            const isLocal = participant?.identity === room.localParticipant.identity
            appendFinalTranscript(
              isLocal ? "user" : "assistant",
              seg.text,
              seg.id || seg.firstReceivedTime?.toString() || newId(),
            )
          }
        },
      )

      room.on(RoomEvent.Disconnected, () => {
        setStatus("idle")
        setLiveStatus("")
      })

      await room.connect(creds.url, creds.token)
      await room.localParticipant.setMicrophoneEnabled(true)

      setStatus("live")
      setLiveStatus("Live — speak anytime")
    } catch (err) {
      cleanup()
      let msg = err instanceof Error ? err.message : String(err)
      if (/signal connection|websocket|Failed to fetch|NetworkError/i.test(msg)) {
        msg =
          "Could not reach LiveKit (signal). Is livekit up on :7880 and LIVEKIT_URL reachable from the browser?"
      }
      setError(msg)
      setStatus("error")
      setLiveStatus("")
    }
  }, [appendFinalTranscript, cleanup, refreshSessions])

  const selectSession = useCallback(
    async (id: string) => {
      if (roomRef.current) disconnect()
      setSessionId(id)
      setActiveSessionId(id)
      sessionIdRef.current = id
      await loadHistory(id)
    },
    [disconnect, loadHistory],
  )

  const newSession = useCallback(async () => {
    disconnect()
    const id = createSessionId()
    await createOrTouchSession(id, "New chat")
    setSessionId(id)
    setActiveSessionId(id)
    sessionIdRef.current = id
    setMessages([])
    await refreshSessions()
  }, [disconnect, refreshSessions])

  const deleteSession = useCallback(
    async (id: string) => {
      await deleteRemoteSession(id)
      if (sessionIdRef.current === id) {
        disconnect()
        setSessionId("")
        setActiveSessionId("")
        sessionIdRef.current = ""
        setMessages([])
      }
      await refreshSessions()
    },
    [disconnect, refreshSessions],
  )

  const sendText = useCallback(
    async (text: string) => {
      const t = text.trim()
      if (!t || textBusy) return
      if (!ensureAuthToken()) {
        setError("Missing JWT — paste a token when prompted")
        return
      }

      let sid = sessionIdRef.current
      if (!sid) {
        sid = createSessionId()
        await createOrTouchSession(sid, "New chat")
        setSessionId(sid)
        setActiveSessionId(sid)
        sessionIdRef.current = sid
        await refreshSessions()
      }

      const userMsgId = newId()
      const asstId = newId()
      appendMsg({ id: userMsgId, role: "user", content: t })
      appendMsg({ id: asstId, role: "assistant", content: "", pending: true })
      setTextBusy(true)
      setError(null)
      setLiveStatus("Thinking…")

      const patchAssistant = (content: string, pending = true) => {
        setMessages((prev) => {
          const idx = prev.findIndex((m) => m.id === asstId)
          if (idx < 0) {
            return [
              ...prev,
              { id: asstId, role: "assistant" as const, content, pending },
            ]
          }
          const copy = prev.slice()
          copy[idx] = { ...copy[idx], content, pending }
          return copy
        })
      }

      try {
        const res = await fetch(
          `${API_BASE}/sessions/${encodeURIComponent(sid)}/turn`,
          {
            method: "POST",
            headers: authHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({ text: t }),
          },
        )

        const ctype = (res.headers.get("content-type") || "").toLowerCase()
        if (!res.ok) {
          const body = (await res.json().catch(() => ({}))) as {
            error?: string
            message?: string
          }
          throw new Error(
            body.error || body.message || `Turn failed (${res.status})`,
          )
        }

        // Non-stream fallback (old Nest) — single JSON body.
        if (!ctype.includes("ndjson") || !res.body) {
          const body = (await res.json().catch(() => ({}))) as {
            reply?: string
            sessionId?: string
          }
          if (body.sessionId && body.sessionId !== sid) {
            sid = body.sessionId
            setSessionId(sid)
            setActiveSessionId(sid)
            sessionIdRef.current = sid
          }
          patchAssistant(body.reply || "", false)
          await refreshSessions()
          return
        }

        const reader = res.body.getReader()
        const decoder = new TextDecoder()
        let buffer = ""
        let draft = ""
        let finalReply: string | null = null

        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          buffer += decoder.decode(value, { stream: true })
          const lines = buffer.split("\n")
          buffer = lines.pop() ?? ""
          for (const line of lines) {
            const trimmed = line.trim()
            if (!trimmed) continue
            let msg: {
              type?: string
              text?: string
              reply?: string
              session_id?: string
              message?: string
            }
            try {
              msg = JSON.parse(trimmed) as typeof msg
            } catch {
              continue
            }
            if (msg.type === "status" && msg.text) {
              setLiveStatus(msg.text)
            } else if (msg.type === "token" && msg.text != null) {
              draft += msg.text
              patchAssistant(draft, true)
            } else if (msg.type === "token_clear") {
              draft = ""
              patchAssistant("", true)
            } else if (msg.type === "final") {
              finalReply = msg.reply ?? draft
              if (msg.session_id && msg.session_id !== sid) {
                sid = msg.session_id
                setSessionId(sid)
                setActiveSessionId(sid)
                sessionIdRef.current = sid
              }
            } else if (msg.type === "error") {
              throw new Error(msg.message || "Turn stream error")
            }
          }
        }

        patchAssistant(finalReply ?? draft, false)
        await refreshSessions()
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err)
        setError(msg)
        patchAssistant(`(error: ${msg})`, false)
      } finally {
        setTextBusy(false)
        setLiveStatus(
          status === "live" || status === "tool" || status === "speaking"
            ? "Live — speak anytime"
            : "",
        )
      }
    },
    [appendMsg, refreshSessions, textBusy, status],
  )

  useEffect(() => {
    void refreshSessions()
  }, [refreshSessions])

  // Do NOT room.disconnect() on effect teardown — React StrictMode / Vite HMR
  // remounts this hook and was killing Live mid-call (CLIENT_REQUEST_LEAVE).
  // Explicit disconnect()/connect() still clean up; tab close drops WebRTC.

  return {
    status,
    error,
    messages,
    liveStatus,
    textBusy,
    sessionId: sessionId || null,
    sessions,
    historyLoading,
    connected: status === "live" || status === "tool" || status === "speaking",
    connect,
    disconnect,
    selectSession,
    newSession,
    deleteSession,
    sendText,
    refreshSessions,
  }
}
