import { useCallback, useEffect, useRef, useState } from "react"
import {
  Room,
  RoomEvent,
  Track,
  type TranscriptionSegment,
} from "livekit-client"
import { authHeaders, ensureAuthToken } from "./authToken"
import {
  type ChatSession,
  createOrTouchSession,
  createSessionId,
  deleteRemoteSession,
  fetchSessions,
  loadActiveSessionId,
  setActiveSessionId,
} from "./sessions"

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
    const room = roomRef.current
    roomRef.current = null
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
      const msg = err instanceof Error ? err.message : String(err)
      setError(msg)
      setStatus("error")
      setLiveStatus("")
    }
  }, [appendFinalTranscript, cleanup, refreshSessions])

  const selectSession = useCallback(
    async (id: string) => {
      disconnect()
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
    (text: string) => {
      const room = roomRef.current
      const t = text.trim()
      if (!room || !t) return
      appendMsg({ id: newId(), role: "user", content: t })
      // Text via data channel for agent — best-effort; mic is primary for live
      const encoder = new TextEncoder()
      void room.localParticipant.publishData(encoder.encode(t), {
        reliable: true,
        topic: "lk.chat",
      })
    },
    [appendMsg],
  )

  useEffect(() => {
    void refreshSessions()
    return () => cleanup()
  }, [cleanup, refreshSessions])

  return {
    status,
    error,
    messages,
    liveStatus,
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
