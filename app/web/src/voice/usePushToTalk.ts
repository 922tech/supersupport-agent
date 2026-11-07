import { useCallback, useEffect, useRef, useState } from "react"
import { AudioCapture } from "./audioCapture"
import { AudioPlayback } from "./audioPlayback"
import { authHeaders, clearAuthToken, ensureAuthToken, getAuthToken, promptAuthToken, voiceWsUrl } from "./authToken"
import {
  type ChatSession,
  createOrTouchSession,
  createSessionId,
  deleteRemoteSession,
  fetchSessions,
  loadActiveSessionId,
  readSessionIdFromUrl,
  setActiveSessionId,
  updateSession,
  writeSessionIdToUrl,
} from "./sessions"

export type VoiceStatus =
  | "idle"
  | "connecting"
  | "ready"
  | "listening"
  | "transcribing"
  | "thinking"
  | "speaking"
  | "error"

export type ChatMessage = {
  id: string
  role: "user" | "assistant"
  content: string
  pending?: boolean
}

type ServerMsg = {
  type: string
  text?: string
  value?: VoiceStatus
  message?: string
  sessionId?: string
  format?: string
  sampleRate?: number
  partial?: boolean
}

const WS_URL =
  import.meta.env.VITE_VOICE_WS_URL ??
  `${location.protocol === "https:" ? "wss" : "ws"}://${location.hostname}:3003/voice`

const API_BASE =
  import.meta.env.VITE_VOICE_API_URL ??
  `${location.protocol}//${location.hostname}:3003`

function localId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

export function usePushToTalk() {
  const [status, setStatus] = useState<VoiceStatus>("idle")
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [pendingTranscript, setPendingTranscript] = useState("")
  const [liveStatus, setLiveStatus] = useState("")
  const [error, setError] = useState<string | null>(null)
  const [historyLoading, setHistoryLoading] = useState(false)
  const [sessions, setSessions] = useState<ChatSession[]>([])
  const [sessionId, setSessionId] = useState(() => loadActiveSessionId())
  const wsRef = useRef<WebSocket | null>(null)
  const captureRef = useRef(new AudioCapture())
  const playbackRef = useRef(new AudioPlayback())
  const holdingRef = useRef(false)
  const sessionRef = useRef(sessionId)
  const pendingUserIdRef = useRef<string | null>(null)
  const pendingAssistantIdRef = useRef<string | null>(null)
  const micBytesSentRef = useRef(0)
  const historyAbortRef = useRef<AbortController | null>(null)
  sessionRef.current = sessionId

  const refreshSessions = useCallback(async () => {
    if (!getAuthToken()) {
      setSessions([])
      return [] as ChatSession[]
    }
    try {
      const list = await fetchSessions()
      setSessions(list)
      return list
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load sessions")
      return [] as ChatSession[]
    }
  }, [])

  const loadHistory = useCallback(async (id: string) => {
    historyAbortRef.current?.abort()
    if (!id) {
      setMessages([])
      setHistoryLoading(false)
      return
    }
    const ac = new AbortController()
    historyAbortRef.current = ac
    setHistoryLoading(true)
    setError(null)
    try {
      const res = await fetch(
        `${API_BASE}/sessions/${encodeURIComponent(id)}/history`,
        { signal: ac.signal, headers: authHeaders() },
      )
      if (!res.ok) {
        throw new Error(`History ${res.status}`)
      }
      const body = (await res.json()) as {
        messages?: {
          turnId?: string
          turn_id?: string
          role: string
          content: string
        }[]
      }
      if (ac.signal.aborted || sessionRef.current !== id) return
      const next: ChatMessage[] = (body.messages ?? [])
        .filter((m) => m.role === "user" || m.role === "assistant")
        .map((m, i) => ({
          id: m.turnId || m.turn_id || `${id}-${i}`,
          role: m.role as "user" | "assistant",
          content: m.content,
        }))
      setMessages(next)
    } catch (e) {
      if (ac.signal.aborted) return
      if (sessionRef.current !== id) return
      setMessages([])
      setError(e instanceof Error ? e.message : "Failed to load history")
    } finally {
      if (!ac.signal.aborted && sessionRef.current === id) {
        setHistoryLoading(false)
      }
    }
  }, [])

  // Sidebar list from Nest; active id prefers ?session_id= then localStorage.
  useEffect(() => {
    if (!getAuthToken()) {
      setSessions([])
      return
    }
    void (async () => {
      const list = await refreshSessions()
      const fromUrl = readSessionIdFromUrl()
      const active = fromUrl || loadActiveSessionId()
      if (active && list.some((s) => s.id === active)) {
        setSessionId(active)
        setActiveSessionId(active)
        void loadHistory(active)
      } else if (active && fromUrl) {
        // Deep link to a session not yet in the list — still open it.
        setSessionId(active)
        setActiveSessionId(active)
        void loadHistory(active)
      } else if (list[0]) {
        setSessionId(list[0].id)
        setActiveSessionId(list[0].id)
        void loadHistory(list[0].id)
      } else {
        writeSessionIdToUrl("")
      }
    })()
  }, [refreshSessions, loadHistory])

  // Browser back/forward: switch chat from ?session_id=.
  useEffect(() => {
    const onPop = () => {
      const id = readSessionIdFromUrl()
      if (!id || id === sessionRef.current) return
      void playbackRef.current.stop()
      setPendingTranscript("")
      setLiveStatus("")
      pendingUserIdRef.current = null
      setError(null)
      setMessages([])
      setSessionId(id)
      setActiveSessionId(id)
      const ws = wsRef.current
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "session.start", sessionId: id }))
      }
      void loadHistory(id)
    }
    window.addEventListener("popstate", onPop)
    return () => window.removeEventListener("popstate", onPop)
  }, [loadHistory])

  const applySessionId = useCallback((id: string) => {
    if (!id) return
    setSessionId(id)
    setActiveSessionId(id)
    const ws = wsRef.current
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "session.start", sessionId: id }))
    }
  }, [])

  const selectSession = useCallback(
    (id: string) => {
      if (!id) return
      void playbackRef.current.stop()
      setPendingTranscript("")
      setLiveStatus("")
      pendingUserIdRef.current = null
      setError(null)
      if (id !== sessionRef.current) {
        setMessages([])
        setSessionId(id)
        setActiveSessionId(id, true)
        const ws = wsRef.current
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "session.start", sessionId: id }))
        }
      } else {
        setActiveSessionId(id)
        const ws = wsRef.current
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "session.start", sessionId: id }))
        }
      }
      void loadHistory(id)
    },
    [loadHistory],
  )

  const newSession = useCallback(async () => {
    const id = createSessionId()
    void playbackRef.current.stop()
    historyAbortRef.current?.abort()
    setMessages([])
    setPendingTranscript("")
    setLiveStatus("")
    pendingUserIdRef.current = null
    setError(null)
    setHistoryLoading(false)
    setSessionId(id)
    setActiveSessionId(id, true)
    try {
      await createOrTouchSession(id, "New chat")
      await refreshSessions()
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to create session")
    }
    const ws = wsRef.current
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "session.start", sessionId: id }))
    }
  }, [applySessionId, refreshSessions])

  const deleteSession = useCallback(
    async (id: string) => {
      try {
        await deleteRemoteSession(id)
      } catch (e) {
        setError(e instanceof Error ? e.message : "Failed to delete session")
        return
      }
      const list = await refreshSessions()
      const activeId =
        sessionRef.current === id ? list[0]?.id ?? "" : sessionRef.current
      if (sessionRef.current === id) {
        void playbackRef.current.stop()
        setPendingTranscript("")
        setLiveStatus("")
        pendingUserIdRef.current = null
        setSessionId(activeId)
        setActiveSessionId(activeId)
        if (activeId) {
          const ws = wsRef.current
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(
              JSON.stringify({ type: "session.start", sessionId: activeId }),
            )
          }
          void loadHistory(activeId)
        } else {
          historyAbortRef.current?.abort()
          setMessages([])
          setHistoryLoading(false)
        }
      }
    },
    [loadHistory, refreshSessions],
  )

  const connect = useCallback(() => {
    if (wsRef.current && wsRef.current.readyState <= WebSocket.OPEN) return
    if (!ensureAuthToken()) {
      setError("Missing JWT — paste a token when prompted")
      setStatus("error")
      return
    }
    setStatus("connecting")
    setError(null)
    const ws = new WebSocket(voiceWsUrl(WS_URL))
    ws.binaryType = "arraybuffer"
    ws.onopen = () => {
      setStatus("ready")
      void (async () => {
        let list = await refreshSessions()
        let sid = sessionRef.current
        if (sid && list.some((s) => s.id === sid)) {
          applySessionId(sid)
        } else if (list[0]) {
          sid = list[0].id
          applySessionId(sid)
        } else {
          sid = createSessionId()
          applySessionId(sid)
          setMessages([])
          try {
            await createOrTouchSession(sid, "New chat")
            list = await refreshSessions()
          } catch {
            /* WS session.start also upserts */
          }
        }
        if (ws.readyState === WebSocket.OPEN && sid) {
          ws.send(JSON.stringify({ type: "session.start", sessionId: sid }))
        }
        if (sid) void loadHistory(sid)
      })()
    }
    ws.onclose = () => {
      wsRef.current = null
      void playbackRef.current.stop()
      setStatus("idle")
    }
    ws.onerror = () => {
      setError("WebSocket error")
      setStatus("error")
    }
    ws.onmessage = (event) => {
      if (typeof event.data !== "string") {
        playbackRef.current.enqueue(event.data as ArrayBuffer)
        return
      }
      let msg: ServerMsg
      try {
        msg = JSON.parse(event.data) as ServerMsg
      } catch {
        return
      }
      if (msg.type === "status" && msg.value) setStatus(msg.value)
      if (msg.type === "transcript" && msg.text != null) {
        setPendingTranscript(msg.text)
        const sid = sessionRef.current
        if (sid && msg.text.trim()) {
          const short =
            msg.text.trim().length > 40
              ? msg.text.trim().slice(0, 40) + "…"
              : msg.text.trim()
          void updateSession(sid, short)
            .then(() => refreshSessions())
            .catch(() => undefined)
        }
        const uid = pendingUserIdRef.current ?? localId("user")
        pendingUserIdRef.current = uid
        setMessages((prev) => {
          const idx = prev.findIndex((m) => m.id === uid)
          const entry: ChatMessage = {
            id: uid,
            role: "user",
            content: msg.text!,
            pending: true,
          }
          if (idx >= 0) {
            const copy = prev.slice()
            copy[idx] = entry
            return copy
          }
          return [...prev, entry]
        })
      }
      if (msg.type === "agent.status" && msg.text != null) {
        setLiveStatus(msg.text)
      }
      if (msg.type === "agent.delta" && msg.text != null) {
        setLiveStatus("")
        const aid = pendingAssistantIdRef.current ?? localId("assistant")
        pendingAssistantIdRef.current = aid
        const delta = msg.text
        setMessages((prev) => {
          const idx = prev.findIndex((m) => m.id === aid)
          if (idx >= 0) {
            const copy = prev.slice()
            const cur = copy[idx]!
            copy[idx] = {
              ...cur,
              content: cur.content + delta,
              pending: true,
            }
            return copy
          }
          return [
            ...prev,
            {
              id: aid,
              role: "assistant",
              content: delta,
              pending: true,
            },
          ]
        })
      }
      if (msg.type === "agent.delta_clear") {
        const aid = pendingAssistantIdRef.current
        if (aid) {
          setMessages((prev) => prev.filter((m) => m.id !== aid))
          pendingAssistantIdRef.current = null
        }
      }
      if (msg.type === "agent.reply" && msg.text != null) {
        setLiveStatus("")
        const uid = pendingUserIdRef.current
        pendingUserIdRef.current = null
        setPendingTranscript("")
        const aid = pendingAssistantIdRef.current ?? localId("assistant")
        pendingAssistantIdRef.current = null
        setMessages((prev) => {
          const cleared = uid
            ? prev.map((m) =>
                m.id === uid ? { ...m, pending: false } : m,
              )
            : prev
          const idx = cleared.findIndex((m) => m.id === aid)
          const entry: ChatMessage = {
            id: aid,
            role: "assistant",
            content: msg.text!,
            pending: false,
          }
          if (idx >= 0) {
            const copy = cleared.slice()
            copy[idx] = entry
            return copy
          }
          return [...cleared, entry]
        })
      }
      if (msg.type === "session" && msg.sessionId) {
        // Only sync list/active id — do not reload history mid-turn.
        applySessionId(msg.sessionId)
      }
      if (msg.type === "audio.start") {
        playbackRef.current.start(msg.sampleRate ?? 24000)
        setStatus("speaking")
      }
      if (msg.type === "audio.end") {
        playbackRef.current.flush()
      }
      if (msg.type === "audio.abort") {
        void playbackRef.current.stop()
      }
      if (msg.type === "cancelled") {
        void playbackRef.current.stop()
        setLiveStatus("")
        setPendingTranscript("")
        const uid = pendingUserIdRef.current
        pendingUserIdRef.current = null
        const aid = pendingAssistantIdRef.current
        pendingAssistantIdRef.current = null
        setMessages((prev) => {
          let next = prev
          if (uid) {
            next = next.map((m) =>
              m.id === uid ? { ...m, pending: false } : m,
            )
          }
          if (aid) {
            next = next.filter((m) => m.id !== aid)
          }
          return next
        })
        setStatus("ready")
      }
      if (msg.type === "error") {
        void playbackRef.current.stop()
        setError(msg.message ?? "Unknown error")
        if (/Unauthorized|JWT/i.test(msg.message ?? "")) {
          clearAuthToken()
          promptAuthToken()
        }
        setStatus("error")
      }
    }
    wsRef.current = ws
  }, [applySessionId, loadHistory, refreshSessions])

  const disconnect = useCallback(() => {
    void captureRef.current.discard()
    void playbackRef.current.stop()
    holdingRef.current = false
    wsRef.current?.close()
    wsRef.current = null
    setStatus("idle")
  }, [])

  const press = useCallback(async () => {
    const ws = wsRef.current
    if (!ws || ws.readyState !== WebSocket.OPEN || holdingRef.current) return
    holdingRef.current = true
    void playbackRef.current.stop()
    setPendingTranscript("")
    setLiveStatus("")
    pendingUserIdRef.current = null
    pendingAssistantIdRef.current = null
    micBytesSentRef.current = 0
    setError(null)
    ws.send(JSON.stringify({ type: "turn.start" }))
    setStatus("listening")
    try {
      // Stream pcm frames to the server while the button is held.
      await captureRef.current.start((pcm) => {
        const sock = wsRef.current
        if (!holdingRef.current || !sock || sock.readyState !== WebSocket.OPEN) {
          return
        }
        micBytesSentRef.current += pcm.byteLength
        sock.send(pcm)
      })
    } catch (e) {
      holdingRef.current = false
      setError(e instanceof Error ? e.message : "Mic failed")
      setStatus("error")
    }
  }, [])

  const release = useCallback(async () => {
    if (!holdingRef.current) return
    holdingRef.current = false
    const ws = wsRef.current
    try {
      await captureRef.current.stop()
    } catch (e) {
      setError(e instanceof Error ? e.message : "Mic stop failed")
      setStatus("error")
      return
    }
    if (!ws || ws.readyState !== WebSocket.OPEN) return
    // ~0.1s of 16 kHz pcm16 mono
    if (micBytesSentRef.current < 3200) {
      setError("Audio too short — hold and speak a bit longer")
      setStatus("ready")
      return
    }
    ws.send(JSON.stringify({ type: "turn.end", format: "pcm" }))
    setStatus("transcribing")
  }, [])

  const stop = useCallback(() => {
    const ws = wsRef.current
    holdingRef.current = false
    void captureRef.current.discard()
    void playbackRef.current.stop()
    setPendingTranscript("")
    setLiveStatus("")
    setError(null)
    const uid = pendingUserIdRef.current
    pendingUserIdRef.current = null
    const aid = pendingAssistantIdRef.current
    pendingAssistantIdRef.current = null
    setMessages((prev) => {
      let next = prev
      if (uid) {
        next = next.map((m) =>
          m.id === uid ? { ...m, pending: false } : m,
        )
      }
      if (aid) {
        next = next.filter((m) => m.id !== aid)
      }
      return next
    })
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "turn.cancel" }))
    }
    setStatus((s) => (s === "idle" || s === "connecting" ? s : "ready"))
  }, [])

  useEffect(() => {
    return () => {
      void captureRef.current.discard()
      void playbackRef.current.stop()
      wsRef.current?.close()
    }
  }, [])

  const sendText = useCallback(
    (raw: string) => {
      const text = (raw || "").trim()
      const ws = wsRef.current
      if (!text || !ws || ws.readyState !== WebSocket.OPEN) return
      if (
        status === "listening" ||
        status === "transcribing" ||
        status === "thinking" ||
        status === "speaking"
      ) {
        return
      }
      void playbackRef.current.stop()
      setError(null)
      setLiveStatus("")
      setPendingTranscript(text)
      const uid = pendingUserIdRef.current ?? localId("user")
      pendingUserIdRef.current = uid
      pendingAssistantIdRef.current = null
      setMessages((prev) => {
        const idx = prev.findIndex((m) => m.id === uid)
        const entry: ChatMessage = {
          id: uid,
          role: "user",
          content: text,
          pending: true,
        }
        if (idx >= 0) {
          const copy = prev.slice()
          copy[idx] = entry
          return copy
        }
        return [...prev, entry]
      })
      const sid = sessionRef.current
      if (sid) {
        const short = text.length > 40 ? text.slice(0, 40) + "…" : text
        void updateSession(sid, short)
          .then(() => refreshSessions())
          .catch(() => undefined)
      }
      setStatus("thinking")
      ws.send(JSON.stringify({ type: "turn.text", text }))
    },
    [status, refreshSessions],
  )

  return {
    status,
    messages,
    pendingTranscript,
    liveStatus,
    error,
    historyLoading,
    sessionId,
    sessions,
    selectSession,
    newSession,
    deleteSession,
    connect,
    disconnect,
    press,
    release,
    sendText,
    stop,
    connected: status !== "idle" && status !== "connecting",
    canStop:
      status === "listening" ||
      status === "transcribing" ||
      status === "thinking" ||
      status === "speaking",
  }
}
