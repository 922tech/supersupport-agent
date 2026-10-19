import { useCallback, useEffect, useRef, useState } from "react"
import { AudioCapture } from "./audioCapture"
import { AudioPlayback } from "./audioPlayback"
import {
  type ChatSession,
  createSessionId,
  loadActiveSessionId,
  loadSessions,
  setActiveSessionId,
  upsertSession,
  deleteSession as removeSession,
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
}

const WS_URL =
  import.meta.env.VITE_VOICE_WS_URL ??
  `${location.protocol === "https:" ? "wss" : "ws"}://${location.hostname}:3002/voice`

const API_BASE =
  import.meta.env.VITE_VOICE_API_URL ??
  `${location.protocol}//${location.hostname}:3002`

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
  const [sessions, setSessions] = useState<ChatSession[]>(() => loadSessions())
  const [sessionId, setSessionId] = useState(() => loadActiveSessionId())
  const wsRef = useRef<WebSocket | null>(null)
  const captureRef = useRef(new AudioCapture())
  const playbackRef = useRef(new AudioPlayback())
  const holdingRef = useRef(false)
  const sessionRef = useRef(sessionId)
  const pendingUserIdRef = useRef<string | null>(null)
  sessionRef.current = sessionId

  const loadHistory = useCallback(async (id: string) => {
    if (!id) {
      setMessages([])
      return
    }
    setHistoryLoading(true)
    setError(null)
    try {
      const res = await fetch(
        `${API_BASE}/sessions/${encodeURIComponent(id)}/history`,
      )
      if (!res.ok) {
        throw new Error(`History ${res.status}`)
      }
      const body = (await res.json()) as {
        messages?: {
          turnId: string
          role: string
          content: string
        }[]
      }
      const next: ChatMessage[] = (body.messages ?? [])
        .filter((m) => m.role === "user" || m.role === "assistant")
        .map((m) => ({
          id: m.turnId,
          role: m.role as "user" | "assistant",
          content: m.content,
        }))
      setMessages(next)
    } catch (e) {
      setMessages([])
      setError(e instanceof Error ? e.message : "Failed to load history")
    } finally {
      setHistoryLoading(false)
    }
  }, [])

  const applySessionId = useCallback((id: string, titleHint?: string) => {
    if (!id) return
    setSessionId(id)
    setActiveSessionId(id)
    setSessions(upsertSession(id, { title: titleHint, touch: true }))
    const ws = wsRef.current
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "session.start", sessionId: id }))
    }
  }, [])

  const selectSession = useCallback(
    (id: string) => {
      if (!id || id === sessionRef.current) return
      void playbackRef.current.stop()
      setPendingTranscript("")
      setLiveStatus("")
      pendingUserIdRef.current = null
      setError(null)
      applySessionId(id)
      void loadHistory(id)
    },
    [applySessionId, loadHistory],
  )

  const newSession = useCallback(() => {
    const id = createSessionId()
    void playbackRef.current.stop()
    setMessages([])
    setPendingTranscript("")
    pendingUserIdRef.current = null
    setError(null)
    applySessionId(id, "New chat")
  }, [applySessionId])

  const deleteSession = useCallback(
    (id: string) => {
      const { sessions: next, activeId } = removeSession(id)
      setSessions(next)
      if (activeId !== sessionRef.current) {
        void playbackRef.current.stop()
        setPendingTranscript("")
        pendingUserIdRef.current = null
        setSessionId(activeId)
        if (activeId) {
          const ws = wsRef.current
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(
              JSON.stringify({ type: "session.start", sessionId: activeId }),
            )
          }
          void loadHistory(activeId)
        } else {
          setMessages([])
        }
      }
    },
    [loadHistory],
  )

  const connect = useCallback(() => {
    if (wsRef.current && wsRef.current.readyState <= WebSocket.OPEN) return
    setStatus("connecting")
    setError(null)
    const ws = new WebSocket(WS_URL)
    ws.binaryType = "arraybuffer"
    ws.onopen = () => {
      setStatus("ready")
      let sid = sessionRef.current
      if (!sid) {
        sid = createSessionId()
        applySessionId(sid, "New chat")
        setMessages([])
      } else {
        setSessions(upsertSession(sid))
        ws.send(JSON.stringify({ type: "session.start", sessionId: sid }))
        void loadHistory(sid)
      }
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
          setSessions(upsertSession(sid, { title: short }))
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
      if (msg.type === "agent.reply" && msg.text != null) {
        setLiveStatus("")
        const uid = pendingUserIdRef.current
        pendingUserIdRef.current = null
        setPendingTranscript("")
        setMessages((prev) => {
          const cleared = uid
            ? prev.map((m) =>
                m.id === uid ? { ...m, pending: false } : m,
              )
            : prev
          return [
            ...cleared,
            {
              id: localId("assistant"),
              role: "assistant",
              content: msg.text!,
            },
          ]
        })
      }
      if (msg.type === "session" && msg.sessionId) {
        applySessionId(msg.sessionId)
      }
      if (msg.type === "audio.start") {
        playbackRef.current.start(msg.sampleRate ?? 24000)
        setStatus("speaking")
      }
      if (msg.type === "audio.end") {
        playbackRef.current.flush()
      }
      if (msg.type === "error") {
        void playbackRef.current.stop()
        setError(msg.message ?? "Unknown error")
        setStatus("error")
      }
    }
    wsRef.current = ws
  }, [applySessionId, loadHistory])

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
    setError(null)
    ws.send(JSON.stringify({ type: "turn.start" }))
    setStatus("listening")
    try {
      // Buffer locally — nothing is sent until release.
      await captureRef.current.start()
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
    let pcm: ArrayBuffer
    try {
      pcm = await captureRef.current.stop()
    } catch (e) {
      setError(e instanceof Error ? e.message : "Mic stop failed")
      setStatus("error")
      return
    }
    if (!ws || ws.readyState !== WebSocket.OPEN) return
    // ~0.1s of 16 kHz pcm16 mono
    if (pcm.byteLength < 3200) {
      setError("Audio too short — hold and speak a bit longer")
      setStatus("ready")
      return
    }
    ws.send(pcm)
    ws.send(JSON.stringify({ type: "turn.end", format: "pcm" }))
    setStatus("transcribing")
  }, [])

  useEffect(() => {
    return () => {
      void captureRef.current.discard()
      void playbackRef.current.stop()
      wsRef.current?.close()
    }
  }, [])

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
    connected: status !== "idle" && status !== "connecting",
  }
}
