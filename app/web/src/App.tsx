import { useEffect, useRef, useState } from "react"
import { Loader2, Mic, Plus, Radio, Square, Trash2 } from "lucide-react"
import { Button } from "./components/ui/button"
import { usePushToTalk, type VoiceStatus } from "./voice/usePushToTalk"
import { useLiveRealtime, type LiveStatus } from "./voice/useLiveRealtime"
import { ensureAuthToken, getAuthToken, promptAuthToken } from "./voice/authToken"
import { IntroCallsPanel } from "./components/IntroCallsPanel"

type ChatMode = "ptt" | "live"

function pttStatusLabel(status: VoiceStatus): string {
  switch (status) {
    case "connecting":
      return "Connecting…"
    case "listening":
      return "Listening — speak now"
    case "transcribing":
      return "Transcribing…"
    case "thinking":
      return "Thinking…"
    case "speaking":
      return "Speaking…"
    case "ready":
      return "Ready"
    case "error":
      return "Error"
    default:
      return status
  }
}

function liveStatusLabel(status: LiveStatus, hint: string): string {
  switch (status) {
    case "connecting":
      return "Connecting LiveKit…"
    case "live":
      return hint || "Live — speak anytime"
    case "tool":
      return hint || "Running tools…"
    case "speaking":
      return "Speaking…"
    case "error":
      return "Error"
    default:
      return "Idle"
  }
}

export default function App() {
  const [mode, setMode] = useState<ChatMode>("live")
  const ptt = usePushToTalk()
  const live = useLiveRealtime()

  const listRef = useRef<HTMLDivElement>(null)
  const [draft, setDraft] = useState("")

  const isLive = mode === "live"
  const status = isLive ? live.status : ptt.status
  const messages = isLive ? live.messages : ptt.messages
  const liveStatus = isLive ? live.liveStatus : ptt.liveStatus
  const error = isLive ? live.error : ptt.error
  const historyLoading = isLive ? live.historyLoading : ptt.historyLoading
  const sessionId = isLive ? live.sessionId : ptt.sessionId
  const sessions = isLive ? live.sessions : ptt.sessions
  const voiceConnected = isLive ? live.connected : ptt.connected
  const connect = isLive ? live.connect : ptt.connect
  const disconnect = isLive ? live.disconnect : ptt.disconnect
  const selectSession = isLive ? live.selectSession : ptt.selectSession
  const newSession = isLive ? live.newSession : ptt.newSession
  const deleteSession = isLive ? live.deleteSession : ptt.deleteSession
  const sendText = isLive ? live.sendText : ptt.sendText

  // Text chat uses Nest HTTP /sessions/:id/turn — no LiveKit / WS required.
  const chatReady = isLive
    ? !!getAuthToken() && !live.textBusy
    : ptt.connected
  const textWaiting = isLive ? live.textBusy : false

  useEffect(() => {
    const el = listRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [messages, status, liveStatus])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !isLive && ptt.canStop) ptt.stop()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [isLive, ptt.canStop, ptt.stop])

  useEffect(() => {
    ensureAuthToken()
  }, [])

  const switchMode = (next: ChatMode) => {
    if (next === mode) return
    disconnect()
    setMode(next)
  }

  const waiting = isLive
    ? status === "connecting" ||
      status === "tool" ||
      status === "speaking" ||
      textWaiting
    : status === "connecting" ||
      status === "transcribing" ||
      status === "thinking" ||
      status === "speaking"
  const listening = !isLive && ptt.status === "listening"
  const speaking = isLive
    ? live.status === "speaking"
    : ptt.status === "speaking"
    ? live.status === "speaking"
    : ptt.status === "speaking"

  return (
    <div className="flex h-full min-h-0">
      <aside className="flex w-64 shrink-0 flex-col border-r border-white/10 bg-black/20 px-3 py-4">
        <div className="mb-4 flex items-center justify-between gap-2 px-1">
          <p className="text-xs font-medium uppercase tracking-wider text-[var(--color-muted)]">
            Chats
          </p>
          <Button
            variant="ghost"
            className="h-8 px-2"
            onClick={newSession}
            title="New chat"
          >
            <Plus className="h-4 w-4" />
          </Button>
        </div>
        <ul className="flex flex-1 flex-col gap-1 overflow-y-auto">
          {sessions.length === 0 ? (
            <li className="px-2 py-3 text-sm text-[var(--color-muted)]">
              No chats yet. Connect or start a new one.
            </li>
          ) : (
            sessions.map((s) => {
              const active = s.id === sessionId
              return (
                <li key={s.id}>
                  <div
                    className={
                      "group flex items-center gap-1 rounded-lg px-2 py-2 text-sm " +
                      (active
                        ? "bg-white/10 text-[var(--color-foreground)]"
                        : "text-[var(--color-muted)] hover:bg-white/5 hover:text-[var(--color-foreground)]")
                    }
                  >
                    <button
                      type="button"
                      className="min-w-0 flex-1 truncate text-left"
                      onClick={() => selectSession(s.id)}
                    >
                      {s.title || "New chat"}
                    </button>
                    <button
                      type="button"
                      className="rounded p-1 opacity-0 hover:bg-white/10 group-hover:opacity-100"
                      title="Delete chat"
                      onClick={(e) => {
                        e.stopPropagation()
                        deleteSession(s.id)
                      }}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </li>
              )
            })
          )}
        </ul>
        <IntroCallsPanel />
      </aside>

      <main className="mx-auto flex h-full min-h-0 w-full max-w-3xl flex-1 flex-col px-6 py-4">
        <header className="mb-2 shrink-0">
          <p className="text-xs tracking-wide text-[var(--color-muted)]">
            Voice support
          </p>
          <h1 className="mt-0.5 text-2xl font-semibold tracking-tight">
            SuperSupport
          </h1>
          <p className="mt-0.5 text-xs text-[var(--color-muted)]">
            {isLive
              ? "Live voice via LiveKit — agent tools + STT/LLM/TTS in the worker."
              : "Hold to talk, or type a message — text replies stay text-only."}
          </p>
          <div className="mt-2 flex flex-wrap items-center gap-1">
            <Button
              variant={isLive ? "default" : "ghost"}
              className="h-8 px-3 text-xs"
              disabled={voiceConnected}
              onClick={() => switchMode("live")}
            >
              <Radio className="h-3.5 w-3.5" />
              Live
            </Button>
            <Button
              variant={!isLive ? "default" : "ghost"}
              className="h-8 px-3 text-xs"
              disabled={voiceConnected}
              onClick={() => switchMode("ptt")}
            >
              <Mic className="h-3.5 w-3.5" />
              Push-to-talk
            </Button>
            <Button
              variant="ghost"
              className="h-8 px-3 text-xs"
              disabled={voiceConnected}
              title="Paste or replace the Nest JWT (localStorage)"
              onClick={() => {
                if (promptAuthToken()) {
                  window.alert("JWT saved. Click Start live / Connect.")
                }
              }}
            >
              {getAuthToken() ? "JWT ✓" : "Set JWT"}
            </Button>
          </div>
        </header>

        <section className="mb-3 flex shrink-0 flex-col items-center gap-2 border-b border-white/10 pb-3">
          {!voiceConnected ? (
            <Button
              size="lg"
              onClick={() => void connect()}
              disabled={status === "connecting"}
            >
              {status === "connecting" ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Connecting…
                </>
              ) : isLive ? (
                "Start live"
              ) : (
                "Connect"
              )}
            </Button>
          ) : isLive ? (
            <>
              <div className="relative flex items-center justify-center">
                <span className="mic-pulse absolute h-20 w-20 rounded-full bg-emerald-400/20" />
                <Button
                  size="talk"
                  variant="default"
                  className="relative z-10 bg-emerald-400 text-slate-950"
                  disabled
                >
                  <Radio className="h-5 w-5 animate-pulse" />
                  Live
                </Button>
              </div>
              <p className="flex items-center gap-2 text-sm normal-case tracking-normal text-emerald-300">
                <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-400" />
                {liveStatusLabel(live.status, live.liveStatus)}
              </p>
              <Button variant="ghost" onClick={disconnect}>
                End live
              </Button>
            </>
          ) : (
            <>
              <div className="relative flex items-center justify-center">
                {listening ? (
                  <span className="mic-pulse absolute h-20 w-20 rounded-full bg-sky-400/25" />
                ) : null}
                <Button
                  size="talk"
                  variant={listening ? "default" : "secondary"}
                  disabled={waiting}
                  className={
                    listening
                      ? "relative z-10 scale-105 bg-sky-400 text-slate-950"
                      : waiting
                        ? "relative z-10 opacity-70"
                        : "relative z-10"
                  }
                  onPointerDown={(e) => {
                    e.preventDefault()
                    if (!waiting) void ptt.press()
                  }}
                  onPointerUp={() => void ptt.release()}
                  onPointerLeave={() => void ptt.release()}
                  onContextMenu={(e) => e.preventDefault()}
                >
                  {waiting ? (
                    <Loader2 className="h-5 w-5 animate-spin" />
                  ) : (
                    <Mic
                      className={
                        "h-5 w-5" + (listening ? " animate-pulse" : "")
                      }
                    />
                  )}
                  {listening ? "Listening" : waiting ? "Wait" : "Hold"}
                </Button>
              </div>

              <p className="flex items-center gap-2 text-sm uppercase tracking-widest text-[var(--color-muted)]">
                {waiting && !speaking ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : null}
                {listening ? (
                  <span className="inline-flex items-center gap-1.5 normal-case tracking-normal text-sky-300">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-sky-400" />
                    {pttStatusLabel(ptt.status)}
                  </span>
                ) : speaking ? (
                  <span className="inline-flex items-center gap-1.5 normal-case tracking-normal text-emerald-300">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-400" />
                    {pttStatusLabel(ptt.status)}
                  </span>
                ) : (
                  pttStatusLabel(ptt.status)
                )}
              </p>

              <div className="flex items-center gap-2">
                {ptt.canStop ? (
                  <Button
                    variant="secondary"
                    onClick={ptt.stop}
                    className="border-rose-400/30 text-rose-200 hover:bg-rose-400/10"
                    title="Stop agent"
                  >
                    <Square className="h-3.5 w-3.5 fill-current" />
                    Stop
                  </Button>
                ) : null}
                <Button variant="ghost" onClick={disconnect} disabled={waiting}>
                  Disconnect
                </Button>
              </div>
            </>
          )}
        </section>

        <section className="flex min-h-0 flex-1 flex-col rounded-2xl border border-white/10 bg-[var(--color-surface)]/80 p-4">
          <div className="mb-3 flex shrink-0 items-center justify-between gap-2">
            <p className="text-xs uppercase tracking-wider text-[var(--color-muted)]">
              Chat
            </p>
            {historyLoading ? (
              <span className="inline-flex items-center gap-1.5 text-xs text-[var(--color-muted)]">
                <Loader2 className="h-3 w-3 animate-spin" />
                Loading…
              </span>
            ) : null}
          </div>
          <div
            ref={listRef}
            className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto pr-1"
          >
            {messages.length === 0 && !historyLoading ? (
              <p className="text-sm text-[var(--color-muted)]">
                {isLive
                  ? "No messages yet. Type below anytime — Start live for voice."
                  : "No messages yet. Hold the mic or type below."}
              </p>
            ) : (
              messages.map((m) => (
                <div
                  key={m.id}
                  className={
                    m.role === "user"
                      ? "rounded-xl bg-sky-400/10 px-3 py-2 text-sm"
                      : m.role === "status"
                        ? "rounded-xl border border-dashed border-white/15 px-3 py-2 text-sm text-[var(--color-muted)]"
                        : "rounded-xl bg-white/5 px-3 py-2 text-sm"
                  }
                >
                  <p className="mb-1 text-[10px] uppercase tracking-wider text-[var(--color-muted)]">
                    {m.role === "user"
                      ? "You"
                      : m.role === "status"
                        ? "Tool"
                        : "Agent"}
                    {"pending" in m && (m as { pending?: boolean }).pending
                      ? " · sending"
                      : ""}
                  </p>
                  <p className="whitespace-pre-wrap text-[var(--color-foreground)]">
                    {m.content}
                  </p>
                </div>
              ))
            )}
            {!isLive &&
            ptt.status === "transcribing" &&
            !messages.some((m) => m.role === "user" && "pending" in m && m.pending) ? (
              <p className="inline-flex items-center gap-2 text-sm text-[var(--color-muted)]">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Transcribing…
              </p>
            ) : null}
            {(isLive
              ? live.textBusy || live.status === "tool"
              : ptt.status === "thinking") ? (
              <p className="inline-flex items-center gap-2 text-sm text-[var(--color-muted)]">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                {liveStatus || (isLive ? "Thinking…" : "Thinking…")}
              </p>
            ) : null}
            {speaking ? (
              <p className="inline-flex items-center gap-2 text-sm text-[var(--color-muted)]">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Playing voice…
              </p>
            ) : null}
          </div>
          <form
            className="composer mt-3 flex shrink-0 gap-2 border-t border-white/10 pt-3"
            onSubmit={(e) => {
              e.preventDefault()
              const text = draft.trim()
              if (!text || !chatReady || waiting) return
              void sendText(text)
              setDraft("")
            }}
          >
            <input
              type="text"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              disabled={!chatReady || waiting}
              placeholder={
                isLive
                  ? textWaiting
                    ? "Wait for the agent…"
                    : chatReady
                      ? "Type a message…"
                      : "Set JWT to chat…"
                  : chatReady
                    ? waiting
                      ? "Wait for the agent…"
                      : "Type a message…"
                    : "Connect to chat…"
              }
              className="min-w-0 flex-1 rounded-xl border border-white/10 bg-black/20 px-3 py-2 text-sm text-[var(--color-foreground)] outline-none placeholder:text-[var(--color-muted)] focus:border-sky-400/40 disabled:opacity-50"
            />
            <Button
              type="submit"
              disabled={!chatReady || waiting || !draft.trim()}
              className="shrink-0"
            >
              Send
            </Button>
          </form>
          {error ? (
            <p className="mt-3 shrink-0 text-sm text-[var(--color-danger)]">
              {error}
            </p>
          ) : null}
        </section>
      </main>
    </div>
  )
}
