import { useCallback, useEffect, useState } from "react"
import { Calendar, Loader2, RefreshCw, Trash2 } from "lucide-react"
import { Button } from "./ui/button"
import { authHeaders, getAuthToken } from "../voice/authToken"

const API_BASE =
  import.meta.env.VITE_VOICE_API_URL ??
  `${location.protocol}//${location.hostname}:3003`

type IntroCall = {
  id: string
  email: string
  availability: string
  timezone: string
  channel: string
  notes: string | null
  status: string
  createdAt: string
}

export function IntroCallsPanel() {
  const [rows, setRows] = useState<IntroCall[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    if (!getAuthToken()) {
      setRows([])
      return
    }
    setLoading(true)
    setError(null)
    try {
      const res = await fetch(`${API_BASE}/intro-calls`, {
        headers: authHeaders(),
      })
      if (!res.ok) throw new Error(`Intro calls ${res.status}`)
      const body = (await res.json()) as { introCalls?: IntroCall[] }
      setRows(body.introCalls ?? [])
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load intro calls")
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void refresh()
    const t = setInterval(() => void refresh(), 15000)
    return () => clearInterval(t)
  }, [refresh])

  const setStatus = async (id: string, status: string) => {
    try {
      const res = await fetch(`${API_BASE}/intro-calls/${encodeURIComponent(id)}`, {
        method: "PATCH",
        headers: {
          ...authHeaders(),
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status }),
      })
      if (!res.ok) throw new Error(`Update ${res.status}`)
      await refresh()
    } catch (e) {
      setError(e instanceof Error ? e.message : "Update failed")
    }
  }

  const remove = async (id: string) => {
    try {
      const res = await fetch(`${API_BASE}/intro-calls/${encodeURIComponent(id)}`, {
        method: "DELETE",
        headers: authHeaders(),
      })
      if (!res.ok) throw new Error(`Delete ${res.status}`)
      await refresh()
    } catch (e) {
      setError(e instanceof Error ? e.message : "Delete failed")
    }
  }

  return (
    <div className="mt-4 flex min-h-0 flex-1 flex-col border-t border-white/10 pt-4">
      <div className="mb-2 flex items-center justify-between gap-2 px-1">
        <p className="inline-flex items-center gap-1.5 text-xs font-medium uppercase tracking-wider text-[var(--color-muted)]">
          <Calendar className="h-3.5 w-3.5" />
          Intro calls
        </p>
        <Button
          variant="ghost"
          className="h-7 px-2"
          onClick={() => void refresh()}
          title="Refresh"
        >
          {loading ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <RefreshCw className="h-3.5 w-3.5" />
          )}
        </Button>
      </div>
      {error ? (
        <p className="px-1 text-xs text-[var(--color-danger)]">{error}</p>
      ) : null}
      <ul className="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto">
        {rows.length === 0 ? (
          <li className="px-1 py-2 text-xs text-[var(--color-muted)]">
            No intro calls yet. When the agent books one, it shows up here.
          </li>
        ) : (
          rows.map((r) => (
            <li
              key={r.id}
              className="rounded-lg border border-white/10 bg-white/5 px-2 py-2 text-xs"
            >
              <p className="truncate font-medium text-[var(--color-foreground)]">
                {r.email}
              </p>
              <p className="mt-1 text-[var(--color-muted)]">
                {r.channel} · {r.timezone}
              </p>
              <p className="mt-1 whitespace-pre-wrap text-[var(--color-foreground)]/90">
                {r.availability}
              </p>
              <div className="mt-2 flex items-center gap-1">
                <span className="rounded bg-white/10 px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-[var(--color-muted)]">
                  {r.status}
                </span>
                {r.status === "pending" ? (
                  <button
                    type="button"
                    className="ml-auto text-[10px] text-emerald-300 hover:underline"
                    onClick={() => void setStatus(r.id, "contacted")}
                  >
                    Mark contacted
                  </button>
                ) : (
                  <span className="ml-auto" />
                )}
                <button
                  type="button"
                  className="rounded p-0.5 text-[var(--color-muted)] hover:bg-white/10 hover:text-rose-300"
                  title="Delete"
                  onClick={() => void remove(r.id)}
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              </div>
            </li>
          ))
        )}
      </ul>
    </div>
  )
}
