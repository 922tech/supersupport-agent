import { authHeaders, getAuthToken } from "./authToken"

export type ChatSession = {
  id: string
  title: string
  createdAt: number
  updatedAt: number
}

const ACTIVE_KEY = "supersupport_session_id"
const SESSION_QUERY = "session_id"

/** Read active session from ?session_id= (shareable URL). */
export function readSessionIdFromUrl(): string {
  try {
    const v = new URLSearchParams(window.location.search).get(SESSION_QUERY)
    return (v || "").trim()
  } catch {
    return ""
  }
}

/** Keep ?session_id= in sync with the active chat. */
export function writeSessionIdToUrl(id: string, replace = true): void {
  try {
    const url = new URL(window.location.href)
    const next = (id || "").trim()
    if (next) url.searchParams.set(SESSION_QUERY, next)
    else url.searchParams.delete(SESSION_QUERY)
    const href = url.pathname + url.search + url.hash
    if (replace) window.history.replaceState(window.history.state, "", href)
    else window.history.pushState(window.history.state, "", href)
  } catch {
    /* ignore */
  }
}

const API_BASE =
  import.meta.env.VITE_VOICE_API_URL ??
  `${location.protocol}//${location.hostname}:3003`

function toChatSession(row: {
  sessionId?: string
  id?: string
  title?: string | null
  createdAt?: string
  updatedAt?: string
}): ChatSession {
  const id = (row.sessionId || row.id || "").trim()
  const createdAt = row.createdAt ? Date.parse(row.createdAt) : Date.now()
  const updatedAt = row.updatedAt ? Date.parse(row.updatedAt) : createdAt
  return {
    id,
    title: (row.title || "").trim() || "New chat",
    createdAt: Number.isFinite(createdAt) ? createdAt : Date.now(),
    updatedAt: Number.isFinite(updatedAt) ? updatedAt : Date.now(),
  }
}

export function loadActiveSessionId(): string {
  const fromUrl = readSessionIdFromUrl()
  if (fromUrl) return fromUrl
  try {
    return localStorage.getItem(ACTIVE_KEY) ?? ""
  } catch {
    return ""
  }
}

export function setActiveSessionId(id: string, pushUrl = false) {
  try {
    if (id) localStorage.setItem(ACTIVE_KEY, id)
    else localStorage.removeItem(ACTIVE_KEY)
  } catch {
    /* ignore */
  }
  writeSessionIdToUrl(id, !pushUrl)
}

export function createSessionId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID()
  }
  return `sess-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
}

/** GET /sessions — source of truth for the sidebar list. */
export async function fetchSessions(): Promise<ChatSession[]> {
  if (!getAuthToken()) return []
  const res = await fetch(`${API_BASE}/sessions`, {
    headers: authHeaders(),
  })
  if (!res.ok) {
    throw new Error(`Sessions ${res.status}`)
  }
  const body = (await res.json()) as {
    sessions?: {
      sessionId?: string
      id?: string
      title?: string | null
      createdAt?: string
      updatedAt?: string
    }[]
  }
  return (body.sessions ?? [])
    .map(toChatSession)
    .filter((s) => s.id)
    .sort((a, b) => b.updatedAt - a.updatedAt)
}

/** POST /sessions — create or touch a mapping. */
export async function createOrTouchSession(
  sessionId: string,
  title?: string,
): Promise<ChatSession> {
  const res = await fetch(`${API_BASE}/sessions`, {
    method: "POST",
    headers: {
      ...authHeaders(),
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      sessionId,
      title: title?.trim() || undefined,
    }),
  })
  if (!res.ok) {
    throw new Error(`Create session ${res.status}`)
  }
  const body = (await res.json()) as {
    sessionId: string
    title?: string | null
    createdAt?: string
    updatedAt?: string
  }
  setActiveSessionId(body.sessionId)
  return toChatSession(body)
}

/** PUT /sessions/:id — update title / bump activity. */
export async function updateSession(
  sessionId: string,
  title?: string,
): Promise<ChatSession> {
  const res = await fetch(
    `${API_BASE}/sessions/${encodeURIComponent(sessionId)}`,
    {
      method: "PUT",
      headers: {
        ...authHeaders(),
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ title: title?.trim() || undefined }),
    },
  )
  if (!res.ok) {
    throw new Error(`Update session ${res.status}`)
  }
  const body = (await res.json()) as {
    sessionId: string
    title?: string | null
    createdAt?: string
    updatedAt?: string
  }
  return toChatSession({
    ...body,
    createdAt: body.createdAt,
  })
}

/** DELETE /sessions/:id */
export async function deleteRemoteSession(sessionId: string): Promise<void> {
  const res = await fetch(
    `${API_BASE}/sessions/${encodeURIComponent(sessionId)}`,
    {
      method: "DELETE",
      headers: authHeaders(),
    },
  )
  if (!res.ok && res.status !== 404) {
    throw new Error(`Delete session ${res.status}`)
  }
}
