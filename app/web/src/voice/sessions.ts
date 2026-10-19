export type ChatSession = {
  id: string
  title: string
  createdAt: number
  updatedAt: number
}

const LIST_KEY = "supersupport_sessions"
const ACTIVE_KEY = "supersupport_session_id"

function readList(): ChatSession[] {
  try {
    const raw = localStorage.getItem(LIST_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw) as ChatSession[]
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

function writeList(sessions: ChatSession[]) {
  localStorage.setItem(LIST_KEY, JSON.stringify(sessions))
}

export function loadSessions(): ChatSession[] {
  return readList().sort((a, b) => b.updatedAt - a.updatedAt)
}

export function loadActiveSessionId(): string {
  try {
    return localStorage.getItem(ACTIVE_KEY) ?? ""
  } catch {
    return ""
  }
}

export function setActiveSessionId(id: string) {
  if (id) localStorage.setItem(ACTIVE_KEY, id)
}

/** Ensure session exists in the list; bump updatedAt; optional title. */
export function upsertSession(
  id: string,
  opts?: { title?: string; touch?: boolean },
): ChatSession[] {
  if (!id) return loadSessions()
  const now = Date.now()
  const list = readList()
  const i = list.findIndex((s) => s.id === id)
  if (i >= 0) {
    const cur = list[i]!
    list[i] = {
      ...cur,
      title: opts?.title?.trim() || cur.title,
      updatedAt: opts?.touch === false ? cur.updatedAt : now,
    }
  } else {
    list.unshift({
      id,
      title: opts?.title?.trim() || "New chat",
      createdAt: now,
      updatedAt: now,
    })
  }
  writeList(list)
  setActiveSessionId(id)
  return loadSessions()
}

export function createSessionId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID()
  }
  return `sess-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
}

export function renameSession(id: string, title: string): ChatSession[] {
  return upsertSession(id, { title, touch: false })
}

export function deleteSession(id: string): { sessions: ChatSession[]; activeId: string } {
  const list = readList().filter((s) => s.id !== id)
  writeList(list)
  let active = loadActiveSessionId()
  if (active === id) {
    active = list[0]?.id ?? ""
    if (active) setActiveSessionId(active)
    else localStorage.removeItem(ACTIVE_KEY)
  }
  return { sessions: loadSessions(), activeId: active }
}
