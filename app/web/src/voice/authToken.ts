/** Resolve the browser JWT used for Nest HTTP + voice WebSocket. */

const STORAGE_KEYS = [
  "access_token",
  "token",
  "jwt",
  "supersupport_jwt",
  "Authorization",
] as const

export function getAuthToken(): string {
  const fromEnv =
    (import.meta.env.VITE_JWT as string | undefined) ||
    (import.meta.env.VITE_ACCESS_TOKEN as string | undefined) ||
    ""
  if (fromEnv.trim()) return fromEnv.trim()

  if (typeof localStorage === "undefined") return ""
  for (const key of STORAGE_KEYS) {
    const raw = localStorage.getItem(key)
    if (!raw) continue
    const v = raw.trim()
    if (!v) continue
    if (/^Bearer\s+/i.test(v)) return v.replace(/^Bearer\s+/i, "").trim()
    return v
  }
  return ""
}

export function authHeaders(extra?: HeadersInit): HeadersInit {
  const token = getAuthToken()
  const headers: Record<string, string> = {
    ...(extra as Record<string, string> | undefined),
  }
  if (token) headers.Authorization = `Bearer ${token}`
  return headers
}

export function voiceWsUrl(base: string): string {
  const token = getAuthToken()
  if (!token) return base
  const u = new URL(base, window.location.href)
  u.searchParams.set("token", token)
  // URL may be ws(s): — keep as string
  return u.toString()
}
