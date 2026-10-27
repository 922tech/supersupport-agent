/** Resolve the browser JWT used for Nest HTTP + voice WebSocket. */

const STORAGE_KEYS = [
  "access_token",
  "token",
  "jwt",
  "supersupport_jwt",
  "Authorization",
] as const

/** JWTs are base64url — strip whitespace / accidental paste junk. */
function sanitizeJwt(raw: string): string {
  return (raw || "")
    .replace(/^Bearer\s+/i, "")
    .replace(/[\s\u200b-\u200d\ufeff"'`]+/g, "")
    .trim()
}

export function getAuthToken(): string {
  const fromEnv =
    (import.meta.env.VITE_JWT as string | undefined) ||
    (import.meta.env.VITE_ACCESS_TOKEN as string | undefined) ||
    ""
  const envTok = sanitizeJwt(fromEnv)
  if (envTok) return envTok

  if (typeof localStorage === "undefined") return ""
  for (const key of STORAGE_KEYS) {
    const raw = localStorage.getItem(key)
    if (!raw) continue
    const v = sanitizeJwt(raw)
    if (v) return v
  }
  return ""
}

export function authHeaders(
  extra?: Record<string, string>,
): Record<string, string> {
  const headers: Record<string, string> = {}
  if (extra) {
    for (const [k, v] of Object.entries(extra)) {
      if (v == null) continue
      const s = String(v).replace(/[\r\n\0]/g, "")
      if (!k || !s) continue
      headers[k] = s
    }
  }
  const token = getAuthToken()
  if (token) headers.Authorization = `Bearer ${token}`
  return headers
}

export function voiceWsUrl(base: string): string {
  const token = getAuthToken()
  if (!token) return base
  const u = new URL(base, window.location.href)
  u.searchParams.set("token", token)
  return u.toString()
}

/** Persist JWT for Nest HTTP + voice WS (preferred key: access_token). */
export function setAuthToken(token: string): void {
  const v = sanitizeJwt(token)
  if (!v || typeof localStorage === "undefined") return
  localStorage.setItem("access_token", v)
}

/**
 * If no JWT is stored (and none from VITE_*), prompt the user and save it.
 * Returns the token (possibly empty if cancelled).
 */
export function ensureAuthToken(): string {
  const existing = getAuthToken()
  if (existing) return existing
  if (typeof window === "undefined") return ""
  const entered = window.prompt(
    "SuperSupport needs a JWT to connect.\n\nPaste your access token:",
  )
  const v = sanitizeJwt(entered || "")
  if (!v) {
    window.alert("No JWT set. You can Connect again after pasting a token.")
    return ""
  }
  setAuthToken(v)
  return v
}
