import { ProxyAgent, fetch as undiciFetch, type RequestInit } from "undici";

const proxyUrl = process.env.HTTP_PROXY ?? "http://127.0.0.1:1085";
const agent = new ProxyAgent({
  uri: proxyUrl,
  requestTls: { timeout: 120_000 },
  connect: { timeout: 60_000 },
});

/** Outbound internet HTTP (OpenRouter) via local proxy. */
export async function proxyFetch(url: string, init?: RequestInit) {
  return undiciFetch(url, {
    ...init,
    dispatcher: agent,
    // @ts-expect-error undici headersTimeout
    headersTimeout: 120_000,
    bodyTimeout: 120_000,
  });
}
