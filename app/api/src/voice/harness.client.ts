import { Injectable, Logger } from "@nestjs/common";
import { ConfigService } from "@nestjs/config";

export type HarnessTurnResult = {
  reply: string;
  sessionId: string;
  /** True if harness already streamed TTS PCM for this turn. */
  audioStreamed: boolean;
};

export type HarnessHistoryMessage = {
  turnIndex: number;
  role: string;
  content: string;
  turnId: string;
  createdAt: string;
};

export type HarnessHistoryResult = {
  sessionId: string;
  messages: HarnessHistoryMessage[];
};

export type HarnessStatusHandler = (text: string) => void;
export type HarnessTokenHandler = (text: string) => void;
export type HarnessTokenClearHandler = () => void;
export type HarnessAudioStartHandler = (sampleRate: number) => void;
export type HarnessAudioChunkHandler = (pcm: Buffer) => void;
export type HarnessAudioEndHandler = () => void;
export type HarnessAudioAbortHandler = () => void;

export class TurnCancelledError extends Error {
  constructor(message = "Turn cancelled") {
    super(message);
    this.name = "TurnCancelledError";
  }
}

@Injectable()
export class HarnessClient {
  private readonly log = new Logger(HarnessClient.name);

  constructor(private readonly config: ConfigService) {}

  private baseUrl(): string {
    return (
      this.config.get<string>("HARNESS_HTTP_URL") ?? "http://127.0.0.1:8001"
    );
  }

  /**
   * Stream a turn from the harness (NDJSON).
   * Forwards status, tokens, and live TTS audio as they arrive.
   */
  async runTurn(
    transcript: string,
    sessionId?: string,
    interrupted = false,
    onStatus?: HarnessStatusHandler,
    signal?: AbortSignal,
    onToken?: HarnessTokenHandler,
    onTokenClear?: HarnessTokenClearHandler,
    onAudioStart?: HarnessAudioStartHandler,
    onAudioChunk?: HarnessAudioChunkHandler,
    onAudioEnd?: HarnessAudioEndHandler,
    onAudioAbort?: HarnessAudioAbortHandler,
    userId?: string,
    speak = true,
  ): Promise<HarnessTurnResult> {
    if (signal?.aborted) {
      throw new TurnCancelledError();
    }

    const res = await fetch(`${this.baseUrl()}/v1/turn/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: transcript,
        session_id: sessionId || undefined,
        user_id: userId || undefined,
        interrupted: !!interrupted,
        speak: !!speak,
      }),
      signal,
    });

    if (!res.ok) {
      const body = (await res.json().catch(() => ({}))) as {
        detail?: string;
      };
      this.log.error(`Harness ${res.status}: ${JSON.stringify(body)}`);
      throw new Error(body.detail ?? "Harness request failed");
    }
    if (!res.body) {
      throw new Error("Harness stream has no body");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let reply = "";
    let sid = sessionId ?? "";
    let audioStreamed = false;

    const onAbort = () => {
      void reader.cancel().catch(() => undefined);
    };
    signal?.addEventListener("abort", onAbort, { once: true });

    try {
      while (true) {
        if (signal?.aborted) {
          throw new TurnCancelledError();
        }
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed) continue;
          let msg: {
            type?: string;
            text?: string;
            reply?: string;
            session_id?: string;
            message?: string;
            data?: string;
            sampleRate?: number;
          };
          try {
            msg = JSON.parse(trimmed) as typeof msg;
          } catch {
            continue;
          }
          if (msg.type === "status" && msg.text) {
            onStatus?.(msg.text);
          } else if (msg.type === "token" && msg.text != null) {
            onToken?.(msg.text);
          } else if (msg.type === "token_clear") {
            onTokenClear?.();
          } else if (msg.type === "audio.start") {
            audioStreamed = true;
            onAudioStart?.(msg.sampleRate ?? 24000);
          } else if (msg.type === "audio" && msg.data) {
            audioStreamed = true;
            onAudioChunk?.(Buffer.from(msg.data, "base64"));
          } else if (msg.type === "audio.end") {
            onAudioEnd?.();
          } else if (msg.type === "audio.abort") {
            onAudioAbort?.();
          } else if (msg.type === "final") {
            reply = msg.reply ?? "";
            sid = msg.session_id ?? sid;
          } else if (msg.type === "error") {
            throw new Error(msg.message ?? "Harness stream error");
          }
        }
      }
    } catch (e) {
      if (
        signal?.aborted ||
        (e instanceof Error && e.name === "AbortError")
      ) {
        throw new TurnCancelledError();
      }
      throw e;
    } finally {
      signal?.removeEventListener("abort", onAbort);
    }

    if (signal?.aborted) {
      throw new TurnCancelledError();
    }

    return { reply, sessionId: sid, audioStreamed };
  }

  async getHistory(sessionId: string): Promise<HarnessHistoryResult> {
    const sid = (sessionId || "").trim();
    if (!sid) {
      return { sessionId: "", messages: [] };
    }
    const res = await fetch(
      `${this.baseUrl()}/v1/sessions/${encodeURIComponent(sid)}/history`,
    );
    const body = (await res.json()) as {
      session_id?: string;
      messages?: {
        turn_index: number;
        role: string;
        content: string;
        turn_id: string;
        created_at: string;
      }[];
      detail?: string;
    };
    if (!res.ok) {
      this.log.error(`Harness history ${res.status}: ${JSON.stringify(body)}`);
      throw new Error(body.detail ?? "Harness history failed");
    }
    return {
      sessionId: body.session_id ?? sid,
      messages: (body.messages ?? []).map((m) => ({
        turnIndex: m.turn_index,
        role: m.role,
        content: m.content,
        turnId: m.turn_id,
        createdAt: m.created_at,
      })),
    };
  }

  async listTools(): Promise<{
    tools: Array<{
      type: "function";
      name: string;
      description: string;
      parameters: Record<string, unknown>;
    }>;
  }> {
    const res = await fetch(`${this.baseUrl()}/v1/tools`);
    if (!res.ok) {
      const body = (await res.json().catch(() => ({}))) as { detail?: string };
      throw new Error(body.detail ?? `Harness tools list failed (${res.status})`);
    }
    return (await res.json()) as {
      tools: Array<{
        type: "function";
        name: string;
        description: string;
        parameters: Record<string, unknown>;
      }>;
    };
  }

  async callTool(
    name: string,
    arguments_: Record<string, unknown>,
    sessionId?: string,
    userId?: string,
  ): Promise<{ name: string; output: string }> {
    const res = await fetch(`${this.baseUrl()}/v1/tools/call`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name,
        arguments: arguments_ || {},
        session_id: sessionId || undefined,
        user_id: userId || undefined,
      }),
    });
    if (!res.ok) {
      const body = (await res.json().catch(() => ({}))) as { detail?: string };
      throw new Error(body.detail ?? `Harness tool call failed (${res.status})`);
    }
    return (await res.json()) as { name: string; output: string };
  }

  /** Harness live WebRTC SDP exchange (OpenAI Realtime). */
  async liveSession(
    sdp: string,
    sessionId?: string,
    userId?: string,
  ): Promise<string> {
    const res = await fetch(`${this.baseUrl()}/v1/live/session`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sdp,
        session_id: sessionId || undefined,
        user_id: userId || undefined,
      }),
    });
    const text = await res.text();
    if (!res.ok) {
      let detail = text;
      try {
        detail = (JSON.parse(text) as { error?: string; detail?: string }).error
          || (JSON.parse(text) as { detail?: string }).detail
          || text;
      } catch { /* raw */ }
      throw new Error(detail || `Harness live session failed (${res.status})`);
    }
    return text;
  }

  async liveToolCall(
    name: string,
    arguments_: Record<string, unknown>,
    sessionId?: string,
    userId?: string,
  ): Promise<{ name: string; output: string }> {
    const res = await fetch(`${this.baseUrl()}/v1/live/tools/call`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name,
        arguments: arguments_ || {},
        session_id: sessionId || undefined,
        user_id: userId || undefined,
      }),
    });
    if (!res.ok) {
      const body = (await res.json().catch(() => ({}))) as { detail?: string; error?: string };
      throw new Error(body.detail || body.error || `Harness live tool failed (${res.status})`);
    }
    return (await res.json()) as { name: string; output: string };
  }

  async liveTurnCommit(payload: {
    sessionId: string;
    userId?: string;
    userText?: string;
    assistantText?: string;
    toolRows?: Array<{
      name?: string;
      call_id?: string;
      content?: string;
      output?: string;
    }>;
    interrupted?: boolean;
  }): Promise<{ ok: boolean; committed: number; interrupted: boolean }> {
    const res = await fetch(`${this.baseUrl()}/v1/live/turns/commit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: payload.sessionId,
        user_id: payload.userId,
        user_text: payload.userText,
        assistant_text: payload.assistantText,
        tool_rows: payload.toolRows,
        interrupted: !!payload.interrupted,
      }),
    });
    if (!res.ok) {
      const body = (await res.json().catch(() => ({}))) as { detail?: string; error?: string };
      throw new Error(body.detail || body.error || `Harness live commit failed (${res.status})`);
    }
    return (await res.json()) as {
      ok: boolean;
      committed: number;
      interrupted: boolean;
    };
  }
}
