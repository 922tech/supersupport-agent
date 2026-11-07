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
    approvalMode?: "confirm" | "auto",
    locale?: string,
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
        approval_mode: approvalMode || undefined,
        locale: locale || undefined,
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

  /**
   * Open harness /v1/turn/stream (raw Response). Caller pipes NDJSON to the client.
   */
  async openTurnStream(opts: {
    text: string;
    sessionId?: string;
    userId?: string;
    interrupted?: boolean;
    speak?: boolean;
    signal?: AbortSignal;
  }): Promise<globalThis.Response> {
    return fetch(`${this.baseUrl()}/v1/turn/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: opts.text,
        session_id: opts.sessionId || undefined,
        user_id: opts.userId || undefined,
        interrupted: !!opts.interrupted,
        speak: opts.speak ?? false,
      }),
      signal: opts.signal,
    });
  }

    /** Non-stream text turn (speak=false). For the web composer — not LiveKit. */
  async turn(opts: {
    text: string;
    sessionId?: string;
    userId?: string;
    interrupted?: boolean;
    signal?: AbortSignal;
  }): Promise<HarnessTurnResult> {
    const res = await fetch(`${this.baseUrl()}/v1/turn`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: opts.text,
        session_id: opts.sessionId || undefined,
        user_id: opts.userId || undefined,
        interrupted: !!opts.interrupted,
        speak: false,
      }),
      signal: opts.signal,
    });
    const body = (await res.json().catch(() => ({}))) as {
      reply?: string;
      session_id?: string;
      detail?: string;
    };
    if (!res.ok) {
      this.log.error(`Harness turn ${res.status}: ${JSON.stringify(body)}`);
      throw new Error(
        typeof body.detail === "string"
          ? body.detail
          : body.detail
            ? JSON.stringify(body.detail)
            : "Harness turn failed",
      );
    }
    return {
      reply: body.reply ?? "",
      sessionId: body.session_id ?? opts.sessionId ?? "",
      audioStreamed: false,
    };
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
}
