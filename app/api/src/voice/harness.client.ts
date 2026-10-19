import { Injectable, Logger } from "@nestjs/common";
import { ConfigService } from "@nestjs/config";

export type HarnessTurnResult = {
  reply: string;
  sessionId: string;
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
      this.config.get<string>("HARNESS_HTTP_URL") ?? "http://127.0.0.1:8000"
    );
  }

  /**
   * Stream a turn from the harness (NDJSON). Invokes onStatus for wait lines.
   */
  async runTurn(
    transcript: string,
    sessionId?: string,
    interrupted = false,
    onStatus?: HarnessStatusHandler,
    signal?: AbortSignal,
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
        interrupted: !!interrupted,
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
          };
          try {
            msg = JSON.parse(trimmed) as typeof msg;
          } catch {
            continue;
          }
          if (msg.type === "status" && msg.text) {
            onStatus?.(msg.text);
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

    return { reply, sessionId: sid };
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
}
