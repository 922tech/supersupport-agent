import { Logger } from "@nestjs/common";
import {
  ConnectedSocket,
  MessageBody,
  OnGatewayConnection,
  SubscribeMessage,
  WebSocketGateway,
} from "@nestjs/websockets";
import type { IncomingMessage } from "http";
import type WebSocket from "ws";
import { JwtAuthService } from "../auth/jwt-auth.service";
import { UserSessionService } from "../auth/user-session.service";
import { OpenRouterService } from "./openrouter.service";
import { HarnessClient, TurnCancelledError } from "./harness.client";

/**
 * OpenRouter Whisper has no SSE stream. Live captions = keep re-running Whisper
 * on the growing PCM buffer while PTT is held (turbo for partials, full model on end).
 */
/** First live Whisper once we have ~0.5s of audio. */
const LIVE_STT_MIN_BYTES = 16000 * 2 * 0.5;
/** Re-run when ~0.4s of new audio arrived since the last snapshot. */
const LIVE_STT_STEP_BYTES = 16000 * 2 * 0.4;
/** Tick while listening so Whisper keeps catching up even if audio is sparse. */
const LIVE_STT_TICK_MS = 450;

type ClientState = {
  chunks: Buffer[];
  busy: boolean;
  sessionId?: string;
  userId?: string;
  /** True if the user started a new turn before the prior turn fully finished. */
  lastInterrupted?: boolean;
  speaking?: boolean;
  /** AbortController for the in-flight turn (STT / harness / TTS). */
  turnAbort?: AbortController;
  /** Listening (PTT held); binary mic frames accepted. */
  listening?: boolean;
  /** Bytes covered by the last completed live Whisper call. */
  lastPartialBytes: number;
  partialSttRunning: boolean;
  /** More audio arrived while a Whisper call was in flight — run again after. */
  partialSttPending: boolean;
  partialSttAbort?: AbortController;
  liveSttTimer?: ReturnType<typeof setInterval>;
  latestPartial?: string;
};

@WebSocketGateway({ path: "/voice" })
export class VoiceGateway implements OnGatewayConnection {
  private readonly log = new Logger(VoiceGateway.name);
  private readonly state = new WeakMap<WebSocket, ClientState>();

  constructor(
    private readonly openRouter: OpenRouterService,
    private readonly harness: HarnessClient,
    private readonly jwt: JwtAuthService,
    private readonly userSessions: UserSessionService,
  ) {}

  handleConnection(client: WebSocket, req?: IncomingMessage) {
    this.state.set(client, {
      chunks: [],
      busy: false,
      lastInterrupted: false,
      speaking: false,
      listening: false,
      lastPartialBytes: 0,
      partialSttRunning: false,
      partialSttPending: false,
    });
    client.on("message", (data, isBinary) => {
      void this.onRawMessage(client, data, !!isBinary);
    });
    void this.authSocket(client, req);
  }

  private async authSocket(client: WebSocket, req?: IncomingMessage) {
    const st = this.state.get(client);
    if (!st) return;
    try {
      const token = this.tokenFromUpgrade(req);
      const user = await this.jwt.authenticate(token);
      st.userId = user.userId;
      this.send(client, {
        type: "auth.ok",
        userId: user.userId,
      });
      this.send(client, { type: "status", value: "ready" });
    } catch (e) {
      const message = e instanceof Error ? e.message : "Unauthorized";
      this.log.warn(`WS auth failed: ${message}`);
      this.send(client, { type: "error", message: "Unauthorized — JWT required" });
      this.send(client, { type: "status", value: "error" });
      try {
        client.close(1008, "Unauthorized");
      } catch {
        /* ignore */
      }
    }
  }

  private tokenFromUpgrade(req?: IncomingMessage): string | null {
    if (!req?.url) return null;
    try {
      const url = new URL(req.url, "http://localhost");
      const q =
        url.searchParams.get("token") ||
        url.searchParams.get("access_token") ||
        url.searchParams.get("jwt");
      if (q) return q;
    } catch {
      /* ignore */
    }
    return this.jwt.bearerFromHeader(req.headers?.authorization);
  }

  private stopLiveSttTimer(st: ClientState): void {
    if (st.liveSttTimer) {
      clearInterval(st.liveSttTimer);
      st.liveSttTimer = undefined;
    }
  }

  private abortPartialStt(st: ClientState): void {
    this.stopLiveSttTimer(st);
    if (st.partialSttAbort) {
      try {
        st.partialSttAbort.abort();
      } catch {
        /* ignore */
      }
      st.partialSttAbort = undefined;
    }
    st.partialSttRunning = false;
    st.partialSttPending = false;
  }

  private cancelTurn(st: ClientState, markInterrupted = true): boolean {
    const hadWork =
      st.busy ||
      st.speaking ||
      !!st.turnAbort ||
      st.chunks.length > 0 ||
      !!st.listening;
    if (markInterrupted && (st.busy || st.speaking)) {
      st.lastInterrupted = true;
    }
    this.abortPartialStt(st);
    st.chunks = [];
    st.speaking = false;
    st.listening = false;
    st.lastPartialBytes = 0;
    st.latestPartial = undefined;
    if (st.turnAbort) {
      try {
        st.turnAbort.abort();
      } catch {
        /* ignore */
      }
    }
    return hadWork;
  }

  /**
   * Keep Whisper running on the live buffer: if a call is in flight, mark pending
   * and chain another as soon as it finishes so captions stay close to speech.
   */
  private kickLiveStt(client: WebSocket, st: ClientState): void {
    if (!st.listening || st.busy) return;
    const audioLen = st.chunks.reduce((n, b) => n + b.length, 0);
    if (audioLen < LIVE_STT_MIN_BYTES) return;
    if (
      st.lastPartialBytes > 0 &&
      audioLen - st.lastPartialBytes < LIVE_STT_STEP_BYTES
    ) {
      return;
    }
    if (st.partialSttRunning) {
      st.partialSttPending = true;
      return;
    }
    void this.runLiveWhisper(client, st);
  }

  private async runLiveWhisper(client: WebSocket, st: ClientState): Promise<void> {
    if (!st.listening || st.busy || st.partialSttRunning) return;
    const audio = Buffer.concat(st.chunks);
    if (audio.length < LIVE_STT_MIN_BYTES) return;
    if (audio.length <= st.lastPartialBytes && st.lastPartialBytes > 0) {
      st.partialSttPending = false;
      return;
    }

    st.partialSttRunning = true;
    st.partialSttPending = false;
    const ac = new AbortController();
    st.partialSttAbort = ac;
    const snapshotLen = audio.length;
    try {
      const text = await this.openRouter.transcribeAudio(
        audio,
        "pcm",
        ac.signal,
        { model: this.openRouter.livePartialModel(), lenient: true },
      );
      if (ac.signal.aborted || !st.listening || st.busy) return;
      const trimmed = (text || "").trim();
      if (trimmed && trimmed !== st.latestPartial) {
        st.latestPartial = trimmed;
        this.send(client, { type: "transcript", text: trimmed, partial: true });
      }
      st.lastPartialBytes = snapshotLen;
    } catch (e) {
      if (!(e instanceof TurnCancelledError) && !ac.signal.aborted) {
        this.log.warn(
          `Live Whisper failed: ${e instanceof Error ? e.message : e}`,
        );
      }
    } finally {
      if (st.partialSttAbort === ac) {
        st.partialSttAbort = undefined;
      }
      st.partialSttRunning = false;
      if (st.partialSttPending && st.listening && !st.busy) {
        st.partialSttPending = false;
        void this.runLiveWhisper(client, st);
      }
    }
  }

  private async onRawMessage(
    client: WebSocket,
    data: WebSocket.RawData,
    isBinary: boolean,
  ) {
    const st = this.state.get(client);
    if (!st) return;

    if (isBinary) {
      // Ignore late audio once a turn is running or after cancel.
      if (st.busy || !st.listening) return;
      const buf = Buffer.isBuffer(data)
        ? data
        : Buffer.from(data as ArrayBuffer);
      st.chunks.push(buf);
      this.kickLiveStt(client, st);
      return;
    }

    let msg: {
      type?: string;
      format?: string;
      sessionId?: string;
      text?: string;
    };
    try {
      msg = JSON.parse(data.toString()) as {
        type?: string;
        format?: string;
        sessionId?: string;
        text?: string;
      };
    } catch {
      return;
    }

    if (msg.type === "session.start" && msg.sessionId) {
      if (!st.userId) {
        this.send(client, { type: "error", message: "Unauthorized" });
        return;
      }
      st.sessionId = msg.sessionId;
      void this.userSessions
        .ensureOwned(st.userId, msg.sessionId)
        .catch((e) => {
          this.log.warn(
            `session map failed: ${e instanceof Error ? e.message : e}`,
          );
          this.send(client, {
            type: "error",
            message: "Could not bind session to user",
          });
        });
      return;
    }

    if (msg.type === "turn.cancel" || msg.type === "agent.stop") {
      this.cancelTurn(st, true);
      this.send(client, { type: "cancelled" });
      this.send(client, { type: "status", value: "ready" });
      return;
    }

    if (msg.type === "turn.text") {
      const finalText = (msg.text || "").trim();
      if (!finalText) {
        this.send(client, { type: "error", message: "Empty message" });
        return;
      }
      if (st.busy) return;
      // Interrupt voice capture / in-flight work.
      if (st.listening || st.speaking || st.turnAbort) {
        this.cancelTurn(st, true);
      }
      st.listening = false;
      this.stopLiveSttTimer(st);
      this.abortPartialStt(st);
      st.chunks = [];
      st.busy = true;
      const turnAbort = new AbortController();
      st.turnAbort = turnAbort;
      const signal = turnAbort.signal;
      try {
        this.send(client, {
          type: "transcript",
          text: finalText,
          partial: false,
        });
        this.send(client, { type: "status", value: "thinking" });
        const wasInterrupted = !!st.lastInterrupted;
        st.lastInterrupted = false;

        const result = await this.harness.runTurn(
          finalText,
          st.sessionId,
          wasInterrupted,
          (statusText) => {
            if (!signal.aborted) {
              this.send(client, { type: "agent.status", text: statusText });
            }
          },
          signal,
          (token) => {
            if (!signal.aborted) {
              this.send(client, { type: "agent.delta", text: token });
            }
          },
          () => {
            if (!signal.aborted) {
              this.send(client, { type: "agent.delta_clear" });
            }
          },
          undefined,
          undefined,
          undefined,
          undefined,
          st.userId,
          false, // speak=false — text chat, no TTS
        );
        if (signal.aborted) throw new TurnCancelledError();

        st.sessionId = result.sessionId || st.sessionId;
        if (st.userId && st.sessionId) {
          void this.userSessions.ensureOwned(st.userId, st.sessionId).catch(
            (e) =>
              this.log.warn(
                `session map failed: ${e instanceof Error ? e.message : e}`,
              ),
          );
        }
        this.send(client, {
          type: "session",
          sessionId: st.sessionId,
        });
        this.send(client, { type: "agent.reply", text: result.reply });
        // No Nest TTS fallback for text turns.
        st.speaking = false;
        this.send(client, { type: "status", value: "ready" });
      } catch (e) {
        if (e instanceof TurnCancelledError || signal.aborted) {
          this.log.log("Text turn cancelled by client");
          st.speaking = false;
          this.send(client, { type: "cancelled" });
          this.send(client, { type: "status", value: "ready" });
        } else {
          const message = e instanceof Error ? e.message : "Turn failed";
          this.log.error(message);
          this.send(client, { type: "error", message });
          st.speaking = false;
          this.send(client, { type: "status", value: "error" });
        }
      } finally {
        if (st.turnAbort === turnAbort) {
          st.turnAbort = undefined;
        }
        st.busy = false;
      }
      return;
    }

    if (msg.type === "turn.start") {
      // Starting a new capture interrupts any in-flight agent work.
      if (st.busy || st.speaking) {
        this.cancelTurn(st, true);
      }
      this.abortPartialStt(st);
      st.chunks = [];
      st.speaking = false;
      st.listening = true;
      st.lastPartialBytes = 0;
      st.partialSttPending = false;
      st.latestPartial = undefined;
      this.send(client, { type: "status", value: "listening" });
      // Poll so Whisper keeps re-running while the user holds PTT.
      st.liveSttTimer = setInterval(() => {
        this.kickLiveStt(client, st);
      }, LIVE_STT_TICK_MS);
      return;
    }

    if (msg.type === "turn.end") {
      if (st.busy) return;
      st.listening = false;
      this.stopLiveSttTimer(st);
      this.abortPartialStt(st);
      st.busy = true;
      const turnAbort = new AbortController();
      st.turnAbort = turnAbort;
      const signal = turnAbort.signal;

      try {
        const audio = Buffer.concat(st.chunks);
        st.chunks = [];
        if (audio.length < 3200) {
          throw new Error("Audio too short — hold and speak a bit longer");
        }
        const format = msg.format ?? "pcm";
        this.send(client, { type: "status", value: "transcribing" });
        const text = await this.openRouter.transcribeAudio(
          audio,
          format,
          signal,
        );
        if (signal.aborted) throw new TurnCancelledError();

        const finalText = (text || "").trim() || st.latestPartial || "";
        st.latestPartial = undefined;
        this.send(client, {
          type: "transcript",
          text: finalText,
          partial: false,
        });
        this.send(client, { type: "status", value: "thinking" });
        const wasInterrupted = !!st.lastInterrupted;
        st.lastInterrupted = false;

        // Coalesce harness PCM (~120ms) before WS binary frames.
        const minSend = 24000 * 2 * 0.12;
        let pending = Buffer.alloc(0);
        let audioOpen = false;
        const flushAudio = (force = false) => {
          if (signal.aborted) return;
          const evenLen = pending.length - (pending.length % 2);
          if (evenLen < 2) return;
          if (!force && evenLen < minSend) return;
          const n = force
            ? evenLen
            : Math.floor(evenLen / minSend) * minSend;
          if (n < 2) return;
          if (client.readyState === client.OPEN) {
            client.send(pending.subarray(0, n));
          }
          pending = Buffer.from(pending.subarray(n));
        };

        const result = await this.harness.runTurn(
          finalText,
          st.sessionId,
          wasInterrupted,
          (statusText) => {
            if (!signal.aborted) {
              this.send(client, { type: "agent.status", text: statusText });
            }
          },
          signal,
          (token) => {
            if (!signal.aborted) {
              this.send(client, { type: "agent.delta", text: token });
            }
          },
          () => {
            if (!signal.aborted) {
              this.send(client, { type: "agent.delta_clear" });
            }
          },
          (sampleRate) => {
            if (signal.aborted) return;
            st.speaking = true;
            audioOpen = true;
            this.send(client, { type: "status", value: "speaking" });
            this.send(client, {
              type: "audio.start",
              format: "pcm16",
              sampleRate: sampleRate ?? 24000,
            });
          },
          (pcm) => {
            if (signal.aborted || pcm.length === 0) return;
            pending = Buffer.concat([pending, pcm]);
            flushAudio(false);
          },
          () => {
            if (signal.aborted) return;
            flushAudio(true);
            if (audioOpen) {
              this.send(client, { type: "audio.end" });
              audioOpen = false;
            }
            st.speaking = false;
          },
          () => {
            pending = Buffer.alloc(0);
            if (audioOpen) {
              this.send(client, { type: "audio.end" });
              audioOpen = false;
            }
            st.speaking = false;
          },
          st.userId,
          true, // speak — voice turns keep TTS
        );
        if (signal.aborted) throw new TurnCancelledError();

        st.sessionId = result.sessionId || st.sessionId;
        if (st.userId && st.sessionId) {
          void this.userSessions.ensureOwned(st.userId, st.sessionId).catch(
            (e) =>
              this.log.warn(
                `session map failed: ${e instanceof Error ? e.message : e}`,
              ),
          );
        }
        this.send(client, {
          type: "session",
          sessionId: st.sessionId,
        });
        this.send(client, { type: "agent.reply", text: result.reply });

        // Fallback: harness did not stream TTS (e.g. empty reply path).
        if (!result.audioStreamed && result.reply?.trim()) {
          st.speaking = true;
          this.send(client, { type: "status", value: "speaking" });
          this.send(client, {
            type: "audio.start",
            format: "pcm16",
            sampleRate: 24000,
          });
          pending = Buffer.alloc(0);
          await this.openRouter.synthesizeSpeechStream(
            result.reply,
            (pcm) => {
              if (signal.aborted || pcm.length === 0) return;
              pending = Buffer.concat([pending, pcm]);
              flushAudio(false);
            },
            signal,
          );
          if (signal.aborted) throw new TurnCancelledError();
          flushAudio(true);
          this.send(client, { type: "audio.end" });
          st.speaking = false;
        }

        st.speaking = false;
        this.send(client, { type: "status", value: "ready" });
      } catch (e) {
        if (e instanceof TurnCancelledError || signal.aborted) {
          this.log.log("Turn cancelled by client");
          st.speaking = false;
          this.send(client, { type: "audio.end" });
          this.send(client, { type: "cancelled" });
          this.send(client, { type: "status", value: "ready" });
        } else {
          const message = e instanceof Error ? e.message : "Turn failed";
          this.log.error(message);
          this.send(client, { type: "error", message });
          st.speaking = false;
          this.send(client, { type: "status", value: "error" });
        }
      } finally {
        if (st.turnAbort === turnAbort) {
          st.turnAbort = undefined;
        }
        st.busy = false;
        st.listening = false;
      }
    }
  }

  @SubscribeMessage("ping")
  ping(@ConnectedSocket() _client: WebSocket, @MessageBody() _body: unknown) {
    return { type: "pong" };
  }

  private send(client: WebSocket, payload: Record<string, unknown>) {
    if (client.readyState === client.OPEN) {
      client.send(JSON.stringify(payload));
    }
  }
}
