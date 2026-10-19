import { Logger } from "@nestjs/common";
import {
  ConnectedSocket,
  MessageBody,
  OnGatewayConnection,
  SubscribeMessage,
  WebSocketGateway,
} from "@nestjs/websockets";
import type WebSocket from "ws";
import { OpenRouterService } from "./openrouter.service";
import { HarnessClient, TurnCancelledError } from "./harness.client";

type ClientState = {
  chunks: Buffer[];
  busy: boolean;
  sessionId?: string;
  /** True if the user started a new turn before the prior turn fully finished. */
  lastInterrupted?: boolean;
  speaking?: boolean;
  /** AbortController for the in-flight turn (STT / harness / TTS). */
  turnAbort?: AbortController;
};

@WebSocketGateway({ path: "/voice" })
export class VoiceGateway implements OnGatewayConnection {
  private readonly log = new Logger(VoiceGateway.name);
  private readonly state = new WeakMap<WebSocket, ClientState>();

  constructor(
    private readonly openRouter: OpenRouterService,
    private readonly harness: HarnessClient,
  ) {}

  handleConnection(client: WebSocket) {
    this.state.set(client, {
      chunks: [],
      busy: false,
      lastInterrupted: false,
      speaking: false,
    });
    this.send(client, { type: "status", value: "ready" });
    client.on("message", (data, isBinary) => {
      void this.onRawMessage(client, data, !!isBinary);
    });
  }

  private cancelTurn(st: ClientState, markInterrupted = true): boolean {
    const hadWork =
      st.busy || st.speaking || !!st.turnAbort || st.chunks.length > 0;
    if (markInterrupted && (st.busy || st.speaking)) {
      st.lastInterrupted = true;
    }
    st.chunks = [];
    st.speaking = false;
    if (st.turnAbort) {
      try {
        st.turnAbort.abort();
      } catch {
        /* ignore */
      }
    }
    return hadWork;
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
      if (st.busy) return;
      const buf = Buffer.isBuffer(data)
        ? data
        : Buffer.from(data as ArrayBuffer);
      st.chunks.push(buf);
      return;
    }

    let msg: { type?: string; format?: string; sessionId?: string };
    try {
      msg = JSON.parse(data.toString()) as {
        type?: string;
        format?: string;
        sessionId?: string;
      };
    } catch {
      return;
    }

    if (msg.type === "session.start" && msg.sessionId) {
      st.sessionId = msg.sessionId;
      return;
    }

    if (msg.type === "turn.cancel" || msg.type === "agent.stop") {
      this.cancelTurn(st, true);
      this.send(client, { type: "cancelled" });
      this.send(client, { type: "status", value: "ready" });
      return;
    }

    if (msg.type === "turn.start") {
      // Starting a new capture interrupts any in-flight agent work.
      if (st.busy || st.speaking) {
        this.cancelTurn(st, true);
      }
      st.chunks = [];
      st.speaking = false;
      this.send(client, { type: "status", value: "listening" });
      return;
    }

    if (msg.type === "turn.end") {
      if (st.busy) return;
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

        this.send(client, { type: "transcript", text });
        this.send(client, { type: "status", value: "thinking" });
        const wasInterrupted = !!st.lastInterrupted;
        st.lastInterrupted = false;
        const result = await this.harness.runTurn(
          text,
          st.sessionId,
          wasInterrupted,
          (statusText) => {
            if (!signal.aborted) {
              this.send(client, { type: "agent.status", text: statusText });
            }
          },
          signal,
        );
        if (signal.aborted) throw new TurnCancelledError();

        st.sessionId = result.sessionId || st.sessionId;
        this.send(client, {
          type: "session",
          sessionId: st.sessionId,
        });
        this.send(client, { type: "agent.reply", text: result.reply });

        if (result.reply?.trim()) {
          st.speaking = true;
          this.send(client, { type: "status", value: "speaking" });
          this.send(client, {
            type: "audio.start",
            format: "pcm16",
            sampleRate: 24000,
          });
          // Coalesce ~120ms PCM, always 2-byte aligned (odd remainder kept).
          const minSend = 24000 * 2 * 0.12;
          let pending = Buffer.alloc(0);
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
