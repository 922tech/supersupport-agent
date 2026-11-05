import { Injectable, Logger } from "@nestjs/common";
import { ConfigService } from "@nestjs/config";
import { proxyFetch } from "./http";

export type RealtimeToolDef = {
  type: "function";
  name: string;
  description: string;
  parameters: Record<string, unknown>;
};

function normalizeSdp(sdp: string): string {
  // WebRTC SDP is CRLF; JSON round-trips sometimes leave LF-only.
  return sdp.replace(/\r\n/g, "\n").replace(/\n/g, "\r\n").trim() + "\r\n";
}

@Injectable()
export class OpenAIRealtimeService {
  private readonly log = new Logger(OpenAIRealtimeService.name);

  constructor(private readonly config: ConfigService) {}

  private apiKey(): string {
    return (
      this.config.get<string>("OPENAI_API_TOKEN")?.trim() ||
      this.config.get<string>("OPENAI_API_KEY")?.trim() ||
      ""
    );
  }

  model(): string {
    return (
      this.config.get<string>("OPENAI_REALTIME_MODEL")?.trim() ||
      "gpt-realtime-2.1-mini"
    );
  }

  voice(): string {
    return this.config.get<string>("OPENAI_REALTIME_VOICE")?.trim() || "alloy";
  }

  private sessionConfig(
    tools: RealtimeToolDef[],
    instructions: string,
  ): Record<string, unknown> {
    return {
      type: "realtime",
      model: this.model(),
      instructions,
      tools,
      tool_choice: "auto",
      audio: {
        input: {
          transcription: { model: "gpt-4o-mini-transcribe" },
        },
        output: { voice: this.voice() },
      },
    };
  }

  /** Mint an ephemeral client secret that embeds session/tools config. */
  private async createClientSecret(
    tools: RealtimeToolDef[],
    instructions: string,
    safetyId?: string,
  ): Promise<string> {
    const key = this.apiKey();
    if (!key) {
      throw new Error("OPENAI_API_TOKEN is not configured on Nest");
    }
    const headers: Record<string, string> = {
      Authorization: `Bearer ${key}`,
      "Content-Type": "application/json",
    };
    if (safetyId) {
      headers["OpenAI-Safety-Identifier"] = safetyId;
    }
    const res = await proxyFetch(
      "https://api.openai.com/v1/realtime/client_secrets",
      {
        method: "POST",
        headers,
        body: JSON.stringify({
          session: this.sessionConfig(tools, instructions),
        }),
      },
    );
    const text = await res.text();
    if (!res.ok) {
      this.log.error(`client_secrets ${res.status}: ${text.slice(0, 400)}`);
      throw new Error(
        `OpenAI client_secrets failed (${res.status}): ${text.slice(0, 240)}`,
      );
    }
    const data = JSON.parse(text) as { value?: string }
    const secret = (data.value || "").trim()
    if (!secret) {
      throw new Error("OpenAI client_secrets returned no value")
    }
    return secret
  }

  /**
   * Exchange browser SDP offer for OpenAI Realtime WebRTC answer.
   * Uses ephemeral secret + raw application/sdp (avoids empty multipart SDP).
   */
  async createWebRtcCall(
    sdpOffer: string,
    tools: RealtimeToolDef[],
    instructions: string,
    safetyId?: string,
  ): Promise<{ sdp: string }> {
    const sdp = normalizeSdp(sdpOffer || "");
    if (!sdp.startsWith("v=")) {
      throw new Error(
        `Invalid SDP offer (len=${sdp.length}, head=${JSON.stringify(sdp.slice(0, 40))})`,
      );
    }

    const ephemeral = await this.createClientSecret(
      tools,
      instructions,
      safetyId,
    );

    this.log.log(
      `Creating Realtime WebRTC call model=${this.model()} tools=${tools.length} sdpBytes=${sdp.length}`,
    );

    const res = await proxyFetch("https://api.openai.com/v1/realtime/calls", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${ephemeral}`,
        "Content-Type": "application/sdp",
        Accept: "application/sdp",
      },
      body: sdp,
    });
    const text = await res.text();
    if (!res.ok) {
      this.log.error(`Realtime calls ${res.status}: ${text.slice(0, 500)}`);
      throw new Error(
        `OpenAI Realtime session failed (${res.status}): ${text.slice(0, 300)}`,
      );
    }
    if (!text.trim().startsWith("v=")) {
      this.log.error(`Realtime answer not SDP: ${text.slice(0, 200)}`);
      throw new Error("OpenAI Realtime returned a non-SDP answer");
    }
    return { sdp: text };
  }
}
