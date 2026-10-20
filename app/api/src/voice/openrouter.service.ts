import { Injectable, Logger } from "@nestjs/common";
import { ConfigService } from "@nestjs/config";
import { proxyFetch } from "./http";
import { pcm16ToWav } from "./pcm-wav";
import { TurnCancelledError } from "./harness.client";

export type TtsChunkHandler = (pcmChunk: Buffer) => void;

@Injectable()
export class OpenRouterService {
  private readonly log = new Logger(OpenRouterService.name);

  constructor(private readonly config: ConfigService) {}

  private apiBase(): { apiKey: string; model: string; base: string } {
    return {
      apiKey: this.config.getOrThrow<string>("OPENROUTER_API_KEY"),
      model:
        this.config.get<string>("OPENROUTER_MODEL") ?? "openai/gpt-audio-mini",
      base:
        this.config.get<string>("OPENROUTER_BASE_URL") ??
        "https://openrouter.ai/api/v1",
    };
  }

  /** Faster Whisper for live partials while the user is still speaking. */
  livePartialModel(): string {
    return (
      this.config.get<string>("OPENROUTER_STT_PARTIAL_MODEL") ??
      "openai/whisper-large-v3-turbo"
    );
  }

  /**
   * Whisper via OpenRouter /audio/transcriptions (batch only — no SSE).
   * Live captions = repeated calls on a growing PCM buffer (see VoiceGateway).
   */
  async transcribeAudio(
    audio: Buffer,
    format: string,
    signal?: AbortSignal,
    opts?: {
      /** Override model (e.g. turbo for live partials). */
      model?: string;
      /** Partial path: return "" instead of throwing on empty/noise. */
      lenient?: boolean;
    },
  ): Promise<string> {
    if (signal?.aborted) {
      throw new TurnCancelledError();
    }

    const { apiKey, base } = this.apiBase();
    const sttModel =
      opts?.model ??
      this.config.get<string>("OPENROUTER_STT_MODEL") ??
      "openai/whisper-large-v3";
    const lenient = !!opts?.lenient;

    let payload = audio;
    let sendFormat = format === "pcm" ? "wav" : format;
    if (format === "pcm") {
      payload = pcm16ToWav(audio, 16000);
    }
    // Ensure even PCM payload length inside WAV
    if (payload.length < 44) {
      if (lenient) return "";
      throw new Error("Audio too short — hold and speak a bit longer");
    }

    const b64 = payload.toString("base64");
    this.log.log(
      `Transcribing ${audio.length} bytes as ${sendFormat} via ${sttModel}` +
        (lenient ? " (live partial)" : ""),
    );

    try {
      const res = await proxyFetch(`${base}/audio/transcriptions`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${apiKey}`,
          "Content-Type": "application/json",
          "HTTP-Referer": "http://localhost:5173",
          "X-Title": "SuperSupport",
        },
        body: JSON.stringify({
          model: sttModel,
          language: "en",
          input_audio: { data: b64, format: sendFormat },
        }),
        signal,
      });

      const body = (await res.json()) as {
        text?: string;
        error?: { message?: string };
      };

      if (!res.ok) {
        const msg = body.error?.message ?? JSON.stringify(body);
        this.log.error(`OpenRouter STT ${res.status}: ${msg}`);
        if (lenient) return "";
        throw new Error(`STT failed: ${msg}`);
      }

      const text = (body.text ?? "").trim();
      if (!text || this.isBadTranscript(text)) {
        if (lenient) return "";
        this.log.warn(`STT empty/bad transcript: ${JSON.stringify(text)}`);
        throw new Error(
          "Could not understand audio — hold the mic and speak clearly, then release",
        );
      }
      this.log.log(
        `STT transcript (${text.length} chars): ${text.slice(0, 120)}`,
      );
      return text;
    } catch (e) {
      if (
        signal?.aborted ||
        (e instanceof Error && e.name === "AbortError")
      ) {
        throw new TurnCancelledError();
      }
      if (lenient) return "";
      throw e;
    }
  }

  /** gpt-audio chat STT used to return meta refusals; keep the guard for Whisper too. */
  private isBadTranscript(text: string): boolean {
    const t = text.toLowerCase();
    if (t === "[no_speech]" || t === ".") return true;
    const refusalHints = [
      "provide the audio",
      "need more context",
      "no audio",
      "don't have",
      "do not have",
      "cannot find",
      "can't find",
      "unable to transcribe",
      "audio or video file",
      "audio file",
      "please upload",
      "i'm sorry, but i need",
    ];
    return refusalHints.some((h) => t.includes(h));
  }

  /**
   * Stream verbatim TTS (pcm16 @ 24kHz) for the agent reply via OpenRouter /audio/speech.
   * Uses Gemini TTS so spoken audio matches the reply text (chat-audio models paraphrase).
   */
  async synthesizeSpeechStream(
    text: string,
    onPcm: TtsChunkHandler,
    signal?: AbortSignal,
  ): Promise<void> {
    const spoken = (text || "").trim();
    if (!spoken) return;
    if (signal?.aborted) {
      throw new TurnCancelledError();
    }

    const { apiKey, base } = this.apiBase();
    const model =
      this.config.get<string>("OPENROUTER_TTS_MODEL") ??
      "google/gemini-3.8-flash-lite-tts";
    const voice = this.config.get<string>("OPENROUTER_TTS_VOICE") ?? "Kore";

    this.log.log(
      `TTS streaming ${spoken.length} chars via ${model} voice=${voice}`,
    );

    let res;
    try {
      res = await proxyFetch(`${base}/audio/speech`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${apiKey}`,
          "Content-Type": "application/json",
          "HTTP-Referer": "http://localhost:5173",
          "X-Title": "SuperSupport",
        },
        body: JSON.stringify({
          model,
          input: spoken,
          voice,
          response_format: "pcm",
        }),
        signal,
      });
    } catch (e) {
      if (
        signal?.aborted ||
        (e instanceof Error && e.name === "AbortError")
      ) {
        throw new TurnCancelledError();
      }
      throw e;
    }

    if (!res.ok) {
      const errText = await res.text();
      this.log.error(`TTS ${res.status}: ${errText.slice(0, 500)}`);
      throw new Error(`TTS failed: ${res.status}`);
    }

    if (!res.body) {
      throw new Error("TTS response has no body");
    }

    const reader = res.body.getReader();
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
        if (value && value.byteLength > 0) {
          onPcm(Buffer.from(value));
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
  }
}
