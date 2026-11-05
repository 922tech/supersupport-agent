import { Injectable, Logger, ServiceUnavailableException } from "@nestjs/common";
import { ConfigService } from "@nestjs/config";
import {
  AccessToken,
  AgentDispatchClient,
  RoomAgentDispatch,
  RoomConfiguration,
  RoomServiceClient,
} from "livekit-server-sdk";

export type LiveKitRoomToken = {
  url: string;
  token: string;
  roomName: string;
  agentName: string;
};

@Injectable()
export class LiveKitTokenService {
  private readonly log = new Logger(LiveKitTokenService.name);

  constructor(private readonly config: ConfigService) {}

  /** Browser / client WebSocket URL returned in the token payload. */
  private clientUrl(): string {
    return (this.config.get<string>("LIVEKIT_URL") || "ws://127.0.0.1:7880").trim();
  }

  /**
   * Nest → LiveKit RoomService / AgentDispatch base URL.
   * In compose this is usually http://livekit:7880 while LIVEKIT_URL stays
   * browser-reachable (ws://host:7880).
   */
  private apiUrl(): string {
    const explicit = (this.config.get<string>("LIVEKIT_API_URL") || "").trim();
    if (explicit) return explicit.replace(/\/$/, "");
    const u = this.clientUrl();
    if (u.startsWith("wss://")) return "https://" + u.slice(6);
    if (u.startsWith("ws://")) return "http://" + u.slice(5);
    return u;
  }

  private apiKey(): string {
    return (this.config.get<string>("LIVEKIT_API_KEY") || "devkey").trim();
  }

  private apiSecret(): string {
    return (this.config.get<string>("LIVEKIT_API_SECRET") || "secret").trim();
  }

  private agentName(): string {
    return (this.config.get<string>("LIVEKIT_AGENT_NAME") || "supersupport").trim();
  }

  async createRoomToken(opts: {
    userId: string;
    sessionId: string;
  }): Promise<LiveKitRoomToken> {
    const apiKey = this.apiKey();
    const apiSecret = this.apiSecret();
    if (!apiKey || !apiSecret) {
      throw new ServiceUnavailableException("LIVEKIT_API_KEY/SECRET not configured");
    }

    const sessionId = opts.sessionId.trim();
    const userId = opts.userId.trim();
    const roomName = sessionId;
    const agentName = this.agentName();
    const meta = JSON.stringify({
      session_id: sessionId,
      user_id: userId,
      approval_mode: "confirm",
    });

    const host = this.apiUrl();
    try {
      const rooms = new RoomServiceClient(host, apiKey, apiSecret);
      await rooms.createRoom({
        name: roomName,
        emptyTimeout: 60 * 10,
        metadata: meta,
      });
    } catch (err) {
      this.log.debug(
        `createRoom ${roomName}: ${err instanceof Error ? err.message : err}`,
      );
    }

    try {
      const dispatch = new AgentDispatchClient(host, apiKey, apiSecret);
      await dispatch.createDispatch(roomName, agentName, { metadata: meta });
    } catch (err) {
      this.log.warn(
        `agent dispatch ${agentName}→${roomName}: ${
          err instanceof Error ? err.message : err
        }`,
      );
    }

    const at = new AccessToken(apiKey, apiSecret, {
      identity: userId,
      name: userId,
      ttl: "2h",
      metadata: meta,
      attributes: {
        user_id: userId,
        session_id: sessionId,
      },
    });
    at.addGrant({
      roomJoin: true,
      room: roomName,
      canPublish: true,
      canSubscribe: true,
      canPublishData: true,
    });
    at.roomConfig = new RoomConfiguration({
      agents: [
        new RoomAgentDispatch({
          agentName,
          metadata: meta,
        }),
      ],
    });

    const token = await at.toJwt();
    this.log.log(
      `issued livekit token room=${roomName} user=${userId} agent=${agentName}`,
    );
    return {
      url: this.clientUrl(),
      token,
      roomName,
      agentName,
    };
  }
}
