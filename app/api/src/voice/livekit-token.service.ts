import { Injectable, Logger, ServiceUnavailableException } from "@nestjs/common";
import { ConfigService } from "@nestjs/config";
import {
  AccessToken,
  AgentDispatchClient,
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
    let apiReachable = false;
    try {
      const rooms = new RoomServiceClient(host, apiKey, apiSecret);
      await rooms.createRoom({
        name: roomName,
        emptyTimeout: 60 * 10,
        metadata: meta,
      });
      apiReachable = true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      // Room may already exist — that still means LiveKit answered.
      if (/already exists|conflict/i.test(msg)) {
        apiReachable = true;
      } else if (/fetch failed|ECONNREFUSED|ENOTFOUND|network/i.test(msg)) {
        this.log.error(`LiveKit unreachable at ${host}: ${msg}`);
        throw new ServiceUnavailableException(
          `LiveKit unreachable at ${host} — is the server running?`,
        );
      } else {
        this.log.debug(`createRoom ${roomName}: ${msg}`);
      }
    }

    try {
      const dispatch = new AgentDispatchClient(host, apiKey, apiSecret);
      const roomSvc = new RoomServiceClient(host, apiKey, apiSecret);
      // Second Start live must not stack another agent in the same room --
      // two Realtime jobs on one mic produce silence after the first greeting.
      let alreadyAgent = false;
      try {
        const parts = await roomSvc.listParticipants(roomName);
        alreadyAgent = parts.some(
          (p) =>
            (p.identity || "").startsWith("agent-") ||
            Number(p.kind) === 4,
        );
      } catch {
        /* room empty/missing */
      }
      if (alreadyAgent) {
        this.log.log(
          `skip agent dispatch ${agentName}->${roomName}: agent already in room`,
        );
      } else {
        await dispatch.createDispatch(roomName, agentName, { metadata: meta });
      }
      apiReachable = true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (/fetch failed|ECONNREFUSED|ENOTFOUND|network/i.test(msg)) {
        this.log.error(`agent dispatch ${agentName}→${roomName}: ${msg}`);
        if (!apiReachable) {
          throw new ServiceUnavailableException(
            `LiveKit unreachable at ${host} — agent dispatch failed`,
          );
        }
      } else {
        this.log.warn(`agent dispatch ${agentName}→${roomName}: ${msg}`);
      }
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
    // Do not embed roomConfig/agents in the JWT — LiveKit 1.8.x rejects
    // newer SDK fields (e.g. restartPolicy) and the browser signal fails with
    // "could not establish signal connection". AgentDispatchClient above is enough.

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
