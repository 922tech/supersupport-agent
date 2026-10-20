import {
  Injectable,
  Logger,
  UnauthorizedException,
} from "@nestjs/common";
import { ConfigService } from "@nestjs/config";
import * as jose from "jose";

export type AuthUser = {
  userId: string;
  claims: Record<string, unknown>;
};

@Injectable()
export class JwtAuthService {
  private readonly log = new Logger(JwtAuthService.name);

  constructor(private readonly config: ConfigService) {}

  /**
   * Extract Bearer token from Authorization header value.
   */
  bearerFromHeader(authorization?: string | string[] | null): string | null {
    const raw = Array.isArray(authorization)
      ? authorization[0]
      : authorization;
    if (!raw) return null;
    const m = /^Bearer\s+(.+)$/i.exec(raw.trim());
    return m?.[1]?.trim() || null;
  }

  /**
   * Resolve user from a JWT string.
   * - If JWT_SECRET is set: verify signature (HS256).
   * - Otherwise: decode payload only (dev / upstream-trusted).
   */
  async authenticate(token: string | null | undefined): Promise<AuthUser> {
    const jwt = (token || "").trim();
    if (!jwt) {
      throw new UnauthorizedException("Missing JWT");
    }

    const claim =
      (this.config.get<string>("JWT_USER_CLAIM") || "sub").trim() || "sub";
    const secret = (this.config.get<string>("JWT_SECRET") || "").trim();

    let payload: jose.JWTPayload;
    try {
      if (secret) {
        const key = new TextEncoder().encode(secret);
        const verified = await jose.jwtVerify(jwt, key);
        payload = verified.payload;
      } else {
        payload = jose.decodeJwt(jwt);
        this.log.debug("JWT_SECRET unset — accepting decoded claims without verify");
      }
    } catch (e) {
      this.log.warn(
        `JWT auth failed: ${e instanceof Error ? e.message : e}`,
      );
      throw new UnauthorizedException("Invalid JWT");
    }

    const userId = this.pickUserId(payload, claim);
    if (!userId) {
      throw new UnauthorizedException(
        `JWT missing user claim (${claim})`,
      );
    }
    return { userId, claims: payload as Record<string, unknown> };
  }

  private pickUserId(
    payload: jose.JWTPayload,
    claim: string,
  ): string | null {
    const v = payload[claim] ?? payload.sub ?? payload.user_id;
    if (typeof v === "string" && v.trim()) return v.trim();
    if (typeof v === "number") return String(v);
    return null;
  }
}
