import {
  BadRequestException,
  Body,
  Controller,
  Logger,
  Post,
  Req,
  UseGuards,
} from "@nestjs/common";
import { JwtAuthGuard, type AuthedRequest } from "../auth/auth.guard";
import { UserSessionService } from "../auth/user-session.service";
import { LiveKitTokenService } from "./livekit-token.service";

type RoomTokenBody = {
  sessionId?: string;
};

/**
 * JWT gate for LiveKit live voice. Room tokens + agent dispatch only —
 * tools / context / history are owned by the LiveKit agent worker.
 */
@Controller("live")
@UseGuards(JwtAuthGuard)
export class LiveController {
  private readonly log = new Logger(LiveController.name);

  constructor(
    private readonly livekit: LiveKitTokenService,
    private readonly sessions: UserSessionService,
  ) {}

  @Post("room-token")
  async roomToken(@Req() req: AuthedRequest, @Body() body: RoomTokenBody) {
    const userId = req.user!.userId;
    const sessionId = (body?.sessionId || "").trim();
    if (!sessionId) {
      throw new BadRequestException("sessionId required");
    }
    await this.sessions.ensureOwned(userId, sessionId);
    this.log.log(`live room-token session=${sessionId} user=${userId}`);
    return this.livekit.createRoomToken({ userId, sessionId });
  }
}
