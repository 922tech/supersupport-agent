import {
  Body,
  Controller,
  Delete,
  Get,
  Param,
  Post,
  Put,
  Req,
  UseGuards,
} from "@nestjs/common";
import { randomUUID } from "crypto";
import { HarnessClient } from "../voice/harness.client";
import { JwtAuthGuard, type AuthedRequest } from "./auth.guard";
import { UserSessionService } from "./user-session.service";

type CreateSessionBody = {
  sessionId?: string;
  title?: string;
};

@Controller("sessions")
@UseGuards(JwtAuthGuard)
export class SessionsController {
  constructor(
    private readonly sessions: UserSessionService,
    private readonly harness: HarnessClient,
  ) {}

  @Get()
  async list(@Req() req: AuthedRequest) {
    const rows = await this.sessions.listForUser(req.user!.userId);
    return {
      userId: req.user!.userId,
      sessions: rows.map((r) => ({
        id: r.sessionId,
        sessionId: r.sessionId,
        title: r.title,
        createdAt: r.createdAt.toISOString(),
        updatedAt: r.updatedAt.toISOString(),
      })),
    };
  }

  @Post()
  async create(@Req() req: AuthedRequest, @Body() body: CreateSessionBody) {
    const sessionId =
      (body.sessionId || "").trim() ||
      randomUUID();
    const row = await this.sessions.ensureOwned(
      req.user!.userId,
      sessionId,
      body.title,
    );
    return {
      sessionId: row.sessionId,
      title: row.title,
      createdAt: row.createdAt.toISOString(),
      updatedAt: row.updatedAt.toISOString(),
    };
  }

  @Put(":sessionId")
  async touch(
    @Req() req: AuthedRequest,
    @Param("sessionId") sessionId: string,
    @Body() body: { title?: string },
  ) {
    const row = await this.sessions.ensureOwned(
      req.user!.userId,
      sessionId,
      body?.title,
    );
    return {
      sessionId: row.sessionId,
      title: row.title,
      updatedAt: row.updatedAt.toISOString(),
    };
  }

  @Delete(":sessionId")
  async remove(
    @Req() req: AuthedRequest,
    @Param("sessionId") sessionId: string,
  ) {
    return this.sessions.deleteOwned(req.user!.userId, sessionId);
  }

  @Get(":sessionId/history")
  async history(
    @Req() req: AuthedRequest,
    @Param("sessionId") sessionId: string,
  ) {
    // Bind localStorage sessions on first access for this JWT user.
    await this.sessions.ensureOwned(req.user!.userId, sessionId);
    const result = await this.harness.getHistory(sessionId);
    return {
      sessionId: result.sessionId,
      messages: result.messages,
    };
  }
}
