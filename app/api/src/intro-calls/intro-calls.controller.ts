import {
  Body,
  Controller,
  Get,
  Headers,
  Param,
  Delete,
  Patch,
  Post,
  Put,
  Req,
  UnauthorizedException,
  UseGuards,
} from "@nestjs/common";
import { ConfigService } from "@nestjs/config";
import { JwtAuthGuard, type AuthedRequest } from "../auth/auth.guard";
import { IntroCallsService } from "./intro-calls.service";

type CreateBody = {
  email?: string;
  availability?: string;
  timezone?: string;
  channel?: string;
  notes?: string;
  sessionId?: string;
  session_id?: string;
  userId?: string;
  user_id?: string;
};

@Controller("intro-calls")
export class IntroCallsController {
  constructor(
    private readonly introCalls: IntroCallsService,
    private readonly config: ConfigService,
  ) {}

  /** Panel: list intro calls for the JWT user. */
  @Get()
  @UseGuards(JwtAuthGuard)
  async list(@Req() req: AuthedRequest) {
    const rows = await this.introCalls.listForUser(req.user!.userId);
    return { introCalls: rows.map(serialize) };
  }

  /** Panel: update status. */
  @Patch(":id")
  @UseGuards(JwtAuthGuard)
  async patchStatus(
    @Req() req: AuthedRequest,
    @Param("id") id: string,
    @Body() body: { status?: string },
  ) {
    const status = (body.status || "").trim();
    if (!status) {
      return { ok: false, error: "status required" };
    }
    // Ensure the row belongs to this user (or was created without userId).
    const rows = await this.introCalls.listForUser(req.user!.userId, 500);
    const owned = rows.find((r) => r.id === id);
    if (!owned) {
      throw new UnauthorizedException("Intro call not found for user");
    }
    const row = await this.introCalls.updateStatus(id, status);
    return serialize(row);
  }

  /** Panel: full update. */
  @Put(":id")
  @UseGuards(JwtAuthGuard)
  async update(
    @Req() req: AuthedRequest,
    @Param("id") id: string,
    @Body()
    body: {
      email?: string;
      availability?: string;
      timezone?: string;
      channel?: string;
      notes?: string;
      status?: string;
    },
  ) {
    const rows = await this.introCalls.listForUser(req.user!.userId, 500);
    if (!rows.find((r) => r.id === id)) {
      throw new UnauthorizedException("Intro call not found for user");
    }
    const row = await this.introCalls.update(id, body);
    return serialize(row);
  }

  /** Panel: delete. */
  @Delete(":id")
  @UseGuards(JwtAuthGuard)
  async remove(@Req() req: AuthedRequest, @Param("id") id: string) {
    const rows = await this.introCalls.listForUser(req.user!.userId, 500);
    if (!rows.find((r) => r.id === id)) {
      throw new UnauthorizedException("Intro call not found for user");
    }
    return this.introCalls.remove(id);
  }

  /**
   * Harness / MCP write path.
   * Auth: header X-Harness-Key must match HARNESS_API_KEY (or JWT as fallback).
   */
  @Post()
  async create(
    @Body() body: CreateBody,
    @Headers("x-harness-key") harnessKey?: string,
    @Headers("authorization") authorization?: string,
    @Req() req?: AuthedRequest,
  ) {
    await this.assertWriter(harnessKey, authorization, req);

    const email = (body.email || "").trim();
    const availability = (body.availability || "").trim();
    const timezone = (body.timezone || "").trim();
    const channel = (body.channel || "").trim();
    if (!email || !availability || !timezone || !channel) {
      return {
        ok: false,
        error: "MISSING_FIELDS",
        hint: "email, availability, timezone, and channel are required",
      };
    }

    let userId =
      (body.userId || body.user_id || "").trim() || undefined;
    // If JWT present, prefer authenticated user.
    if (!userId && req?.user?.userId) {
      userId = req.user.userId;
    }

    const row = await this.introCalls.create({
      email,
      availability,
      timezone,
      channel,
      notes: body.notes,
      sessionId: body.sessionId || body.session_id,
      userId,
    });
    return { ok: true, introCall: serialize(row) };
  }

  private async assertWriter(
    harnessKey: string | undefined,
    authorization: string | undefined,
    req?: AuthedRequest,
  ): Promise<void> {
    const expected = (this.config.get<string>("HARNESS_API_KEY") || "").trim();
    if (expected && harnessKey && harnessKey === expected) {
      return;
    }
    // Allow JWT-authenticated panel creates too.
    if (authorization?.toLowerCase().startsWith("bearer ")) {
      // Lazy: if guard wasn't applied, try populate via optional path —
      // for POST we accept harness key OR leave open when key unset (dev).
      if (req?.user?.userId) return;
    }
    if (!expected) {
      // Dev fallback: open write when no key configured.
      return;
    }
    throw new UnauthorizedException("Invalid or missing X-Harness-Key");
  }
}

function serialize(row: {
  id: string;
  userId: string | null;
  sessionId: string | null;
  email: string;
  availability: string;
  timezone: string;
  channel: string;
  notes: string | null;
  status: string;
  createdAt: Date;
  updatedAt: Date;
}) {
  return {
    id: row.id,
    userId: row.userId,
    sessionId: row.sessionId,
    email: row.email,
    availability: row.availability,
    timezone: row.timezone,
    channel: row.channel,
    notes: row.notes,
    status: row.status,
    createdAt: row.createdAt.toISOString(),
    updatedAt: row.updatedAt.toISOString(),
  };
}
