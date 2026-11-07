import {
  Body,
  Controller,
  Delete,
  Get,
  Param,
  Post,
  Put,
  Req,
  Res,
  UseGuards,
} from "@nestjs/common";
import type { Response } from "express";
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

  /**
   * Text chat turn — proxies harness /v1/turn/stream (speak=false) as NDJSON.
   * Events: status, token, token_clear, final, error. Independent of LiveKit.
   */
  @Post(":sessionId/turn")
  async turn(
    @Req() req: AuthedRequest,
    @Res() res: Response,
    @Param("sessionId") sessionId: string,
    @Body() body: { text?: string },
  ) {
    const text = (body?.text || "").trim();
    if (!text) {
      res.status(400).json({ ok: false, error: "text required" });
      return;
    }
    const sid = sessionId.trim();
    await this.sessions.ensureOwned(req.user!.userId, sid);

    let upstream: globalThis.Response;
    try {
      upstream = await this.harness.openTurnStream({
        text,
        sessionId: sid,
        userId: req.user!.userId,
        speak: false,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      res.status(502).json({ ok: false, error: msg });
      return;
    }

    if (!upstream.ok || !upstream.body) {
      const detail = await upstream.text().catch(() => "");
      res.status(upstream.status || 502).json({
        ok: false,
        error: detail || `Harness stream failed (${upstream.status})`,
      });
      return;
    }

    res.status(200);
    res.setHeader("Content-Type", "application/x-ndjson; charset=utf-8");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("X-Accel-Buffering", "no");
    if (typeof (res as { flushHeaders?: () => void }).flushHeaders === "function") {
      (res as { flushHeaders: () => void }).flushHeaders();
    }

    const reader = upstream.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalSid = sid;
    let sawFinal = false;

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const chunk = decoder.decode(value, { stream: true });
        buffer += chunk;
        res.write(chunk);

        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed) continue;
          try {
            const msg = JSON.parse(trimmed) as {
              type?: string;
              session_id?: string;
            };
            if (msg.type === "final") {
              sawFinal = true;
              if (msg.session_id) finalSid = msg.session_id;
            }
          } catch {
            /* ignore */
          }
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (!res.writableEnded) {
        res.write(JSON.stringify({ type: "error", message: msg }) + "\n");
      }
    } finally {
      if (!res.writableEnded) res.end();
    }

    if (sawFinal) {
      const short = text.length > 40 ? text.slice(0, 40) + "…" : text;
      try {
        await this.sessions.ensureOwned(req.user!.userId, finalSid, short);
      } catch {
        /* title update best-effort */
      }
    }
  }
}
