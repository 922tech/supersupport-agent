import {
  ForbiddenException,
  Injectable,
  NotFoundException,
} from "@nestjs/common";
import { PrismaService } from "./prisma.service";

@Injectable()
export class UserSessionService {
  constructor(private readonly prisma: PrismaService) {}

  listForUser(userId: string) {
    return this.prisma.userSession.findMany({
      where: { userId },
      orderBy: { updatedAt: "desc" },
    });
  }

  async ensureOwned(
    userId: string,
    sessionId: string,
    title?: string | null,
  ) {
    const sid = (sessionId || "").trim();
    if (!sid) {
      throw new NotFoundException("sessionId required");
    }
    const existing = await this.prisma.userSession.findUnique({
      where: { sessionId: sid },
    });
    if (existing) {
      if (existing.userId !== userId) {
        throw new ForbiddenException("Session belongs to another user");
      }
      if (title && title !== existing.title) {
        return this.prisma.userSession.update({
          where: { sessionId: sid },
          data: { title },
        });
      }
      return this.prisma.userSession.update({
        where: { sessionId: sid },
        data: { updatedAt: new Date() },
      });
    }
    return this.prisma.userSession.create({
      data: {
        userId,
        sessionId: sid,
        title: title?.trim() || null,
      },
    });
  }

  async assertOwned(userId: string, sessionId: string) {
    const sid = (sessionId || "").trim();
    const row = await this.prisma.userSession.findUnique({
      where: { sessionId: sid },
    });
    if (!row) {
      throw new NotFoundException("Session not found");
    }
    if (row.userId !== userId) {
      throw new ForbiddenException("Session belongs to another user");
    }
    return row;
  }

  async deleteOwned(userId: string, sessionId: string) {
    await this.assertOwned(userId, sessionId);
    await this.prisma.userSession.delete({ where: { sessionId } });
    return { ok: true };
  }
}
