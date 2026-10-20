import { Injectable, NotFoundException } from "@nestjs/common";
import { PrismaService } from "../auth/prisma.service";

export type CreateIntroCallInput = {
  email: string;
  availability: string;
  timezone: string;
  channel: string;
  notes?: string;
  sessionId?: string;
  userId?: string;
  status?: string;
};

export type UpdateIntroCallInput = {
  email?: string;
  availability?: string;
  timezone?: string;
  channel?: string;
  notes?: string | null;
  status?: string;
  sessionId?: string | null;
};

@Injectable()
export class IntroCallsService {
  constructor(private readonly prisma: PrismaService) {}

  create(input: CreateIntroCallInput) {
    return this.prisma.introCall.create({
      data: {
        email: input.email.trim(),
        availability: input.availability.trim(),
        timezone: input.timezone.trim(),
        channel: input.channel.trim(),
        notes: input.notes?.trim() || null,
        sessionId: input.sessionId?.trim() || null,
        userId: input.userId?.trim() || null,
        status: (input.status || "pending").trim() || "pending",
      },
    });
  }

  async getById(id: string) {
    const row = await this.prisma.introCall.findUnique({ where: { id } });
    if (!row) throw new NotFoundException(`Intro call ${id} not found`);
    return row;
  }

  listForUser(userId: string, take = 50) {
    return this.prisma.introCall.findMany({
      where: { userId },
      orderBy: { createdAt: "desc" },
      take,
    });
  }

  listAll(take = 100) {
    return this.prisma.introCall.findMany({
      orderBy: { createdAt: "desc" },
      take,
    });
  }

  async update(id: string, input: UpdateIntroCallInput) {
    await this.getById(id);
    const data: Record<string, unknown> = {};
    if (input.email !== undefined) data.email = input.email.trim();
    if (input.availability !== undefined)
      data.availability = input.availability.trim();
    if (input.timezone !== undefined) data.timezone = input.timezone.trim();
    if (input.channel !== undefined) data.channel = input.channel.trim();
    if (input.notes !== undefined)
      data.notes = input.notes === null ? null : String(input.notes).trim();
    if (input.status !== undefined) data.status = input.status.trim();
    if (input.sessionId !== undefined)
      data.sessionId =
        input.sessionId === null ? null : String(input.sessionId).trim();
    return this.prisma.introCall.update({ where: { id }, data });
  }

  updateStatus(id: string, status: string) {
    return this.update(id, { status });
  }

  async remove(id: string) {
    await this.getById(id);
    await this.prisma.introCall.delete({ where: { id } });
    return { ok: true, id };
  }
}
