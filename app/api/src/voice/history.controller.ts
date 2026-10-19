import { Controller, Get, Param } from "@nestjs/common";
import { HarnessClient } from "./harness.client";

@Controller("sessions")
export class HistoryController {
  constructor(private readonly harness: HarnessClient) {}

  @Get(":sessionId/history")
  async history(@Param("sessionId") sessionId: string) {
    const result = await this.harness.getHistory(sessionId);
    return {
      sessionId: result.sessionId,
      messages: result.messages,
    };
  }
}
