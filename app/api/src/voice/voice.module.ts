import { Module } from "@nestjs/common";
import { VoiceGateway } from "./voice.gateway";
import { OpenRouterService } from "./openrouter.service";
import { HarnessClient } from "./harness.client";
import { HistoryController } from "./history.controller";

@Module({
  controllers: [HistoryController],
  providers: [VoiceGateway, OpenRouterService, HarnessClient],
})
export class VoiceModule {}
