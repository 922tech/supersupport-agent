import { Module } from "@nestjs/common";
import { SessionsController } from "../auth/sessions.controller";
import { VoiceGateway } from "./voice.gateway";
import { OpenRouterService } from "./openrouter.service";
import { HarnessClient } from "./harness.client";

@Module({
  controllers: [SessionsController],
  providers: [VoiceGateway, OpenRouterService, HarnessClient],
  exports: [HarnessClient],
})
export class VoiceModule {}
