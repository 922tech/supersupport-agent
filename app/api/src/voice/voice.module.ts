import { Module } from "@nestjs/common";
import { SessionsController } from "../auth/sessions.controller";
import { LiveController } from "./live.controller";
import { VoiceGateway } from "./voice.gateway";
import { OpenRouterService } from "./openrouter.service";
import { HarnessClient } from "./harness.client";
import { LiveKitTokenService } from "./livekit-token.service";

@Module({
  controllers: [SessionsController, LiveController],
  providers: [
    VoiceGateway,
    OpenRouterService,
    HarnessClient,
    LiveKitTokenService,
  ],
  exports: [HarnessClient],
})
export class VoiceModule {}
