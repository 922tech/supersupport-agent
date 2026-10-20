import { Module } from "@nestjs/common";
import { IntroCallsController } from "./intro-calls.controller";
import { IntroCallsService } from "./intro-calls.service";
import { IntroCallsMcpController } from "./intro-calls.mcp.controller";

@Module({
  controllers: [IntroCallsController, IntroCallsMcpController],
  providers: [IntroCallsService],
  exports: [IntroCallsService],
})
export class IntroCallsModule {}
