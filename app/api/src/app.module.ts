import { Module } from "@nestjs/common";
import { ConfigModule } from "@nestjs/config";
import { AuthModule } from "./auth/auth.module";
import { VoiceModule } from "./voice/voice.module";
import { IntroCallsModule } from "./intro-calls/intro-calls.module";

@Module({
  imports: [
    ConfigModule.forRoot({ isGlobal: true }),
    AuthModule,
    VoiceModule,
    IntroCallsModule,
  ],
})
export class AppModule {}
