import { Global, Module } from "@nestjs/common";
import { JwtAuthService } from "./jwt-auth.service";
import { JwtAuthGuard } from "./auth.guard";
import { PrismaService } from "./prisma.service";
import { UserSessionService } from "./user-session.service";

@Global()
@Module({
  providers: [
    PrismaService,
    JwtAuthService,
    JwtAuthGuard,
    UserSessionService,
  ],
  exports: [
    PrismaService,
    JwtAuthService,
    JwtAuthGuard,
    UserSessionService,
  ],
})
export class AuthModule {}
