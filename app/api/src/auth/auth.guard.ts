import {
  CanActivate,
  ExecutionContext,
  Injectable,
  UnauthorizedException,
} from "@nestjs/common";
import { JwtAuthService, type AuthUser } from "./jwt-auth.service";

export type AuthedRequest = {
  headers: Record<string, string | string[] | undefined>;
  user?: AuthUser;
};

@Injectable()
export class JwtAuthGuard implements CanActivate {
  constructor(private readonly jwt: JwtAuthService) {}

  async canActivate(ctx: ExecutionContext): Promise<boolean> {
    const req = ctx.switchToHttp().getRequest<AuthedRequest>();
    const token = this.jwt.bearerFromHeader(req.headers?.authorization);
    if (!token) {
      throw new UnauthorizedException("Missing Authorization Bearer token");
    }
    req.user = await this.jwt.authenticate(token);
    return true;
  }
}
