import { NestFactory } from "@nestjs/core";
import { WsAdapter } from "@nestjs/platform-ws";
import { AppModule } from "./app.module";

async function bootstrap() {
  const app = await NestFactory.create(AppModule);
  app.enableCors({ origin: true });
  app.useWebSocketAdapter(new WsAdapter(app));
  const port = process.env.PORT ?? 3001;
  await app.listen(port);
  console.log(`Nest API on http://localhost:${port}`);
}
bootstrap();
