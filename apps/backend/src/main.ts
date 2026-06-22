import 'dotenv/config';
import { NestFactory } from '@nestjs/core';
import { AppModule } from './app.module';
import * as path from 'path';
import * as fs from 'fs';
import { HttpsOptions } from '@nestjs/common/interfaces/external/https-options.interface';
import { WsAdapter } from '@nestjs/platform-ws';

async function bootstrap() {
  let httpsOptions: HttpsOptions | undefined; // Явно задаем тип

  // На сервере NODE_ENV будет 'production' (мы это пропишем в Dockerfile)
  if (process.env.NODE_ENV === 'development') {
    const certPath = path.join(process.cwd(), 'certs', 'cert.crt');
    const keyPath = path.join(process.cwd(), 'certs', 'cert.key');

    if (fs.existsSync(certPath) && fs.existsSync(keyPath)) {
      try {
        httpsOptions = {
          key: fs.readFileSync(keyPath),
          cert: fs.readFileSync(certPath),
        };
        console.log('SSL certificates loaded for development');
      } catch (e) {
        console.error('Error loading SSL certificates:', e);
      }
    } else {
      console.log('SSL files not found, starting in HTTP mode');
    }
  }

  // Если httpsOptions остался undefined, NestJS сам запустится по HTTP
  const app = await NestFactory.create(AppModule, {
    httpsOptions,
  });

  app.useWebSocketAdapter(new WsAdapter(app));
  app.enableCors();

  const port = process.env.PORT ?? 3000;
  await app.listen(port);
  console.log(`running on: http://localhost:${port}`);
}
bootstrap();
