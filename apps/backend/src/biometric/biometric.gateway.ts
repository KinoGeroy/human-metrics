import {
  BadRequestException,
  Logger,
} from '@nestjs/common';
import {
  MessageBody,
  SubscribeMessage,
  WebSocketGateway,
} from '@nestjs/websockets';
import { Prisma } from '@prisma/client';
import {
  BiometricChunk,
  BiometricPoint,
  EventType,
  PointerType,
} from '@human-metrics/shared-types';
import { PrismaService } from '../prisma/prisma.service';

const MAX_POINTS_PER_CHUNK = 500;
const EVENT_TYPES = new Set<EventType>(['move', 'down', 'up', 'scroll', 'click']);
const POINTER_TYPES = new Set<PointerType>(['mouse', 'touch', 'pen']);

type LegacyBiometricPayload = {
  event?: string;
  data?: {
    sessionId?: string;
    externalId?: string;
    deviceId?: string;
    timestamp?: number;
    points?: unknown;
  };
};

type SavedSessionRow = {
  id: number;
};

@WebSocketGateway({ path: '/api/ws' })
export class BiometricGateway {
  private readonly logger = new Logger(BiometricGateway.name);

  constructor(private readonly prisma: PrismaService) {}

  @SubscribeMessage('biometric_data')
  async handleBiometricData(@MessageBody() payload: LegacyBiometricPayload) {
    const chunk = this.normalizeLegacyPayload(payload);
    return this.saveChunk(chunk);
  }

  @SubscribeMessage('track_metrics')
  async handleMetrics(@MessageBody() chunk: BiometricChunk) {
    return this.saveChunk(chunk);
  }

  private normalizeLegacyPayload(payload: LegacyBiometricPayload): BiometricChunk {
    if (payload?.event && payload.event !== 'biometric_data') {
      throw new BadRequestException('Unsupported biometric event.');
    }

    const data = payload?.data;
    if (!data) {
      throw new BadRequestException('Missing biometric payload data.');
    }

    return {
      externalId: data.externalId || data.sessionId || '',
      deviceId: data.deviceId || 'unknown',
      timestamp: data.timestamp || Date.now(),
      points: data.points as BiometricPoint[],
    };
  }

  private async saveChunk(rawChunk: BiometricChunk) {
    const chunk = this.validateChunk(rawChunk);
    const rows = await this.prisma.$queryRaw<SavedSessionRow[]>(Prisma.sql`
      INSERT INTO "BiometricSession" (
        "externalId",
        "deviceId",
        "points",
        "label",
        "createdAt",
        "updatedAt"
      )
      VALUES (
        ${chunk.externalId},
        ${chunk.deviceId},
        ${JSON.stringify(chunk.points)}::jsonb,
        'human',
        NOW(),
        NOW()
      )
      ON CONFLICT ("externalId") DO UPDATE
      SET
        "points" = COALESCE("BiometricSession"."points", '[]'::jsonb) || EXCLUDED."points",
        "deviceId" = COALESCE("BiometricSession"."deviceId", EXCLUDED."deviceId"),
        "updatedAt" = NOW()
      RETURNING "id"
    `);

    const id = rows[0]?.id;
    this.logger.log(`Saved biometric chunk: session=${chunk.externalId}, points=${chunk.points.length}`);
    return { status: 'saved', id, points: chunk.points.length };
  }

  private validateChunk(chunk: BiometricChunk): BiometricChunk {
    if (!chunk || typeof chunk !== 'object') {
      throw new BadRequestException('Chunk must be an object.');
    }

    if (!this.isNonEmptyString(chunk.externalId)) {
      throw new BadRequestException('externalId is required.');
    }

    if (!this.isNonEmptyString(chunk.deviceId)) {
      throw new BadRequestException('deviceId is required.');
    }

    if (!Number.isFinite(chunk.timestamp) || chunk.timestamp <= 0) {
      throw new BadRequestException('timestamp must be a positive finite number.');
    }

    if (!Array.isArray(chunk.points)) {
      throw new BadRequestException('points must be an array.');
    }

    if (chunk.points.length === 0) {
      throw new BadRequestException('points must not be empty.');
    }

    if (chunk.points.length > MAX_POINTS_PER_CHUNK) {
      throw new BadRequestException(`points length exceeds ${MAX_POINTS_PER_CHUNK}.`);
    }

    let previousT = -Infinity;
    const points = chunk.points.map((point, index) => {
      const normalized = this.validatePoint(point, index);
      if (normalized.t < previousT) {
        throw new BadRequestException(`points[${index}].t must be monotonic.`);
      }
      previousT = normalized.t;
      return normalized;
    });

    return {
      externalId: chunk.externalId.trim(),
      deviceId: chunk.deviceId.trim(),
      timestamp: chunk.timestamp,
      points,
    };
  }

  private validatePoint(point: BiometricPoint, index: number): BiometricPoint {
    if (!point || typeof point !== 'object') {
      throw new BadRequestException(`points[${index}] must be an object.`);
    }

    this.assertFiniteRange(point.x, 0, 1, `points[${index}].x`);
    this.assertFiniteRange(point.y, 0, 1, `points[${index}].y`);
    this.assertFiniteMin(point.t, 0, `points[${index}].t`);
    this.assertFiniteMin(point.v, 0, `points[${index}].v`);

    if (!EVENT_TYPES.has(point.type)) {
      throw new BadRequestException(`points[${index}].type is invalid.`);
    }

    if (!POINTER_TYPES.has(point.pt)) {
      throw new BadRequestException(`points[${index}].pt is invalid.`);
    }

    if (point.p !== undefined) {
      this.assertFiniteRange(point.p, 0, 1, `points[${index}].p`);
    }

    if (point.target !== undefined && typeof point.target !== 'string') {
      throw new BadRequestException(`points[${index}].target must be a string.`);
    }

    return {
      x: point.x,
      y: point.y,
      t: point.t,
      v: point.v,
      type: point.type,
      p: point.p,
      pt: point.pt,
      target: point.target,
    };
  }

  private isNonEmptyString(value: unknown): value is string {
    return typeof value === 'string' && value.trim().length > 0;
  }

  private assertFiniteRange(value: unknown, min: number, max: number, field: string) {
    this.assertFiniteMin(value, min, field);
    if ((value as number) > max) {
      throw new BadRequestException(`${field} must be <= ${max}.`);
    }
  }

  private assertFiniteMin(value: unknown, min: number, field: string) {
    if (!Number.isFinite(value) || (value as number) < min) {
      throw new BadRequestException(`${field} must be a finite number >= ${min}.`);
    }
  }
}
