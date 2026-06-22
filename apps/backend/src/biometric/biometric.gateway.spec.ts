import { BadRequestException } from '@nestjs/common';
import { BiometricGateway } from './biometric.gateway';

describe('BiometricGateway', () => {
  const prisma = {
    $queryRaw: jest.fn().mockResolvedValue([{ id: 17 }]),
  };
  const gateway = new BiometricGateway(prisma as never);

  beforeEach(() => {
    prisma.$queryRaw.mockClear();
  });

  it('rejects an empty chunk', async () => {
    await expect(
      gateway.handleMetrics({
        externalId: 'session',
        deviceId: 'device',
        timestamp: Date.now(),
        points: [],
      }),
    ).rejects.toBeInstanceOf(BadRequestException);
  });

  it('rejects non-monotonic point timestamps', async () => {
    await expect(
      gateway.handleMetrics({
        externalId: 'session',
        deviceId: 'device',
        timestamp: Date.now(),
        points: [
          { x: 0.1, y: 0.2, t: 20, v: 1, type: 'move', pt: 'mouse' },
          { x: 0.2, y: 0.3, t: 10, v: 1, type: 'move', pt: 'mouse' },
        ],
      }),
    ).rejects.toBeInstanceOf(BadRequestException);
  });

  it('persists a valid chunk through the atomic query', async () => {
    await expect(
      gateway.handleMetrics({
        externalId: ' session ',
        deviceId: ' device ',
        timestamp: Date.now(),
        points: [
          { x: 0.1, y: 0.2, t: 10, v: 1, type: 'move', pt: 'mouse' },
          { x: 0.2, y: 0.3, t: 20, v: 1.5, type: 'click', pt: 'mouse' },
        ],
      }),
    ).resolves.toEqual({ status: 'saved', id: 17, points: 2 });
    expect(prisma.$queryRaw).toHaveBeenCalledTimes(1);
  });
});
