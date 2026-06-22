const WebSocket = require('ws');
const { Client } = require('pg');

const WS_URL = process.env.BOT_WS_URL || 'ws://127.0.0.1:3000/api/ws';
const DATABASE_URL = process.env.DATABASE_URL;
const SESSION_COUNT = Number(process.env.BOT_SESSION_COUNT || 12);
const POINTS_PER_SESSION = Number(process.env.BOT_POINTS_PER_SESSION || 140);
const SESSION_PREFIX = process.env.BOT_SESSION_PREFIX || `realbot_ws_${Date.now()}`;

const BOT_TYPES = [
  'constspeed',
  'grid',
  'teleport',
  'smooth',
  'macro',
  'replay',
];

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function makePoints(kind, seed) {
  const points = [];
  let t = 0;
  let x = 0.08 + (seed % 5) * 0.03;
  let y = 0.16 + (seed % 7) * 0.02;
  const replayPath = Array.from({ length: POINTS_PER_SESSION }, (_, i) => ({
    x: 0.1 + (i % 28) * 0.025,
    y: 0.5 + Math.sin(i / 5) * 0.18,
  }));

  for (let i = 0; i < POINTS_PER_SESSION; i += 1) {
    if (kind === 'constspeed') {
      t += 16;
      x = clamp(x + 0.006, 0.02, 0.96);
      y = 0.5 + Math.sin(i / 10) * 0.22;
    } else if (kind === 'grid') {
      t += i % 2 === 0 ? 18 : 35;
      x = 0.05 + ((i % 20) / 20) * 0.9;
      y = 0.1 + ((Math.floor(i / 20) % 8) / 8) * 0.8;
    } else if (kind === 'teleport') {
      t += 20;
      if (i % 35 === 0) {
        x = ((seed * 17 + i * 13) % 100) / 100;
        y = ((seed * 11 + i * 19) % 100) / 100;
      } else {
        x = clamp(x + 0.004, 0.02, 0.98);
        y = clamp(y + 0.003, 0.02, 0.98);
      }
    } else if (kind === 'smooth') {
      t += 14 + (i % 3);
      x = 0.5 + Math.cos(i / 18) * 0.35;
      y = 0.5 + Math.sin(i / 18) * 0.25;
    } else if (kind === 'macro') {
      t += i % 12 === 0 ? 120 : 10;
      x = clamp(0.12 + (i % 32) * 0.024, 0.02, 0.98);
      y = i % 2 === 0 ? 0.34 : 0.66;
    } else {
      t += 16;
      x = replayPath[i].x;
      y = replayPath[i].y;
    }

    const prev = points[points.length - 1];
    const v = prev ? Math.hypot(x - prev.x, y - prev.y) / Math.max(t - prev.t, 1) : 0;
    points.push({
      x: clamp(Number(x.toFixed(6)), 0, 1),
      y: clamp(Number(y.toFixed(6)), 0, 1),
      t,
      v: Number(v.toFixed(8)),
      type: i % 45 === 0 ? 'click' : 'move',
      pt: 'mouse',
      p: 0,
      target: i % 45 === 0 ? 'BUTTON' : 'BODY',
    });
  }

  return points;
}

async function sendSession(externalId, kind, points) {
  const ws = new WebSocket(WS_URL);
  await new Promise((resolve, reject) => {
    ws.once('open', resolve);
    ws.once('error', reject);
  });

  ws.send(JSON.stringify({
    event: 'track_metrics',
    data: {
      externalId,
      deviceId: `codex-ws-${kind}`,
      timestamp: Date.now(),
      points,
    },
  }));

  await new Promise((resolve) => setTimeout(resolve, 250));
  ws.close();
}

async function main() {
  if (!DATABASE_URL) {
    throw new Error('DATABASE_URL is required.');
  }

  const ids = [];
  for (let i = 0; i < SESSION_COUNT; i += 1) {
    const kind = BOT_TYPES[i % BOT_TYPES.length];
    const externalId = `${SESSION_PREFIX}_${String(i + 1).padStart(4, '0')}`;
    ids.push(externalId);
    await sendSession(externalId, kind, makePoints(kind, i + 1));
  }

  const pg = new Client({ connectionString: DATABASE_URL });
  await pg.connect();
  await pg.query('UPDATE "BiometricSession" SET label = $1 WHERE "externalId" = ANY($2)', ['bot', ids]);
  const result = await pg.query(
    'SELECT label, COUNT(*)::int AS count FROM "BiometricSession" WHERE "externalId" = ANY($1) GROUP BY label ORDER BY label',
    [ids],
  );
  await pg.end();

  console.log(JSON.stringify({ insertedIds: ids, counts: result.rows }, null, 2));
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
