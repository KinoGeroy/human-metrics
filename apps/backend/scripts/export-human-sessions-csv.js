const fs = require('fs');
const path = require('path');
const { Client } = require('pg');

require('dotenv').config({ path: path.resolve(__dirname, '../.env') });

const DATABASE_URL = process.env.DATABASE_URL;
const OUTPUT = process.env.HUMAN_EXPORT_PATH
  || path.resolve(__dirname, '../../../packages/ml-engine/data/prospective_human_sessions.csv');

function csvCell(value) {
  if (value === null || value === undefined) return '';
  const text = String(value);
  return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function sessionMetadata(externalId, deviceId) {
  const sessionParts = String(externalId).split('__');
  const deviceMatch = /^device=([^|]+)/.exec(String(deviceId));
  return {
    participantId: sessionParts[1] || 'unknown',
    deviceInstanceId: sessionParts[2] || deviceMatch?.[1] || 'unknown',
  };
}

async function main() {
  if (!DATABASE_URL) throw new Error('DATABASE_URL is required.');
  const pg = new Client({ connectionString: DATABASE_URL });
  await pg.connect();
  const result = await pg.query(
    `SELECT id, "externalId", "deviceId", label, points
     FROM "BiometricSession"
     WHERE label = $1 AND "externalId" LIKE $2
     ORDER BY "createdAt"`,
    ['human', 'human__%'],
  );
  await pg.end();

  const rows = [[
    'session_id', 'external_id', 'participant_id', 'device_instance_id',
    'device_id', 'label', 'x', 'y', 't', 'v', 'p', 'pt', 'type', 'target',
  ]];
  for (const session of result.rows) {
    const metadata = sessionMetadata(session.externalId, session.deviceId);
    const points = Array.isArray(session.points) ? session.points : [];
    for (const point of points) {
      rows.push([
        session.id,
        session.externalId,
        metadata.participantId,
        metadata.deviceInstanceId,
        session.deviceId || 'unknown',
        session.label,
        point.x,
        point.y,
        point.t,
        point.v,
        point.p ?? 0,
        point.pt || 'mouse',
        point.type || 'move',
        point.target || 'unknown',
      ]);
    }
  }

  fs.mkdirSync(path.dirname(OUTPUT), { recursive: true });
  fs.writeFileSync(OUTPUT, rows.map((row) => row.map(csvCell).join(',')).join('\n'));
  console.log(JSON.stringify({
    output: OUTPUT,
    sessions: result.rows.length,
    participants: new Set(result.rows.map((row) => sessionMetadata(row.externalId, row.deviceId).participantId)).size,
    rows: rows.length - 1,
  }, null, 2));
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
