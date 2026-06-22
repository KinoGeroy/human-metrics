const fs = require('fs');
const path = require('path');
const { Client } = require('pg');

const DATABASE_URL = process.env.DATABASE_URL;
const OUTPUT = process.env.BOT_EXPORT_PATH
  || path.resolve(__dirname, '../../../packages/ml-engine/data/real_bot_sessions.csv');

function csvCell(value) {
  if (value === null || value === undefined) return '';
  const text = String(value);
  if (/[",\n\r]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

async function main() {
  if (!DATABASE_URL) {
    throw new Error('DATABASE_URL is required.');
  }

  const pg = new Client({ connectionString: DATABASE_URL });
  await pg.connect();
  const result = await pg.query(
    'SELECT id, "externalId", "deviceId", label, points FROM "BiometricSession" WHERE label = $1 ORDER BY "externalId"',
    ['bot'],
  );
  await pg.end();

  const rows = [['session_id', 'external_id', 'device_id', 'label', 'x', 'y', 't', 'v', 'p', 'pt', 'type', 'target']];
  for (const session of result.rows) {
    const points = Array.isArray(session.points) ? session.points : [];
    for (const point of points) {
      rows.push([
        session.id,
        session.externalId,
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
  console.log(JSON.stringify({ output: OUTPUT, sessions: result.rows.length, rows: rows.length - 1 }, null, 2));
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
