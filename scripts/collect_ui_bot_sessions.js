const { spawn } = require('child_process');
const { existsSync } = require('fs');
const path = require('path');
const { chromium } = require('playwright-core');

const ROOT = path.resolve(__dirname, '..');
const BACKEND_DIR = path.join(ROOT, 'apps/backend');
const FRONTEND_DIR = path.join(ROOT, 'apps/frontend');
const { Client } = require(path.join(BACKEND_DIR, 'node_modules/pg'));
const DATABASE_URL = process.env.DATABASE_URL;
const FRONTEND_URL = process.env.UI_BOT_FRONTEND_URL || 'http://127.0.0.1:5173/';
const WS_URL = process.env.UI_BOT_WS_URL || 'ws://localhost:3000/api/ws';
const SESSION_COUNT = Number(process.env.UI_BOT_SESSION_COUNT || 24);
const SESSION_PREFIX = process.env.UI_BOT_SESSION_PREFIX || `realbot_ui_${Date.now()}`;
const HEADLESS = process.env.UI_BOT_HEADLESS !== '0';
const VERBOSE = process.env.UI_BOT_VERBOSE === '1';
const REUSE_SERVICES = process.env.UI_BOT_REUSE_SERVICES === '1';
const CHROME_PATHS = [
  process.env.PLAYWRIGHT_CHROME_PATH,
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
].filter(Boolean);

if (!DATABASE_URL) {
  throw new Error('DATABASE_URL is required. Create a local .env file from .env.example.');
}

function chromePath() {
  const found = CHROME_PATHS.find((candidate) => existsSync(candidate));
  if (!found) {
    throw new Error('Chrome/Edge executable was not found. Set PLAYWRIGHT_CHROME_PATH.');
  }
  return found;
}

function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function childEnv(extra = {}) {
  const env = { ...process.env };
  if (env.PATH && env.Path) {
    env.Path = env.Path || env.PATH;
    delete env.PATH;
  }
  return { ...env, ...extra };
}

function startProcess(name, cwd, command, args, env = {}) {
  const commandLine = [command, ...args].join(' ');
  const child = spawn(process.env.ComSpec || 'C:\\Windows\\System32\\cmd.exe', ['/d', '/s', '/c', commandLine], {
    cwd,
    env: childEnv(env),
    shell: false,
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  });
  child.stdout.on('data', (chunk) => {
    if (VERBOSE) process.stdout.write(`[${name}] ${chunk}`);
  });
  child.stderr.on('data', (chunk) => {
    if (VERBOSE) process.stderr.write(`[${name}] ${chunk}`);
  });
  child.on('exit', (code) => {
    if (code !== null && code !== 0) {
      process.stderr.write(`[${name}] exited with code ${code}\n`);
    }
  });
  return child;
}

function stopProcess(child) {
  if (!child || child.killed) return;
  child.stdout?.destroy();
  child.stderr?.destroy();
  child.kill();
}

async function waitForHttp(url, timeoutMs = 40000) {
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    try {
      const response = await fetch(url);
      if (response.ok) return;
    } catch {
      // wait and retry
    }
    await wait(1000);
  }
  throw new Error(`Timed out waiting for ${url}`);
}

async function waitForWs(url, timeoutMs = 40000) {
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    try {
      await new Promise((resolve, reject) => {
        const socket = new WebSocket(url);
        const timer = setTimeout(() => {
          socket.close();
          reject(new Error('timeout'));
        }, 1000);
        socket.onopen = () => {
          clearTimeout(timer);
          socket.close();
          resolve();
        };
        socket.onerror = reject;
      });
      return;
    } catch {
      await wait(1000);
    }
  }
  throw new Error(`Timed out waiting for ${url}`);
}

async function setBotLabels(ids) {
  const pg = new Client({ connectionString: DATABASE_URL });
  await pg.connect();
  await pg.query('UPDATE "BiometricSession" SET label = $1 WHERE "externalId" = ANY($2)', ['bot', ids]);
  const result = await pg.query(
    'SELECT label, COUNT(*)::int AS count FROM "BiometricSession" WHERE "externalId" = ANY($1) GROUP BY label ORDER BY label',
    [ids],
  );
  await pg.end();
  return result.rows;
}

async function runPattern(page, index) {
  const viewport = page.viewportSize() || { width: 1280, height: 720 };
  const width = viewport.width;
  const height = viewport.height;
  const pattern = index % 6;

  await page.getByLabel('Код участника').fill(`bot-pattern-${pattern}`);
  await page.getByRole('checkbox').check();
  await page.getByRole('button', { name: 'Начать сессию' }).click();
  await page.getByRole('heading', { name: 'Сессия взаимодействия' }).waitFor();

  await page.mouse.move(width * 0.12, height * 0.2);
  await page.mouse.down();
  await page.mouse.up();

  if (pattern === 0) {
    for (let i = 0; i < 90; i += 1) {
      await page.mouse.move(width * (0.12 + i * 0.007), height * (0.45 + Math.sin(i / 8) * 0.2), { steps: 1 });
      await wait(8);
    }
  } else if (pattern === 1) {
    for (let row = 0; row < 6; row += 1) {
      for (let col = 0; col < 14; col += 1) {
        await page.mouse.move(width * (0.08 + col * 0.06), height * (0.18 + row * 0.1));
        await wait(col % 2 ? 16 : 32);
      }
    }
  } else if (pattern === 2) {
    for (let i = 0; i < 80; i += 1) {
      if (i % 20 === 0) {
        await page.mouse.move(width * (0.15 + ((i * 17) % 70) / 100), height * (0.15 + ((i * 23) % 70) / 100));
      } else {
        await page.mouse.move(width * (0.3 + i * 0.005), height * (0.5 + i * 0.002));
      }
      await wait(10);
    }
  } else if (pattern === 3) {
    for (let i = 0; i < 100; i += 1) {
      await page.mouse.move(width * (0.5 + Math.cos(i / 15) * 0.32), height * (0.5 + Math.sin(i / 15) * 0.24));
      await wait(10);
    }
  } else if (pattern === 4) {
    for (let i = 0; i < 80; i += 1) {
      await page.mouse.move(width * (0.15 + (i % 25) * 0.03), height * (i % 2 ? 0.68 : 0.34));
      if (i % 15 === 0) await page.mouse.click(width * 0.5, height * 0.5);
      await wait(i % 12 === 0 ? 80 : 8);
    }
  } else {
    const pathPoints = Array.from({ length: 90 }, (_, i) => [
      width * (0.1 + (i % 30) * 0.025),
      height * (0.52 + Math.sin(i / 5) * 0.18),
    ]);
    for (const [x, y] of pathPoints) {
      await page.mouse.move(x, y);
      await wait(12);
    }
  }

  for (let target = 1; target <= 4; target += 1) {
    await page.getByRole('button', { name: `Цель ${target}` }).click();
  }
  await page.getByLabel('Контрольная фраза').fill(`automated biometric session ${index}`);
  const externalId = await page.evaluate(() => window.sessionStorage.getItem('biometric_sid'));
  await page.getByRole('button', { name: 'Завершить' }).click();
  await page.getByRole('heading', { name: /событий/ }).waitFor();
  await wait(500);
  return externalId;
}

async function collectSessions() {
  console.log(`[ui-bot] launching browser: ${chromePath()}`);
  const browser = await chromium.launch({
    executablePath: chromePath(),
    headless: HEADLESS,
  });
  const ids = [];
  try {
    for (let i = 0; i < SESSION_COUNT; i += 1) {
      console.log(`[ui-bot] session ${i + 1}/${SESSION_COUNT}`);
      const context = await browser.newContext({ viewport: { width: 1280, height: 720 } });
      await context.addInitScript(({ deviceId, index }) => {
        window.localStorage.setItem('biometric_device_instance_id', `${deviceId}-${index % 6}`);
      }, { deviceId: SESSION_PREFIX, index: i });
      const page = await context.newPage();
      page.on('console', (message) => {
        if (message.type() === 'error') {
          console.error(`[browser] ${message.text()}`);
        }
      });
      page.on('pageerror', (error) => console.error(`[browser] ${error.message}`));
      await page.goto(FRONTEND_URL, { waitUntil: 'domcontentloaded' });
      await page.waitForFunction(() => typeof window.sendBiometricChunk === 'function', null, { timeout: 10000 });
      const externalId = await runPattern(page, i);
      if (!externalId) throw new Error(`Session ${i + 1} did not produce externalId.`);
      ids.push(externalId);
      await context.close();
      await setBotLabels([externalId]);
    }
  } finally {
    await browser.close();
  }
  return ids;
}

async function main() {
  console.log(REUSE_SERVICES ? '[ui-bot] reusing backend and frontend' : '[ui-bot] starting backend and frontend');
  const backend = REUSE_SERVICES ? null : startProcess('backend', BACKEND_DIR, 'npm.cmd', ['run', 'start:dev'], { DATABASE_URL });
  const frontend = REUSE_SERVICES ? null : startProcess('frontend', FRONTEND_DIR, 'npm.cmd', ['run', 'dev', '--', '--host', '127.0.0.1'], {
      VITE_WS_URL: WS_URL,
    });

  try {
    console.log(`[ui-bot] waiting for backend websocket`);
    await waitForWs(WS_URL);
    console.log(`[ui-bot] waiting for frontend`);
    await waitForHttp(FRONTEND_URL);
    const ids = await collectSessions();
    console.log(`[ui-bot] marking sessions as bot`);
    const counts = await setBotLabels(ids);
    console.log(JSON.stringify({ insertedIds: ids, counts }, null, 2));
  } finally {
    stopProcess(backend);
    stopProcess(frontend);
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
