'use strict';
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { randomBytes } = require('node:crypto');
const { once } = require('node:events');
const fs = require('node:fs');
const { createServer } = require('node:http');
const path = require('node:path');
const { setTimeout: delay } = require('node:timers/promises');

const project = path.join(__dirname, '..');
const adminKey = randomBytes(24).toString('hex');

function playwright() {
  if (process.env.PLAYWRIGHT_MODULE) return require(process.env.PLAYWRIGHT_MODULE);
  try {
    return require('playwright');
  } catch {
    return require('playwright-core');
  }
}
async function listen(server) {
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  return server.address().port;
}
async function closeServer(server) {
  const closed = once(server, 'close');
  server.close();
  server.closeAllConnections();
  await closed;
}
async function startSite(script, args, hostname, readyPath) {
  const reservation = createServer();
  const port = await listen(reservation);
  await closeServer(reservation);
  const origin = 'http://' + hostname + ':' + port;
  const venv = path.join(project, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  const python = process.env.RELAY_TEST_PYTHON || (fs.existsSync(venv) ? venv : 'python3');
  const child = spawn(
    python,
    [path.join(project, script), '--port', String(port), ...args],
    {
      cwd: project,
      env: { ...process.env, RELAY_PUBLIC_ORIGIN: origin, RELAY_ADMIN_TOKEN: adminKey, RELAY_SEED_RUN: '0' },
      stdio: ['ignore', 'ignore', 'pipe']
    }
  );
  let stderr = '';
  child.stderr.on('data', (chunk) => {
    stderr = (stderr + chunk).slice(-3000);
  });
  const exited = once(child, 'exit').catch(() => {});
  async function stop() {
    if (child.pid && child.exitCode === null) child.kill();
    await exited;
  }
  try {
    for (let attempt = 0; attempt < 100; attempt++) {
      if (child.exitCode !== null) break;
      if (
        await fetch(origin + readyPath)
          .then((r) => r.ok)
          .catch(() => false)
      )
        return { origin, stop };
      await delay(100);
    }
    throw new Error(script + ' did not start. ' + stderr.replaceAll(adminKey, '(redacted)'));
  } catch (error) {
    await stop();
    throw error;
  }
}
async function operator(origin, route, payload) {
  const response = await fetch(origin + '/api/operator/' + route, {
    method: payload ? 'POST' : 'GET',
    headers: { Authorization: 'Bearer ' + adminKey, 'Content-Type': 'application/json', Origin: origin },
    body: payload ? JSON.stringify(payload) : undefined
  });
  assert.ok(response.ok, route + ' failed: ' + response.status);
  return response.json();
}

function startService(dataDir) {
  return startSite('service.py', ['--data-dir', dataDir], '127.0.0.1', '/healthz');
}

function startTestPublisher(serviceOrigin) {
  return startSite('local_publisher.py', ['--service', serviceOrigin], 'localhost', '/');
}

async function startLiveGatePublisher(serviceOrigin) {
  let id;
  const server = createServer((req, res) => {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    res.end('<!doctype html><button type="button" id="trigger">Test challenge</button>' +
      '<script defer src="' + serviceOrigin + '/embed.js" data-publisher="' + id +
      '" data-mode="gate" data-trigger="#trigger"></script>');
  });
  const origin = 'http://localhost:' + await listen(server);
  try {
    id = (await operator(serviceOrigin, 'publishers', {name:'Live integration', origin})).id;
    return {origin, stop: () => closeServer(server)};
  } catch (error) {
    await closeServer(server);
    throw error;
  }
}

module.exports = { playwright, listen, closeServer, startService, startTestPublisher, startLiveGatePublisher, operator, adminKey };
