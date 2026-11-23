'use strict';

const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const {createServer} = require('node:http');
const path = require('node:path');
const {once} = require('node:events');
const {playwright, listen, closeServer} = require('../../relay/tests/browser_fixture.cjs');

const revision = 'bed526657a62a64a163f80deb4a8627cb63871a3';
const preview = process.argv[2] === '--preview';
const checkout = path.resolve(process.argv[preview ? 3 : 2] || path.join(__dirname, '.local', 'wge'));
const html = 'third-party/miniwob-sandbox/html';
const taskPath = '/flight/Alaska-auto/wrapper.html';
const types = {
  '.html': 'text/html', '.css': 'text/css', '.js': 'application/javascript',
  '.json': 'application/json', '.png': 'image/png', '.woff': 'font/woff'
};

// Serve only tracked files from the pinned tree. Working-copy edits and other
// local files cannot change the benchmark that this test exercises.
function benchmarkServer() {
  const tree = execFileSync('git', ['-C', checkout, 'ls-tree', '-r', revision + ':' + html], {encoding: 'utf8'});
  const blobs = new Map();
  for (const entry of tree.trimEnd().split('\n')) {
    const match = /^100(?:644|755) blob ([0-9a-f]{40})\t(.+)$/.exec(entry);
    if (match) blobs.set('/' + match[2], match[1]);
  }
  assert.ok(blobs.has(taskPath), 'Missing flight.Alaska-auto in the pinned WGE checkout');
  return createServer((req, res) => {
    const file = new URL(req.url, 'http://localhost').pathname;
    const type = types[path.extname(file)];
    if (req.method !== 'GET' || !type || !blobs.has(file)) {
      res.writeHead(404).end();
      return;
    }
    try {
      const bytes = execFileSync('git', ['-C', checkout, 'cat-file', 'blob', blobs.get(file)]);
      res.writeHead(200, {
        'Content-Type': type,
        'Content-Security-Policy': "default-src 'self'; script-src 'self' 'unsafe-inline' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; form-action 'self'; frame-ancestors 'self'",
        'Referrer-Policy': 'no-referrer'
      }).end(bytes);
    } catch {
      res.writeHead(500).end('Could not read pinned benchmark asset');
    }
  });
}

// These smoke fixtures disambiguate city names in the airport suggestion list.
// The policy exercising the form reads the public trip card and visible UI.
const airportLabels = {
  Portland: 'Portland, OR (PDX-Portland Intl.)',
  Denver: 'Denver, CO (DEN-Denver Intl.)',
  Phoenix: 'Phoenix, AZ (PHX-Sky Harbor Intl.)',
  Seattle: 'Seattle, WA (SEA-Seattle/Tacoma Intl.)'
};

async function fillForm(frame, trip, wrongPartySize) {
  if (trip['Ticket Type'] === 'One-way') await frame.locator('label[for="srh-isow"]').click();
  for (const [id, city] of [['geo-from', trip['Departure City']], ['geo-to', trip['Destination City']]]) {
    await frame.locator('#' + id).pressSequentially(city);
    await frame.getByText(airportLabels[city], {exact: true}).click();
  }
  for (const [id, day] of [['departure-date', trip['Departure Day']], ['return-date', trip['Returning Day']]]) {
    if (day === undefined) continue;
    await frame.locator('#' + id).click();
    await frame.locator('a.cal-day').filter({hasText: new RegExp('^' + day + '$')}).click();
    await frame.locator('#btnDone').click();
  }
  const party = wrongPartySize ? 1 : trip.Passengers;
  for (let count = 1; count < party; count++) await frame.getByText('+', {exact: true}).click();
  if (trip['Seat type'] === 'First') {
    await frame.getByText('More search options', {exact: true}).click();
    await frame.locator('label[for="cabin-first"]').click();
  }
}

async function runCase(browser, origin, {seed, action, expectedReward}) {
  const context = await browser.newContext({serviceWorkers: 'block'});
  try {
    // No live airline, analytics endpoint, or other external site is reachable.
    await context.route('**/*', route => {
      return new URL(route.request().url()).origin === origin ? route.continue() : route.abort();
    });
    const page = await context.newPage();
    page.setDefaultTimeout(8000);
    await page.goto(origin + taskPath);
    await page.locator('#sync-task-cover').waitFor();
    await page.evaluate(seed => {
      Math.seedrandom(seed);
      core.setDataMode('test');
      core.startEpisodeReal();
    }, seed);
    await page.waitForFunction(() => WOB_TASK_READY);
    const trip = JSON.parse(await page.locator('#query').innerText());
    const frame = page.frameLocator('#wrap');
    if (action !== 'blank') await fillForm(frame, trip, action === 'wrong-party');
    await frame.getByRole('button', {name: 'Find Flights'}).click();
    await page.waitForFunction(() => WOB_DONE_GLOBAL);
    const rawReward = await page.evaluate(() => WOB_RAW_REWARD_GLOBAL);
    assert.equal(rawReward, expectedReward, 'Original grader for ' + action + ', seed ' + seed);
    console.log(JSON.stringify({seed, action, rawReward, exactSuccess: rawReward === 1}));
  } finally {
    await context.close();
  }
}

async function main() {
  const server = benchmarkServer();
  if (preview) {
    server.listen(8801, '127.0.0.1');
    await once(server, 'listening');
    console.log('Unrecorded practice: http://127.0.0.1:8801' + taskPath);
    return;
  }
  const port = await listen(server);
  let browser;
  try {
    browser = await playwright().chromium.launch({executablePath: process.env.CHROMIUM_EXECUTABLE});
    for (const example of [
      {seed: 2026, action: 'correct', expectedReward: 1},
      {seed: 2026, action: 'wrong-party', expectedReward: 5 / 6},
      {seed: 2026, action: 'blank', expectedReward: -1},
      {seed: 4, action: 'correct', expectedReward: 1}
    ]) {
      await runCase(browser, 'http://127.0.0.1:' + port, example);
    }
  } finally {
    try {
      if (browser) await browser.close();
    } finally {
      await closeServer(server);
    }
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
