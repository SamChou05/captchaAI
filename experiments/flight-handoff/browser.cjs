'use strict';

const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const {createServer} = require('node:http');
const path = require('node:path');

const revision = 'bed526657a62a64a163f80deb4a8627cb63871a3';
const html = 'third-party/miniwob-sandbox/html';
const taskPath = '/flight/Alaska-auto/wrapper.html';
const types = {
  '.html': 'text/html', '.css': 'text/css', '.js': 'application/javascript',
  '.json': 'application/json', '.png': 'image/png', '.woff': 'font/woff'
};

function launchChromium() {
  const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
  return chromium.launch({executablePath: process.env.CHROMIUM_EXECUTABLE});
}

// Serve only tracked files from the pinned tree. Working-copy edits and other
// local files cannot change the benchmark that this test exercises.
function benchmarkServer(checkout = path.join(__dirname, '.local', 'wge')) {
  const tree = execFileSync('git', ['-C', checkout, 'ls-tree', '-r', revision + ':' + html], {encoding: 'utf8'});
  const blobs = new Map();
  for (const entry of tree.trimEnd().split('\n')) {
    const match = /^100(?:644|755) blob ([0-9a-f]{40})\t(.+)$/.exec(entry);
    if (match) blobs.set('/' + match[2], match[1]);
  }
  assert.ok(blobs.has(taskPath), 'Missing flight.Alaska-auto in the pinned WGE checkout');
  const cache = new Map();
  return createServer((req, res) => {
    const file = new URL(req.url, 'http://localhost').pathname;
    const type = types[path.extname(file)];
    if (req.method !== 'GET' || !type || !blobs.has(file)) {
      res.writeHead(404).end();
      return;
    }
    try {
      if (!cache.has(file)) {
        cache.set(file, execFileSync('git', ['-C', checkout, 'cat-file', 'blob', blobs.get(file)]));
      }
      res.writeHead(200, {
        'Content-Type': type,
        'Content-Security-Policy': "default-src 'self'; script-src 'self' 'unsafe-inline' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; form-action 'self'; frame-ancestors 'self'",
        'Referrer-Policy': 'no-referrer'
      }).end(cache.get(file));
    } catch {
      res.writeHead(500).end('Could not read pinned benchmark asset');
    }
  });
}

async function openTrip(browser, origin, seed, mode = 'test') {
  const context = await browser.newContext({serviceWorkers: 'block'});
  try {
    await context.route('**/*', route =>
      new URL(route.request().url()).origin === origin ? route.continue() : route.abort());
    const page = await context.newPage();
    page.setDefaultTimeout(6000);
    await page.goto(origin + taskPath);
    await page.locator('#sync-task-cover').waitFor();
    await page.evaluate(({seed, mode}) => {
      Math.seedrandom(seed);
      core.setDataMode(mode);
      core.startEpisodeReal();
    }, {seed, mode});
    await page.waitForFunction(() => WOB_TASK_READY);
    const goal = JSON.parse(await page.locator('#query').innerText());
    const form = page.frameLocator('#wrap');
    const body = form.locator('body');

    async function observe() {
      return body.evaluate(body => {
        const el = id => body.querySelector('#' + id);
        const shown = elem => elem.getClientRects().length !== 0;
        const day = id => {
          const field = el(id);
          return shown(field) ? field.value.split('/')[1] || '' : '';
        };
        return {
          oneWay: el('srh-isow').checked,
          from: el('geo-from').value.split(',')[0],
          to: el('geo-to').value.split(',')[0],
          departure: day('departure-date'),
          returning: day('return-date'),
          passengers: Number(el('tnum-display').textContent.trim()),
          // The form starts in coach, with cabin options collapsed. The cabin
          // macro opens that section and leaves it open for later observations.
          first: shown(el('cabin-container')) && el('cabin-first').checked
        };
      });
    }

    async function setCity(id, city) {
      const field = form.locator('#' + id);
      if ((await field.inputValue()).startsWith(city + ',')) return;
      await field.fill('');
      await field.pressSequentially(city);
      // Choose the first offered airport in the requested city. A trip card
      // with just a city name can leave multiple valid-looking suggestions.
      const prefix = new RegExp('^' + city.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ',');
      await form.locator('#input-selections-' + id + ' li').filter({hasText: prefix}).first().click();
    }

    async function setDay(id, day) {
      const field = form.locator('#' + id);
      if (day === undefined || !(await field.isVisible())) return;
      if ((await field.inputValue()).split('/')[1] === String(day)) return;
      await field.click();
      const choice = form.locator('a.cal-day').filter({hasText: new RegExp('^' + day + '$')});
      if (await choice.count()) await choice.click();
      await form.locator('#btnDone').click();
    }

    async function act(action, instruction = goal) {
      switch (action) {
        case 'oneWay':
        case 'roundTrip':
          if ((await form.locator('#srh-isow').isChecked()) !== (action === 'oneWay')) {
            await form.locator('label[for="srh-isow"]').click();
          }
          break;
        case 'from': await setCity('geo-from', instruction['Departure City']); break;
        case 'to': await setCity('geo-to', instruction['Destination City']); break;
        case 'departure': await setDay('departure-date', instruction['Departure Day']); break;
        case 'returning': await setDay('return-date', instruction['Returning Day']); break;
        case 'morePassengers':
        case 'fewerPassengers':
          await form.getByText(action === 'morePassengers' ? '+' : '-', {exact: true}).click();
          break;
        case 'first':
        case 'coach':
          if (!(await form.locator('#cabin-container').isVisible())) {
            await form.getByText('More search options', {exact: true}).click();
          }
          await form.locator('label[for="cabin-' + action + '"]').click();
          break;
        case 'submit':
          await form.getByRole('button', {name: 'Find Flights'}).click();
          await page.waitForFunction(() => WOB_DONE_GLOBAL);
          break;
        default: throw new Error('Unknown flight action: ' + action);
      }
    }

    async function score() {
      return page.evaluate(() => WOB_DONE_GLOBAL ? WOB_RAW_REWARD_GLOBAL : null);
    }
    return {goal, observe, act, score, close: () => context.close()};
  } catch (error) {
    await context.close();
    throw error;
  }
}

module.exports = {benchmarkServer, launchChromium, openTrip, taskPath};
