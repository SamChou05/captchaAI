/* End-to-end acceptance using a disposable service and two distinct publisher origins.
 * Requires Node 18+ and Playwright (or playwright-core with a Chromium executable).
 * Optional: PLAYWRIGHT_MODULE, CHROMIUM_EXECUTABLE, RELAY_TEST_PYTHON.
 */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const { createServer } = require('node:http');
const os = require('node:os');
const path = require('node:path');
const { playwright, listen, closeServer, startService, operator, adminKey } = require('./browser_fixture.cjs');

const revision = 'Please change the lead clip.';

async function publisher(origin, name) {
  let publisherId;
  const server = createServer((req, res) => {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    res.end(
      '<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">' +
        '<main><h1>' +
        name +
        '</h1><script async src="' +
        origin +
        '/embed.js" data-publisher="' +
        publisherId +
        '"></script></main>'
    );
  });
  const port = await listen(server);
  const url = 'http://localhost:' + port;
  try {
    const data = await operator(origin, 'publishers', { name, origin: url });
    publisherId = data.publisher?.id || data.id;
    assert.ok(publisherId, 'Expected a registered publisher ID');
    return { server, url, id: publisherId };
  } catch (error) {
    await closeServer(server);
    throw error;
  }
}
async function doEdit(frame, assignment, counts, changeOrder) {
  const { kind, input } = assignment;
  if (kind === 'trim') {
    const source = frame.locator('video');
    await frame.getByRole('button', { name: 'Play selected trim' }).click();
    await source.evaluate(
      (video) =>
        new Promise((resolve, reject) => {
          if (video.currentTime > 0 && !video.paused) return resolve();
          const timeout = setTimeout(() => reject(Error('Source media did not play')), 5000);
          video.addEventListener('timeupdate', () => {
            if (video.currentTime > 0) {
              clearTimeout(timeout);
              resolve();
            }
          });
        })
    );
    const end = Math.min(1000 + counts.trim * 50, input.clip.duration_ms, input.max_duration_ms);
    await frame.getByRole('slider', { name: 'End time' }).fill(String(end));
    await frame.getByRole('slider', { name: 'Start time' }).fill('75');
  } else if (kind === 'compare') {
    await frame.getByRole('button', { name: 'Choose Cut B' }).click();
  } else if (kind === 'sequence') {
    const earlier = frame.getByRole('button', { name: /^Move .* earlier$/ });
    if ((await earlier.count()) > 1) await earlier.nth(1).click();
    if (input.feedback) assert.ok((await frame.locator('.feedback').innerText()).includes(revision));
  } else if (kind === 'review') {
    await frame.getByRole('button', { name: 'Play Final sequence' }).click();
    if (changeOrder) {
      await frame.getByRole('button', { name: 'Request revision' }).click();
      await frame.getByRole('textbox').fill(revision);
    } else {
      await frame.getByRole('button', { name: 'Approve reel' }).click();
    }
  } else {
    throw new Error('Unknown edit type: ' + kind);
  }
}
async function test() {
  const { chromium } = playwright();
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'cutroom-browser-'));
  const publishers = [],
    errors = [],
    counts = {};
  let browser, service;
  try {
    service = await startService(directory);
    publishers.push(await publisher(service.origin, 'Press One'));
    publishers.push(await publisher(service.origin, 'Press Two'));
    browser = await chromium.launch({ headless: true, executablePath: process.env.CHROMIUM_EXECUTABLE });
    await operator(service.origin, 'runs', { title: 'Automated browser demonstration · two test publisher sites' });
    const starting = await operator(service.origin, 'overview');
    assert.equal(starting.runs.length, 1, 'Expected exactly one run in the private test database');
    const runId = starting.runs[0].id;
    const expectedClips = starting.manifest.clips.length;
    const expectedContributions = 3 * expectedClips + 4; // Two trims + comparison per shot; two sequence/review rounds.
    for (let visit = 0; visit < expectedContributions; visit++) {
      const context = await browser.newContext({ viewport: { width: visit % 2 ? 390 : 1000, height: 850 } });
      try {
        const page = await context.newPage();
        page.setDefaultTimeout(10000);
        page.on('pageerror', (error) => errors.push(error.message));
        const site = publishers[visit % publishers.length];
        const claims = [];
        page.on('request', (req) => {
          if (req.url().endsWith('/api/claim')) claims.push(req.postDataJSON());
        });
        await page.addInitScript(() => {
          window.completionSignals = [];
          window.addEventListener('message', (event) => {
            if (event.data?.type === 'relay:complete') window.completionSignals.push(event.data);
          });
        });
        await page.goto(site.url);
        const frame = page.frameLocator('iframe').first();
        const optIn = frame.getByRole('button', { name: 'Open an assignment' });
        await optIn.waitFor();
        assert.equal(claims.length, 0, 'An embed must wait for the visitor to opt in');
        const allocated = page.waitForResponse((r) => r.url().endsWith('/api/claim'));
        await optIn.click();
        const claim = await allocated;
        assert.ok(claim.ok(), 'Publisher claim failed: ' + claim.status());
        const { assignment } = await claim.json();
        assert.equal(assignment.run_id, runId);
        assert.equal(claims[0].publisher, site.id);
        counts[assignment.kind] = (counts[assignment.kind] || 0) + 1;
        await doEdit(frame, assignment, counts, counts.review === 1);
        let commit = frame.locator('#submit-edit');
        if (visit === 0) {
          // The draft must survive a publisher refresh, even in a third-party frame.
          await page.reload();
          const start = frame.getByRole('slider', { name: 'Start time' });
          await start.waitFor();
          assert.equal(await start.inputValue(), '75');
          // Commit on the server, then lose the response. Retrying must reuse the original submission.
          await page.route('**/api/submit', async (route) => {
            const committed = await route.fetch();
            assert.ok(committed.ok(), 'Interrupted save must have reached the server');
            await route.abort('failed');
          }, { times: 1 });
          await commit.click();
          commit = frame.getByRole('button', { name: 'Retry save' });
          await commit.waitFor();
          await page.reload();
        }
        const saved = page.waitForResponse((r) => r.url().endsWith('/api/submit'));
        await commit.click();
        const response = await saved;
        assert.ok(response.ok(), 'Submission failed: ' + (await response.text()));
        await frame.getByRole('heading', { name: 'Edit saved.' }).waitFor();
        await page.waitForFunction(() => window.completionSignals.length === 1);
        const signals = await page.evaluate(() => window.completionSignals);
        assert.deepEqual(signals, [{ type: 'relay:complete', status: 'submitted' }]);
      } finally {
        await context.close();
      }
    }
    assert.deepEqual(counts, { trim: 2 * expectedClips, compare: expectedClips, sequence: 2, review: 2 });
    const record = await operator(service.origin, 'runs/' + encodeURIComponent(runId));
    assert.equal(record.run.status, 'complete');
    assert.equal(record.timeline.length, expectedClips);
    assert.deepEqual(record.review, { decision: 'approve', note: '' });
    const submitted = record.attempts.filter((a) => a.status === 'submitted');
    assert.equal(submitted.length, expectedContributions, 'A retried save must only count once');
    assert.equal(new Set(submitted.map((a) => a.visitor)).size, expectedContributions);
    assert.deepEqual(new Set(submitted.map((a) => a.publisher)), new Set(publishers.map((p) => p.id)));
    assert.ok(submitted.every((a) => a.events[0].type === 'open' && a.events.at(-1).type === 'submit'));
    assert.ok(submitted.some((a) => a.events.some((e) => e.type === 'trim_in')));
    assert.ok(submitted.some((a) => a.result.note === revision));
    const film = await fetch(service.origin + '/api/operator/runs/' + runId + '/film.mp4', {
      headers: { Authorization: 'Bearer ' + adminKey }
    });
    assert.ok(film.ok, 'Reviewed film could not be rendered: ' + film.status);
    const encoded = Buffer.from(await film.arrayBuffer());
    assert.ok(encoded.length > 1024 && encoded.toString('ascii', 4, 8) === 'ftyp', 'Expected a playable MP4');
    const download = await fetch(service.origin + '/api/operator/runs/' + runId + '/bundle.zip', {
      headers: { Authorization: 'Bearer ' + adminKey }
    });
    assert.equal(download.status, 200, 'Expected the verified dataset ZIP');
    const archive = Buffer.from(await download.arrayBuffer());
    assert.equal(archive.toString('ascii', 0, 2), 'PK');
    if (process.env.CUTROOM_TEST_EXPORT_DIR) {
      const folder = path.resolve(process.env.CUTROOM_TEST_EXPORT_DIR);
      fs.mkdirSync(folder, { recursive: true });
      fs.writeFileSync(path.join(folder, 'automated-relay.zip'), archive);
      fs.writeFileSync(path.join(folder, 'automated-rough-cut.mp4'), encoded);
    }
    assert.deepEqual(errors, []);
    console.log(
      'Verified',
      expectedContributions,
      'isolated visitor sessions across two publisher sites, including real playback, revision, and approval.'
    );
  } finally {
    if (browser) await browser.close();
    for (const site of publishers) await closeServer(site.server);
    if (service) await service.stop();
    fs.rmSync(directory, { recursive: true, force: true });
  }
}
test().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
