/* Run with the same Playwright / Chromium settings as browser.cjs. Both sites and the DB are disposable. */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { setTimeout: delay } = require('node:timers/promises');
const { playwright, startService, startLiveGatePublisher, startTestPublisher, operator } = require('./browser_fixture.cjs');

async function test() {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'captcha-ai-gate-'));
  const errors = [];
  let service, site, tester, browser;
  try {
    service = await startService(directory);
    site = await startLiveGatePublisher(service.origin);
    tester = await startTestPublisher(service.origin);
    browser = await playwright().chromium.launch({ headless: true, executablePath: process.env.CHROMIUM_EXECUTABLE });

    async function visit(width, activity, host = site, blockEmbed = false) {
      const context = await browser.newContext({ viewport: { width, height: 850 } });
      try {
        const page = await context.newPage();
        page.setDefaultTimeout(8000);
        page.on('pageerror', e => errors.push(e.message));
        const claims = [];
        page.on('request', r => { if (r.url().endsWith('/api/claim')) claims.push(r.postDataJSON()); });
        await page.addInitScript(() => {
          window.completions = [];
          document.addEventListener('cutroom:continue', event => window.completions.push(event.detail.status));
        });
        if (blockEmbed) await page.route('**/embed.js', route => route.abort());
        await page.goto(host.origin);
        const trigger = page.getByRole('button', { name: 'Test challenge' });
        await trigger.waitFor();
        assert.equal(await page.locator('iframe').count(), 0);
        assert.deepEqual(claims, [], 'Simply loading a publisher page must not start an assignment');
        await activity(page, trigger, claims);
      } finally {
        await context.close();
      }
    }

    async function open(page, trigger) {
      const response = page.waitForResponse(r => r.url().endsWith('/api/claim'));
      await trigger.click();
      const claimed = await response;
      assert.equal(claimed.status(), 200);
      return (await claimed.json()).assignment;
    }

    async function closed(page, expectedEvents) {
      await page.locator('dialog[open]').waitFor({ state: 'hidden' });
      assert.deepEqual(await page.evaluate(() => window.completions), expectedEvents);
      assert.equal(await page.getByRole('button').count(), 1);
    }

    await visit(390, async (page, trigger) => {
      assert.equal(await open(page, trigger), null);
      await closed(page, ['empty']);
    });

    const run = await operator(service.origin, 'runs', { title: 'Live gate acceptance' });
    const trace = () => operator(service.origin, 'runs/' + run.id);
    const submitted = [];
    async function pick(page, trigger, claims, kind, index) {
      const assignment = await open(page, trigger);
      assert.equal(assignment.kind, kind);
      assert.equal(assignment.presentation, 'gate');
      assert.equal(claims.length, 1);
      assert.equal(claims[0].presentation, 'gate');
      const frame = page.frameLocator('dialog[open] iframe');
      const { prompt, options } = assignment.input.gate;
      await frame.getByRole('heading', { name: prompt }).waitFor();
      const option = options[index];
      const button = frame.getByRole('button', { name: option.label + ' — ' + assignment.input.clip.title });
      const submittedResponse = page.waitForResponse(r => r.url().endsWith('/api/submit'));
      await button.click();
      assert.equal((await submittedResponse).status(), 200);
      await closed(page, ['submitted']);
      const record = (await trace()).attempts.find(a => a.task_id === assignment.task_id && a.status === 'submitted');
      assert.equal(record.publisher, claims[0].publisher);
      assert.equal(record.presentation, 'gate');
      assert.equal(record.selected_option_id, option.id);
      assert.deepEqual(record.gate, assignment.input.gate);
      assert.deepEqual(record.result, option.result);
      assert.deepEqual(record.events.map(e => e.type), ['open', 'choose', 'submit']);
      assert.equal(record.events[1].value, option.id);
      submitted.push(record.task_id);
    }
    await visit(1100, (page, trigger, claims) => pick(page, trigger, claims, 'trim', 0));
    await visit(390, (page, trigger, claims) => pick(page, trigger, claims, 'trim', 2));
    await visit(390, (page, trigger, claims) => pick(page, trigger, claims, 'compare', 1));

    async function activeLease(taskId) {
      return (await trace()).attempts.find(a => a.task_id === taskId && a.status === 'leased').id;
    }
    async function waitForRelease(lease) {
      for (let i = 0; i < 50; i++) {
        if ((await trace()).attempts.some(a => a.id === lease && a.status === 'skipped')) return;
        await delay(50);
      }
      assert.fail('The gate did not release its lease');
    }
    await visit(390, async (page, trigger) => {
      const assignment = await open(page, trigger);
      const lease = await activeLease(assignment.task_id);
      await page.frameLocator('dialog[open] iframe').getByRole('button', { name: /Skip/i }).click();
      await closed(page, ['skipped']);
      await waitForRelease(lease);
    });
    await visit(1000, async (page, trigger) => {
      const assignment = await open(page, trigger);
      const lease = await activeLease(assignment.task_id);
      const frame = page.frameLocator('dialog[open] iframe');
      const button = frame.getByRole('button', { name: /Middle/ });
      await button.focus();
      await page.keyboard.press('Escape');
      await page.locator('dialog').waitFor({ state: 'detached' });
      await waitForRelease(lease);
      assert.deepEqual(await page.evaluate(() => window.completions), []);
      assert.ok(await trigger.evaluate(node => document.activeElement === node));
      assert.ok(await trigger.isVisible());
    });
    // Close while the server has leased work but the frame has not received the token.
    await visit(390, async (page, trigger) => {
      let resume, observed;
      const delayed = new Promise(resolve => { resume = resolve; });
      const committed = new Promise(resolve => { observed = resolve; });
      await page.route('**/api/claim', async route => {
        const response = await route.fetch();
        observed((await response.json()).assignment);
        await delayed;
        await route.fulfill({ response }).catch(() => {}); // The frame may already have been removed.
      });
      await trigger.click();
      const assignment = await committed;
      const lease = await activeLease(assignment.task_id);
      try {
        await page.frameLocator('dialog[open] iframe').getByRole('button', { name: /Skip/i }).focus();
        await page.keyboard.press('Escape');
        await page.locator('dialog').waitFor({ state: 'hidden' });
      } finally {
        resume();
      }
      await waitForRelease(lease);
      assert.deepEqual(await page.evaluate(() => window.completions), []);
    });
    await visit(390, async (page, trigger, claims) => {
      await trigger.click();
      await page.getByRole('button', {name:'Challenge unavailable. Try again'}).waitFor();
      assert.deepEqual(claims, []);
    }, tester, true);
    const attempts = (await trace()).attempts;
    assert.deepEqual(attempts.filter(a => a.status === 'submitted').map(a => a.task_id), submitted);
    assert.equal(attempts.filter(a => a.status === 'skipped').length, 3);
    assert.equal(attempts.length, 6);
    await visit(390, async (page, trigger, claims) => {
      // An old service can ignore sandbox=1 and issue a live ticket. The panel must refuse it.
      await page.route('**/widget?**', async route => {
        const response = await route.fetch();
        const html = (await response.text()).replace('content="s.', 'content="g.');
        await route.fulfill({response, body: html});
      });
      await trigger.click();
      await page.getByRole('button', {name:'Challenge unavailable. Try again'}).waitFor();
      assert.equal(claims.length, 0);
    }, tester);
    const liveBefore = (await operator(service.origin, 'overview')).totals;
    await visit(390, async (page, trigger, claims) => {
      assert.equal((await page.locator('main').innerText()).trim(), 'Test challenge');
      const completions = [];
      const ids = new Set();
      const clips = new Set();
      // Hold the first skip in transit while the same browser opens its next sample.
      let finishSkip;
      const delayedSkip = new Promise(resolve => { finishSkip = resolve; });
      await page.route('**/api/skip', async route => {
        await delayedSkip;
        await route.continue().catch(() => {});
      }, {times: 1});
      let group;
      for (let index = 0; index < 9; index++) {
        const job = await open(page, trigger);
        if (index === 3) finishSkip();
        assert.ok(job, 'Every click should open a new test attempt');
        assert.equal(job.presentation, 'gate');
        assert.ok(!ids.has(job.task_id), 'A previous sample was reopened');
        ids.add(job.task_id);
        clips.add(job.input.clip.id);
        group = job.run_id;
        const frame = page.frameLocator('dialog[open] iframe');
        await frame.getByText('Captcha AI', { exact: true }).waitFor();
        if (index === 2) {
          await frame.getByRole('button', { name: 'Skip', exact: true }).click();
          completions.push('skipped');
        } else if (index === 5) {
          await frame.getByRole('button', { name: /Middle/ }).focus();
          await page.keyboard.press('Escape');
        } else {
          const options = job.input.gate.options;
          const option = options[index % options.length];
          await frame.getByRole('button', {name: option.label + ' — ' + job.input.clip.title}).click();
          completions.push('submitted');
        }
        await closed(page, completions);
        assert.ok(await trigger.evaluate(el => el === document.activeElement));
      }
      assert.equal(new Set(claims.map(request => request.participant)).size, 1);
      assert.ok(clips.size > 1);
      const samples = await operator(service.origin, 'sandbox/' + group);
      assert.equal(samples.tasks.length, 9);
      assert.equal(samples.attempts.filter(a => a.status === 'submitted').length, 7);
      assert.equal(samples.attempts.filter(a => a.status === 'skipped').length, 2);
    }, tester);
    assert.deepEqual((await operator(service.origin,'overview')).totals, liveBefore);
    assert.deepEqual(errors, []);
    console.log('Verified live gate assignment, release and comparison, plus nine isolated same-browser test attempts.');
  } finally {
    if (browser) await browser.close();
    if (site) await site.stop();
    if (tester) await tester.stop();
    if (service) await service.stop();
    fs.rmSync(directory, { recursive: true, force: true });
  }
}

test().catch(error => { console.error(error); process.exitCode = 1; });
