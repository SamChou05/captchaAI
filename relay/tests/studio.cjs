/* Inspect the data captured by the one-button test through the actual operator UI. */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {adminKey, operator, playwright, startService, startTestPublisher} = require('./browser_fixture.cjs');

async function smoke() {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'captcha-ai-studio-'));
  const failures = [];
  let service, publisher, browser;
  try {
    service = await startService(directory);
    publisher = await startTestPublisher(service.origin);
    const run = await operator(service.origin, 'runs', {title:'Studio inspection'});
    browser = await playwright().chromium.launch({headless:true, executablePath:process.env.CHROMIUM_EXECUTABLE});
    const context = await browser.newContext({viewport:{width:1280,height:850}});
    context.on('page', page => page.on('pageerror', error => failures.push(error.message)));
    const preview = await context.newPage();
    await preview.goto(publisher.origin);
    assert.equal((await preview.locator('body').innerText()).trim(), 'Test challenge');
    const claim = preview.waitForResponse(response => response.url().endsWith('/api/claim'));
    await preview.getByRole('button', {name:'Test challenge'}).click();
    const task = (await (await claim).json()).assignment;
    const selected = task.input.gate.options[1];
    const submitted = preview.waitForResponse(response => response.url().endsWith('/api/submit'));
    await preview.frameLocator('dialog[open] iframe').getByRole('button', {name:new RegExp(selected.label)}).click();
    assert.equal((await (await submitted).json()).status, 'submitted');
    await preview.locator('dialog[open]').waitFor({state:'hidden'});
    assert.equal((await preview.locator('body').innerText()).trim(), 'Test challenge');

    const studio = await context.newPage();
    await studio.goto(service.origin);
    await studio.getByLabel('Operator token').fill(adminKey);
    await studio.getByRole('button', {name:'Open studio'}).click();
    const nav = studio.getByRole('navigation', {name:'Workspace'});
    await nav.getByRole('link', {name:'Test history'}).click();
    const samplePath = '#tests/' + task.run_id + '/' + task.task_id;
    const sampleLink = studio.locator('a[href="' + samplePath + '"]').first();
    await sampleLink.click();
    assert.equal(new URL(studio.url()).hash, samplePath);
    await studio.getByText(task.input.clip.title, {exact:false}).first().waitFor();
    await studio.getByText(selected.label + ' · Selected', {exact:false}).waitFor();
    await studio.getByRole('heading', {name:'Event trace'}).waitFor();
    await studio.getByText('Raw task data', {exact:true}).click();
    const raw = JSON.parse(await studio.locator('details[open] pre').innerText());
    assert.equal(raw.task.id, task.task_id);
    assert.equal(raw.attempts[0].selected_option_id, selected.id);
    assert.deepEqual(raw.attempts[0].events.map(e => e.type), ['open', 'choose', 'submit']);
    await studio.getByRole('button', {name:'Preview selected cut'}).click();
    await studio.waitForFunction(() => {
      const video = document.querySelector('dialog[open] video');
      return video && video.readyState >= 2 && video.currentTime > 0;
    });
    await studio.getByRole('dialog').getByRole('button', {name:'Close'}).click();
    await studio.reload();
    await studio.getByText(selected.label, {exact:false}).first().waitFor();
    await studio.goBack();
    await sampleLink.waitFor();

    await nav.getByRole('link', {name:'Tasks', exact:true}).click();
    const live = await operator(service.origin, 'runs/' + run.id);
    const livePath = '#tasks/' + run.id + '/' + live.tasks[0].id;
    await studio.locator('a[href="' + livePath + '"]').first().click();
    assert.equal(new URL(studio.url()).hash, livePath);
    assert.equal(live.attempts.length, 0);
    await nav.getByRole('link', {name:'Publishers'}).click();
    await studio.getByText('Local test page', {exact:true}).waitFor();
    await studio.setViewportSize({width:390,height:844});
    await studio.goto(service.origin + '/' + samplePath);
    await studio.getByText(selected.label, {exact:false}).first().waitFor();
    assert.ok(await studio.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1),
              'Mobile inspection should fit the viewport');
    assert.deepEqual(failures, []);
    console.log('Verified challenge to operator record, isolated collection tasks, deep links, history, and mobile inspection.');
  } finally {
    if (browser) await browser.close();
    if (publisher) await publisher.stop();
    if (service) await service.stop();
    fs.rmSync(directory, {recursive:true, force:true});
  }
}
smoke().catch(error => { console.error(error); process.exitCode = 1; });
