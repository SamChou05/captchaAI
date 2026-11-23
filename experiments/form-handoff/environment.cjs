'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const {spawn} = require('node:child_process');

const revision = 'b7ef0d669d77d2afd41ff4d51ab31becbdeff30b';
const source = 'https://raw.githubusercontent.com/formfactory-ai/formfactory/' + revision + '/';
const local = path.join(__dirname, '.local', 'formfactory', revision);
const origin = 'http://127.0.0.1';
const pathname = '/professional-business/rental-application';
const bootstrap = 'https://stackpath.bootstrapcdn.com/bootstrap/4.5.2/css/bootstrap.min.css';
const assets = {
  base: ['templates/base.html', '70301fa63a863b0c7fde9dc4e18a49da641eb5d5'],
  form: ['templates/B12.html', '6d6965cc61520618873a708820ed91e4e3d04564'],
  documents: ['data/data2/real_estate_rental_applications.txt', '4987b210e4c70af33debbb99c4c65c644adf6db2'],
  answers: ['data/data1/real_estate_rental_applications.json', 'e3a5d8fec79ed3eede487b56a2496db46b0d6160'],
  evaluator: ['eval/evaluator.py', '7d8f3d77fd13a1c22b99fdb497e8a31cc83580dc'],
  style: ['bootstrap-4.5.2.min.css', '5b0fbe5b7ad705f6a937c4998ad02f73d8f0d976fe231b74aef0ec996990c93a']
};

async function asset(key) {
  const [name, digest] = assets[key];
  const file = path.join(local, name);
  let body, missing = false;
  try {
    body = await fs.readFile(file);
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
    const response = await fetch(key === 'style' ? bootstrap : source + name,
      {signal: AbortSignal.timeout(30000)});
    if (!response.ok) throw new Error('Could not load ' + name + ' (' + response.status + ')');
    body = Buffer.from(await response.arrayBuffer());
    missing = true;
  }
  const hash = crypto.createHash(key === 'style' ? 'sha256' : 'sha1');
  if (key !== 'style') hash.update('blob ' + body.length + '\0');
  assert.equal(hash.update(body).digest('hex'), digest, 'Unexpected contents for ' + name);
  if (missing) {
    await fs.mkdir(path.dirname(file), {recursive:true});
    const tmp = file + '.' + crypto.randomUUID();
    try {
      await fs.writeFile(tmp, body);
      await fs.rename(tmp, file);
    } finally {
      await fs.rm(tmp, {force:true});
    }
  }
  return {file, text: body.toString('utf8')};
}

function render(base, form) {
  // Resolve the two Jinja blocks of the upstream B12 template. Its shared
  // footer references three unpublished JS files; B12's controls are native.
  const content = /{% block content %}([\s\S]*?){% endblock %}/.exec(form)[1]
    .replace("{{ url_for('rental_application') }}", pathname);
  const title = /{% block title %}(.*?){% endblock %}/.exec(form)[1];
  return base.replace(/{% block title %}.*?{% endblock %}/, title)
    .replace('{% block content %}{% endblock %}', () => content)
    .replace(bootstrap, '/bootstrap.css')
    .replace(/\s*<script src="{{[^"]+}}"><\/script>/g, '');
}

function parseDocuments(text) {
  const starts = [...text.matchAll(/^(\d+)\.\s+/gm)];
  assert.deepEqual(starts.map(hit => Number(hit[1])), Array.from({length:50}, (_, i) => i + 1));
  return starts.map((hit, i) => text.slice(hit.index + hit[0].length,
    starts[i + 1]?.index ?? text.length).trim());
}

async function loadEnvironment() {
  // Browser and actor receive only published prose and the public template.
  const [base, form, documents, style] = await Promise.all(['base','form','documents','style'].map(asset));
  const html = render(base.text, form.text);
  const cases = parseDocuments(documents.text);
  async function open(browser, caseId) {
    assert.ok(Number.isInteger(caseId) && caseId >= 1 && caseId <= cases.length, 'Unknown case');
    const context = await browser.newContext({serviceWorkers:'block'});
    try {
      // Fulfill these two paths from verified bytes. No raw application, DOM state,
      // or visitor-entered value leaves this context, even on native submission.
      await context.route('**/*', route => {
        const url = route.request().url();
        if (route.request().method() === 'GET' && url === origin + pathname) {
          return route.fulfill({contentType:'text/html; charset=utf-8', body:html});
        }
        if (url === origin + '/bootstrap.css') return route.fulfill({contentType:'text/css', body:style.text});
        return route.abort();
      });
      const page = await context.newPage();
      await page.goto(origin + pathname);
      const formElement = page.locator('form');
      // Both file inputs and References (Optional) lack targets in the published
      // rental schema. They remain on the page, outside the policy action space.
      const controls = formElement.locator('input:not([type="file"]), textarea:not(#references), select');
      const schema = await controls.evaluateAll(els => els.map(el => ({
        id: el.id, label: el.labels[0].textContent.trim(),
        type: el.tagName === 'SELECT' ? 'select' : el.type,
        options: [...(el.options || [])].map(o => ({value:o.value,label:o.textContent.trim()}))
      })));
      assert.equal(schema.length, 19, 'Original B12 schema changed');
      const byId = new Map(schema.map(field => [field.id, field]));
      let submitted = false;
      async function observe() {
        const values = await controls.evaluateAll(els => els.map(el => el.value));
        return schema.map((field,i) => ({...field, value:values[i], options:field.options.map(opt=>({...opt}))}));
      }
      async function act(id, value) {
        assert.ok(!submitted, 'Episode has already been submitted');
        const field = byId.get(id);
        if (!field || typeof value !== 'string') return false;
        const el = formElement.locator('#' + id);
        if (field.type === 'select') {
          const match = field.options.find(opt => opt.value === value ||
            opt.label.toLowerCase() === value.trim().toLowerCase());
          if (!match) return false;
          await el.selectOption(match.value);
        } else {
          if (field.type === 'date' && value) {
            value = value.trim().replaceAll('/', '-');
            if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
            const dt = new Date(value + 'T00:00:00Z');
            if (!Number.isFinite(dt.getTime()) || dt.toISOString().slice(0,10) !== value) return false;
          }
          if (field.type === 'number' && value && !/^-?(?:\d+|\d*\.\d+)(?:e[+-]?\d+)?$/i.test(value)) return false;
          if (field.type === 'number' && value && !Number.isFinite(Number(value))) return false;
          await el.fill(value);
        }
        return true;
      }
      async function submit() {
        assert.ok(!submitted, 'Episode has already been submitted');
        submitted = true;
        // The benchmark server's POST simply acknowledges and stores the form.
        // Capture locally, including native validation when a policy times out.
        await formElement.evaluate(form => form.addEventListener('submit', event => {
          event.preventDefault();
          form.dataset.submitted = 'yes';
        }, {once:true}));
        await formElement.locator('button[type=submit]').click();
        const state = await observe();
        const invalid = await controls.evaluateAll(els => els.filter(el => !el.validity.valid).map(el => el.id));
        const nativeSubmit = await formElement.getAttribute('data-submitted') === 'yes';
        return {predictions:Object.fromEntries(state.map(f => [f.label, f.value])), invalid, nativeSubmit};
      }
      return {document:cases[caseId-1], observe, act, submit, close:() => context.close()};
    } catch (error) {
      await context.close();
      throw error;
    }
  }
  return {caseIds:cases.map((_,i)=>i+1), open};
}

async function gradeSubmissions(rows) {
  // This is the sole call that fetches the answer key. It runs only after
  // predictions have been captured. The child returns aggregate checks, not gold.
  const [answers, evaluator] = await Promise.all(['answers', 'evaluator'].map(asset));
  const args = [path.join(__dirname,'grade.py'), answers.file, evaluator.file];
  return new Promise((resolve,reject) => {
    const proc = spawn(process.env.FORMFACTORY_PYTHON || 'python3', args, {stdio:['pipe','pipe','pipe']});
    let output='', errors='';
    proc.stdout.setEncoding('utf8').on('data', chunk => { output += chunk; });
    proc.stderr.setEncoding('utf8').on('data', chunk => { errors += chunk; });
    proc.on('error', reject);
    proc.stdin.on('error', reject);
    proc.on('close', code => {
      if (code !== 0) return reject(new Error('Grade failed (' + code + '): ' + errors));
      try { resolve(JSON.parse(output)); } catch (error) { reject(error); }
    });
    proc.stdin.end(JSON.stringify(rows));
  });
}

module.exports = {loadEnvironment, gradeSubmissions, parseDocuments, revision};
