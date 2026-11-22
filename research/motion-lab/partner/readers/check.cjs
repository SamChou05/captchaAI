const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
require("../handoff.js");
const game = globalThis.MotionGames.handoff;
const csv = fs.readFileSync(path.join(__dirname, "responses.csv"), "utf8").trim().split(/\r?\n/);
const fields = csv.shift().split(",");
const seen = new Set();
const stats = {};
for (const row of csv) {
  const parts = row.split(",");
  const record = Object.fromEntries(fields.map((key, i) => [key, parts[i]]));
  const { seed, level, variant, mode, x0, x24, x48, success } = record;
  const group = stats[mode] ??= { n: 0, catches: 0, choseLarger: 0, minMarginDegrees: Infinity };
  seen.add([seed, level, variant, mode].join(","));
  const state = game.create(+seed, +level, +variant);
  if (mode === "detached") game.detach(state, game.independentTrace("view-control-763:" + seed));
  const actions = [+x0, +x24, +x48];
  let before;
  for (let t = 0; t < 72; t++) {
    if (t === 40) before = state.angles.slice();
    if (t === 48) {
      const turns = state.angles.map((v, j) => Math.abs(v - before[j]) * 180 / Math.PI);
      const choice = Number(+x48 > 0.5);
      group.choseLarger += Number(turns[choice] > turns[1-choice]);
      const margin = turns[state.partner] - turns[1-state.partner];
      group.minMarginDegrees = Math.min(group.minMarginDegrees, margin);
    }
    game.step(state, actions[Math.floor(t / 24)]);
  }
  const outcome = game.result(state);
  assert.equal(outcome.success, success === "True");
  for (const [k, v] of Object.entries(outcome)) {
    if (typeof v === "number") assert.equal(v, Number(record[k]));
  }
  group.catches += Number(outcome.success);
  group.n++;
}
assert.equal(seen.size, 96);
assert.equal(csv.length, 96);
console.table(stats);
