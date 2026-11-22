const assert = require("node:assert/strict");
require("./handoff.js");
const game = MotionGames.handoff;
const count = 5000;
const wrap = (x) => Math.atan2(Math.sin(x), Math.cos(x));
const observed = (s, bins) =>
  s.angles.map((a) =>
    bins ? (Math.round((a * bins) / (2 * Math.PI)) * 2 * Math.PI) / bins : a,
  );
const tests = [
  ["left", "guess", false, 0],
  ["right", "guess", false, 0],
  ["endpoint alignment", "random", true, 0],
  ["one exact", "one", false, 0],
  ["two exact", "reverse", false, 0],
  ["two, 8 directions", "reverse", false, 8],
  ["two random, 8 directions", "random", false, 8],
  ["two random, exact", "random", false, 0],
  ["direction only", "reverse", false, 0],
  ["tap and hold", "hold", false, 8],
];
function received(state, frames, label, alignment) {
  if (label === "left") return 0;
  if (label === "right") return 1;
  const cost = [0, 0];
  for (const i of [0, 1]) {
    if (alignment) {
      cost[i] = Math.abs(wrap(frames.at(-1)[i] - frames.at(-1)[2]));
    } else {
      for (let t = 1; t < frames.length; t++) {
        let r = wrap(frames[t][i] - frames[t - 1][i]);
        let h = wrap(frames[t][2] - frames[t - 1][2]);
        if (label === "direction only") {
          cost[i] += Number(Math.sign(r) !== Math.sign(h));
        } else cost[i] += wrap(r - h) ** 2;
      }
    }
  }
  return cost[1] + 1e-9 < cost[0] ? 1 : 0;
}
function trial(seed, level, variant, test, detached) {
  const [label, probe, alignment, bins] = test;
  const s = game.create(seed, level, variant);
  const data = game.independentTrace("observer:" + seed);
  if (detached) game.detach(s, game.independentTrace("replay:" + seed));
  const frames = [observed(s, bins)];
  for (let t = 0; t < 48; t++) {
    let x;
    if (probe === "random") x = data[t];
    else if (probe === "guess") x = 0.5;
    else if (probe === "hold" || probe === "one" || t < 24) x = 235 / 360;
    else x = 125 / 360;
    game.step(s, x);
    if (t === 23 || (t === 47 && probe !== "one"))
      frames.push(observed(s, bins));
  }
  const side = received(s, frames, label, alignment);
  for (let t = 48; t < 72; t++) game.step(s, side === 0 ? 96 / 360 : 264 / 360);
  const res = game.result(s);
  assert.equal(res.success, side === res.partner);
  return [0 + res.success, side];
}
const output = {};
for (const level of [0, 1]) {
  output[level] = {};
  for (const test of tests) {
    const row = {};
    for (const detached of [false, true]) {
      let catches = 0,
        right = 0;
      for (let seed = 0; seed < count; seed++)
        for (const variant of [0, 1]) {
          const [got, side] = trial(seed, level, variant, test, detached);
          catches += got;
          right += side;
        }
      row[detached ? "replay" : "active"] = { catches, right };
    }
    output[level][test[0]] = row;
  }
}
console.log(JSON.stringify(output, null, 2));
for (let seed = 0; seed < count; seed++) {
  const states = [0, 1].map((v) => game.create(seed, 1, v));
  for (let t = 0; t < 72; t++) {
    assert.deepEqual(states[0].angles, states[1].angles);
    assert.deepEqual(states[0].homes, states[1].homes);
    for (const s of states) game.step(s, 0.5);
  }
  for (const variant of [0, 1]) {
    const s = game.create(seed, 1, variant);
    for (let t = 0; t < 72; t++) game.step(s, game.control(s));
    assert(game.result(s).success);
  }
}
