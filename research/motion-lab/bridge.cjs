// Offline rendering bridge. Each line replays a fresh episode up to the supplied actions.
const readline = require('node:readline');
const { createCanvas } = require('@napi-rs/canvas');

const games = new Set(['handoff', 'ferry', 'signal']);
const canvas = createCanvas(360, 240);
const ctx = canvas.getContext('2d');

function replay({ game, seed, level, variant, actions, frames }) {
  if (!games.has(game) || !Number.isSafeInteger(seed) ||
      ![0, 1].includes(level) || ![0, 1].includes(variant)) {
    throw Error('Unknown scene');
  }
  if (!Array.isArray(actions) || actions.length > 72 ||
      !actions.every(x => Number.isFinite(x) && x >= 0 && x <= 1)) {
    throw Error('Supply up to 72 horizontal positions in [0,1]');
  }
  if (!Array.isArray(frames) || !frames.every(t => Number.isInteger(t) && t >= 0 && t <= actions.length)) {
    throw Error('Observation must occur during the replay prefix');
  }
  require('./' + game + '.js');
  const g = globalThis.MotionGames[game];
  const state = g.create(seed, level, variant);
  const rendered = new Map();
  for (let t = 0; t <= actions.length; t++) {
    if (frames.includes(t)) {
      ctx.clearRect(0, 0, 360, 240);
      ctx.save();
      try {
        g.draw(ctx, state);
        rendered.set(t, canvas.toBuffer('image/png').toString('base64'));
      } finally {
        ctx.restore();
      }
    }
    if (t < actions.length) g.step(state, actions[t]);
  }
  return {
    title: g.title,
    instruction: g.instruction,
    images: frames.map(t => rendered.get(t)),
    result: actions.length === 72 ? g.result(state) : null,
  };
}

module.exports = { replay };
if (require.main === module) {
  const reader = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  reader.on('line', line => {
    try {
      console.log(JSON.stringify(replay(JSON.parse(line))));
    } catch (e) {
      console.log(JSON.stringify({ error: e.message }));
    }
  });
}
