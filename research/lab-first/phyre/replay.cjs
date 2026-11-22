// Offline replay of the study's toy shapes with the released Planck constructors.
const fs = require("node:fs");
const {
  planck,
  CONSTANTS: C,
  COLORS,
  add_bodies,
  Circle,
  all_stopped,
  overlapping,
} = require(process.cwd() + "/" + process.argv[2]);

function target(contact) {
  const a = contact.getFixtureA().getBody().m_userData;
  const b = contact.getFixtureB().getBody().m_userData;
  return (a.is_green && b.is_blue) || (a.is_blue && b.is_green);
}

function replay(level, action) {
  const world = planck.World({ gravity: { x: 0, y: C.GRAVITY } });
  const bodies = add_bodies(level, world);
  if (action !== null) {
    const [x, y, r] = action;
    const ball = new Circle(world, x, y, r, {
      type: "dynamic",
      color: COLORS.RED,
    });
    if (overlapping(bodies, ball)) return { 20: -1, 60: -1 };
    bodies.push(ball);
  }
  let frame = 0,
    contactStart = null,
    stopped = null;
  world.on("begin-contact", (c) => {
    if (target(c)) contactStart = frame;
  });
  world.on("end-contact", (c) => {
    if (target(c)) contactStart = null;
  });
  // Approximate the plugin's wall-time tests by two constant presentation rates.
  // It steps three times per draw, using dt=1/60 s each step.
  const result = {};
  while (result[20] === undefined || result[60] === undefined) {
    if (contactStart === null) {
      if (all_stopped(bodies)) stopped ??= frame;
      else stopped = null;
    }
    for (const fps of [20, 60]) {
      if (result[fps] !== undefined) continue;
      if ((frame * 1000) / fps > C.MAX_TIME) result[fps] = 0;
      else if (contactStart !== null) {
        if (((frame - contactStart) * 1000) / fps > C.TIME_FOR_SOLUTION)
          result[fps] = 1;
      } else if (
        stopped !== null &&
        ((frame - stopped) * 1000) / fps > C.MAX_STOPPED_TIME
      )
        result[fps] = 0;
    }
    for (let k = 0; k < 3; k++)
      world.step(C.TIME_STEP, C.VELOCITY_ITERATIONS, C.POSITION_ITERATIONS);
    frame++;
  }
  return result;
}
for (const { id, bodies, actions } of JSON.parse(fs.readFileSync(0, "utf8"))) {
  const out = {},
    tested = {};
  for (const [name, action] of Object.entries(actions)) {
    out[name] = replay(bodies, action);
    tested[name] = action;
    if (process.argv[3] === "stop" && out[name][60] === 1) break;
  }
  process.stdout.write(JSON.stringify({ id, actions: tested, out }) + "\n");
}
