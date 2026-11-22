/* Find Your Partner. A signed displacement drives a parcel robot's tape reel. */
(() => {
  "use strict";
  const ink = "#253941",
    dark = "#233d49",
    sea = "#7ecfbb",
    blue = "#568be2",
    gold = "#ffcf54";
  const endProbe = 48,
    deadline = 72,
    rate = 6.6,
    turn = Math.PI / 135;
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  const move = (a, b) => a + clamp(b - a, -rate, rate);
  const probePosition = (x) => clamp(x, 112, 248);

  function source(seed) {
    let word = 2166136261;
    for (const char of String(seed))
      word = Math.imul(word ^ char.charCodeAt(0), 16777619);
    return () => {
      word = (word + 0x9e3779b9) | 0;
      let z = Math.imul(word ^ (word >>> 16), 0x21f0aaad);
      z = Math.imul(z ^ (z >>> 15), 0x735a2d97);
      return ((z ^ (z >>> 15)) >>> 0) / 4294967296;
    };
  }

  function probeTrace(random) {
    function point() {
      return 180 + (random() < 0.5 ? -1 : 1) * (31 + 34 * random());
    }
    const p = point(),
      q = point();
    return Array.from({ length: 48 }, (_, i) => (i < 24 ? p : q) / 360);
  }

  function create(seed, level = 0, variant = 0) {
    const r = source(seed);
    const partner = (r() < 0.5 ? 0 : 1) ^ (Number(variant) & 1);
    const homes = [96 + (r() - 0.5) * 12, 264 + (r() - 0.5) * 12];
    const phases = [r(), r(), r()].map((v) => v * 2 * Math.PI);
    return {
      t: 0,
      hand: 180,
      homes,
      partner,
      phases,
      angles: phases.slice(),
      gain: level ? 0.2 : 0.48,
      age: 0,
      origins: [180, 180],
      ghost: probeTrace(r),
      replay: null,
      travel: 0,
      reversals: 0,
      lastDir: 0,
      firstMove: -1,
      hand24: 180,
      hand48: 180,
      commit: -1,
    };
  }

  // Replay consists of 48 absolute normalized target positions. With a supplied
  // trace the nominal partner follows these instead of the current receiver.
  function detach(s, trace) {
    if (
      s.t !== 0 ||
      !Array.isArray(trace) ||
      trace.length !== 48 ||
      !trace.every((x) => Number.isFinite(x) && x >= 0 && x <= 1)
    )
      throw Error(
        "Specify 48 normalized replay targets before the first tick.",
      );
    s.replay = trace.slice();
    return s;
  }

  function step(s, x) {
    if (s.t >= deadline) return s;
    const requested = Number.isFinite(x) ? x * 360 : s.hand;
    // A bounded probing lane leaves either bay reachable in the last 24 ticks.
    const target =
      s.t < endProbe ? probePosition(requested) : clamp(requested, 24, 336);
    const next = move(s.hand, target);
    const delta = next - s.hand;
    s.hand = next;
    if (s.t < endProbe) {
      s.travel += Math.abs(delta);
      const dir = Math.sign(delta);
      if (dir) {
        if (s.firstMove < 0) s.firstMove = s.t;
        if (s.lastDir && s.lastDir !== dir) s.reversals++;
        s.lastDir = dir;
      }
      s.angles[2] = s.phases[2] + turn * (s.hand - 180);
      if (s.firstMove >= 0) {
        for (let i = 0; i < 2; i++) {
          const drive = i === s.partner ? s.replay : s.ghost;
          s.origins[i] = drive
            ? move(s.origins[i], probePosition(drive[s.age] * 360))
            : s.hand;
          const dest = s.phases[i] + turn * (s.origins[i] - 180);
          s.angles[i] += (dest - s.angles[i]) * s.gain;
        }
        s.age++;
      }
    } else if (s.commit < 0 && Math.abs(delta) > 0.5) {
      s.commit = s.t;
    }
    s.t++;
    if (s.t === 24) s.hand24 = s.hand;
    if (s.t === 48) s.hand48 = s.hand;
    return s;
  }

  function result(s) {
    const target = s.homes[s.partner];
    const error = Math.abs(s.hand - target);
    return {
      success: s.t === deadline && error <= 20,
      error,
      correctSide: Number((s.hand < 180 ? 0 : 1) === s.partner),
      partner: s.partner,
      target,
      hand: s.hand,
      hand24: s.hand24,
      hand48: s.hand48,
      firstMove: s.firstMove,
      probeTravel: s.travel,
      reversals: s.reversals,
      commit: s.commit,
    };
  }
  function control(s) {
    if (s.t < 24) return 235 / 360;
    if (s.t < 48) return 125 / 360;
    return s.homes[s.partner] / 360;
  }
  function rect(c, x, y, w, h, r, fill, stroke) {
    c.beginPath();
    c.roundRect(x, y, w, h, r);
    c.fillStyle = fill;
    c.fill();
    if (stroke) {
      c.strokeStyle = stroke;
      c.lineWidth = 2;
      c.stroke();
    }
  }
  function oval(c, x, y, rx, ry, col) {
    c.beginPath();
    c.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
    c.fillStyle = col;
    c.fill();
  }
  function line(c, x, y, u, v, col, width) {
    c.beginPath();
    c.moveTo(x, y);
    c.lineTo(u, v);
    c.strokeStyle = col;
    c.lineWidth = width;
    c.stroke();
  }
  function wheel(c, x, y, a, r, stopped) {
    c.save();
    c.translate(x, y);
    const shell = stopped ? "#9caaa2" : "#fff1cf";
    const mark = stopped ? "#c9c4ad" : gold;
    oval(c, 0, 0, r + 2, r + 2, ink);
    oval(c, 0, 0, r, r, shell);
    oval(c, 0, 0, r - 3, r - 3, dark);
    c.rotate(a);
    line(c, 0, 0, 0, -r + 6, mark, 4);
    oval(c, 0, -r + 6, 3.3, 3.3, mark);
    oval(c, 0, 0, 3.4, 3.4, mark);
    c.restore();
  }

  function robot(c, x, a, stopped) {
    c.save();
    c.translate(x, 0);
    oval(c, 0, 106, 48, 4, "#dbc8a7");
    rect(c, -29, 44, 58, 55, 13, "#50a994", ink);
    for (const side of [-1, 1]) {
      const h = stopped ? 88 : 108;
      line(c, side * 27, 58, side * 36, 79, ink, 9);
      line(c, side * 36, 79, side * 14, h, ink, 9);
      line(c, side * 27, 58, side * 36, 79, "#87b6a8", 5);
      line(c, side * 36, 79, side * 14, h, "#87b6a8", 5);
      oval(c, side * 14, h, 5, 5, ink);
    }
    wheel(c, 0, 72, a, 22, stopped);
    line(c, 0, 15, 2, 6, ink, 3);
    oval(c, 2, 6, 4, 4, ink);
    oval(c, 2, 6, 2.5, 2.5, gold);
    rect(c, -30, 13, 60, 34, 13, sea, ink);
    rect(c, -25, 18, 50, 23, 9, dark);
    for (const side of [-1, 1]) {
      oval(c, side * 10, 28, 2.8, 4, "#b5ffe6");
      oval(c, side * 18, 35, 2.4, 1.6, "#faa581");
    }
    line(c, -2, 34, 2, 34, "#ade4ce", 2);
    c.restore();
  }

  function box(c, x, y) {
    rect(c, x - 13, y - 10, 26, 21, 3, "#ed8d3b", ink);
    rect(c, x - 12, y - 8, 24, 5, 2, "#ffc076");
    rect(c, x - 3, y - 9, 5, 19, 0, "#ffe18e");
    rect(c, x + 4, y + 1, 6, 5, 1, "#fff4dc");
    line(c, x + 6, y + 3, x + 8, y + 3, ink, 1);
  }

  function glove(c, x, a, stopped) {
    rect(c, x - 13, 207, 26, 39, 4, "#3764ac", ink);
    c.beginPath();
    c.moveTo(x - 13, 208);
    c.bezierCurveTo(x - 15, 206, x - 28, 196, x - 24, 187);
    c.quadraticCurveTo(x - 22, 182, x - 16, 188);
    c.quadraticCurveTo(x, 200, x + 16, 188);
    c.bezierCurveTo(x + 25, 180, x + 28, 191, x + 19, 203);
    c.lineTo(x + 11, 213);
    c.closePath();
    c.fillStyle = blue;
    c.fill();
    c.strokeStyle = ink;
    c.lineWidth = 2;
    c.stroke();
    wheel(c, x, 218, a, 18, stopped);
  }

  function draw(c, s) {
    c.save();
    c.lineCap = "round";
    c.fillStyle = "#fae9cb";
    c.fillRect(0, 0, 360, 240);
    for (const x of [-23, 155, 331]) {
      rect(c, x, -5, 50, 65, 12, "#e7d3b1");
      rect(c, x + 4, -5, 42, 61, 9, "#fff3dc");
      line(c, x + 24, 0, x + 24, 55, "#e7d3b1", 3);
      line(c, x, 25, x + 50, 25, "#e7d3b1", 3);
    }
    c.fillStyle = "#faf1dd";
    c.fillRect(0, 101, 360, 140);
    line(c, 0, 101, 360, 101, "#d6bd95", 3);
    rect(c, 0, 203, 360, 38, 0, "#ead4af");
    line(c, 0, 204, 360, 204, "#c5a47b", 3);
    // Keep the marks readable at exactly tick 48 for the third decision.
    const stopped = s.t > 48;
    const f = clamp((s.t - 48) / 24, 0, 1);
    for (let i = 0; i < 2; i++) {
      const x = s.homes[i];
      oval(c, x, 193, 23, 4, "#e5d2b4");
      robot(c, x, s.angles[i], stopped);
      box(c, x, 108 + 76 * (0.35 * f + 0.65 * f * f));
    }
    glove(c, s.hand, s.angles[2], stopped);
    if (s.t === 72) {
      const x = s.homes[s.partner];
      for (const d of [-1, 1]) {
        line(c, x + d * 16, 167, x + d * 20, 161, "#b5782e", 3);
        line(c, x + d * 22, 175, x + d * 29, 172, "#b5782e", 3);
      }
    }
    c.restore();
  }
  globalThis.MotionGames ||= {};
  globalThis.MotionGames.handoff = {
    title: "Find Your Partner",
    instruction:
      "Slide to turn your wheel. Find the robot whose wheel turns with yours, then catch its box.",
    create,
    step,
    draw,
    result,
    control,
    detach,
    independentTrace: (seed) => probeTrace(source(seed)),
  };
})();
