(() => {
  "use strict";

  const LOCK = 48;
  const END = 72;
  const TOLERANCE = 20 / 360;
  const ink = "#443944";
  const gold = "#efb64f";
  const coral = "#e67c6a";
  const blue = "#486780";
  const mint = "#9cbdad";
  const clamp = (v, a, b) => Math.max(a, Math.min(v, b));
  const approach = (v, t, d) => v + clamp(t - v, -d, d);

  function create(seed, level, variant) {
    let hash = 2166136261;
    for (const char of String(seed)) {
      hash = Math.imul(hash ^ char.charCodeAt(0), 16777619);
    }
    // These ranges keep the two readers' successful signal intervals
    // disjoint on five-dock boards, with identical final destinations.
    const left = 0.22 + ((hash >>> 1) % 7) / 100;
    const right = 0.72 + ((hash >>> 8) % 7) / 100;
    return {
      tick: 0,
      gain: Number(variant) === 1 ? 3 : 1,
      docks: Number(level) === 1 ? [0.08, left, 0.5, right, 0.92] : [left, right],
      target: hash & 1 ? left : right,
      parcel: 0.5,
      read: 0.5,
      dock: 0.5,
      receiver: 0.5,
      signal: 0.5,
      firstRead: -1,
      changes: 0,
      trail: [],
    };
  }

  function forecast(s) {
    if (Math.abs(s.read - 0.5) < 0.008) return 0.5;
    const prediction = 0.5 + s.gain * (s.read - 0.5);
    return s.docks.reduce((a, b) => (Math.abs(prediction - a) <= Math.abs(prediction - b) ? a : b));
  }

  function step(s, x) {
    if (s.tick >= END) return s;
    const desired = Number.isFinite(x) ? clamp(x, 0.07, 0.93) : s.parcel;
    s.parcel = approach(s.parcel, desired, 0.021);
    if (s.tick < LOCK) {
      s.read += (s.parcel - s.read) / 10;
      const next = forecast(s);
      if (s.dock !== next) s.changes++;
      s.dock = next;
      if (next === s.target && s.firstRead < 0) s.firstRead = s.tick + 1;
      s.signal = s.parcel;
    }
    s.receiver = approach(s.receiver, s.dock, 0.022);
    s.tick++;
    if (s.tick % 3 === 0) s.trail.push([s.parcel, s.tick]);
    return s;
  }

  function result(s) {
    const receiverCorrect = s.dock === s.target;
    const catchError = Math.abs(s.parcel - s.receiver);
    const landingError = Math.abs(s.parcel - s.target);
    const caught = catchError <= TOLERANCE;
    return {
      success: s.tick >= END && receiverCorrect && caught && landingError <= TOLERANCE,
      receiverCorrect,
      caught,
      catchError,
      landingError,
      targetX: s.target,
      signalX: s.signal,
      readX: s.read,
      chosenDockX: s.dock,
      firstCorrectTick: s.firstRead,
      receiverChanges: s.changes,
    };
  }

  function control(s) {
    return s.tick < LOCK ? 0.5 + (s.target - 0.5) / s.gain : s.target;
  }

  function oval(c, x, y, rx, ry, color, stroke) {
    c.beginPath();
    c.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
    paint(c, color, stroke);
  }

  function paint(c, fill, stroke) {
    if (fill) {
      c.fillStyle = fill;
      c.fill();
    }
    if (stroke) {
      c.strokeStyle = stroke;
      c.stroke();
    }
  }

  function poly(c, points, fill, stroke) {
    c.beginPath();
    c.moveTo(...points[0]);
    for (const p of points.slice(1)) c.lineTo(...p);
    if (fill) c.closePath();
    paint(c, fill, stroke);
  }

  function star(c, x, y, size) {
    const points = [];
    for (let i = 0; i < 10; i++) {
      const a = (i * Math.PI) / 5 - Math.PI / 2;
      const r = size * (i % 2 ? 0.52 : 1);
      points.push([x + Math.cos(a) * r, y + Math.sin(a) * r]);
    }
    poly(c, points, gold, ink);
  }

  function cloud(c, x, y, scale) {
    c.save();
    c.translate(x, y);
    c.scale(scale, scale);
    c.beginPath();
    c.moveTo(-30, 3);
    c.bezierCurveTo(-34, -7, -23, -12, -16, -8);
    c.bezierCurveTo(-12, -27, 12, -24, 16, -7);
    c.bezierCurveTo(27, -13, 38, -4, 35, 3);
    c.closePath();
    paint(c, "#fff9e9", "#dbcab1");
    c.restore();
  }

  function postie(c, x, moving, tick) {
    c.save();
    c.translate(x, 190);
    const bob = moving ? Math.sin(tick * 0.8) : 0;
    oval(c, 0, 19, 21, 2.3, "#8fae99");
    // Ringed tail, little boots, and parcel carrier's uniform.
    c.save();
    c.translate(-14, 9);
    c.rotate(0.42);
    oval(c, -4, 0, 11, 5.5, "#aea6a5", ink);
    poly(
      c,
      [
        [-10, -4],
        [-7, -5],
        [-7, 5],
        [-10, 4],
      ],
      ink,
    );
    poly(
      c,
      [
        [-3, -5],
        [0, -4],
        [0, 4],
        [-3, 5],
      ],
      ink,
    );
    c.restore();
    oval(c, -6, 16 + bob, 4.5, 2.5, ink);
    oval(c, 6, 16 - bob, 4.5, 2.5, ink);
    oval(c, 0, 7, 10, 9, blue, ink);
    poly(
      c,
      [
        [-8, 1],
        [-17, 2],
        [-13, 6],
        [-7, 5],
      ],
      coral,
      ink,
    );
    for (const side of [-1, 1]) {
      poly(
        c,
        [
          [side * 5, -11],
          [side * 13, -18],
          [side * 12, -5],
        ],
        "#988c90",
        ink,
      );
      poly(
        c,
        [
          [side * 9, 7],
          [side * 18, -14],
          [side * 15, -17],
          [side * 6, 1],
        ],
        blue,
        ink,
      );
    }
    oval(c, 0, -5, 13, 10, "#ccc6bc", ink);
    for (const side of [-1, 1]) {
      oval(c, side * 6, -6, 5.2, 3.7, ink);
      oval(c, side * 5, -7, 1.15, 1.2, "#fff9e9");
    }
    oval(c, 0, -1, 5, 3.3, "#fff5db");
    oval(c, 0, -3, 2, 1.45, ink);
    poly(
      c,
      [
        [-9, 3],
        [8, 3],
        [7, 6],
        [-8, 6],
      ],
      coral,
      ink,
    );
    oval(c, 2, 11, 1.5, 1.5, gold);
    // A wide wicker basket matched to the collision width.
    poly(
      c,
      [
        [-20, -29],
        [20, -29],
        [15, -17],
        [-15, -17],
      ],
      "#d69861",
      ink,
    );
    c.lineWidth = 1;
    for (let i = -12; i <= 12; i += 6)
      poly(
        c,
        [
          [i, -26],
          [i + 2, -19],
        ],
        null,
        "#905f49",
      );
    poly(
      c,
      [
        [-16, -22],
        [16, -22],
      ],
      null,
      "#f3d39a",
    );
    c.lineWidth = 1.7;
    oval(c, 0, -29, 20, 3.1, "#77574a", ink);
    c.restore();
  }

  function parcel(c, x, y) {
    c.save();
    c.translate(x, y);
    poly(
      c,
      [
        [-20, -21],
        [-6, -6],
        [0, -21],
        [6, -6],
        [20, -21],
      ],
      null,
      ink,
    );
    c.beginPath();
    c.moveTo(-20, -21);
    c.bezierCurveTo(-16, -43, 16, -43, 20, -21);
    c.quadraticCurveTo(15, -24, 8, -20);
    c.quadraticCurveTo(0, -24, -8, -20);
    c.quadraticCurveTo(-15, -24, -20, -21);
    paint(c, coral, ink);
    c.beginPath();
    c.moveTo(-7, -21);
    c.quadraticCurveTo(0, -52, 7, -21);
    c.quadraticCurveTo(0, -23, -7, -21);
    paint(c, "#ffe5c5", ink);
    poly(
      c,
      [
        [-9, -7],
        [9, -7],
        [9, 6],
        [-9, 6],
      ],
      "#eeb66c",
      ink,
    );
    c.fillStyle = "#fff1c8";
    c.fillRect(-2, -6, 4, 11);
    poly(
      c,
      [
        [4, -3],
        [6, -3],
      ],
      null,
      ink,
    );
    c.restore();
  }

  function draw(c, s) {
    c.save();
    c.lineCap = "round";
    c.lineJoin = "round";
    c.lineWidth = 1.6;
    c.fillStyle = "#faf0d8";
    c.fillRect(0, 0, 360, 240);
    cloud(c, 46, 73, 0.72);
    cloud(c, 284, 58, 0.86);
    cloud(c, 336, 115, 0.54);
    c.beginPath();
    c.moveTo(0, 165);
    c.bezierCurveTo(74, 125, 112, 178, 176, 158);
    c.bezierCurveTo(261, 108, 308, 176, 360, 141);
    c.lineTo(360, 240);
    c.lineTo(0, 240);
    paint(c, "#dae4c8");
    c.beginPath();
    c.moveTo(0, 175);
    c.bezierCurveTo(80, 193, 119, 146, 205, 169);
    c.bezierCurveTo(264, 190, 309, 162, 360, 172);
    c.lineTo(360, 240);
    c.lineTo(0, 240);
    paint(c, "#bed3b6");
    for (const x of [12, 47, 105, 149, 236, 272, 315, 344]) {
      const y = 184 + (x % 11);
      poly(
        c,
        [
          [x - 3, y - 3],
          [x, y],
          [x + 2, y - 5],
        ],
        null,
        "#91b59e",
      );
    }
    const reading = s.tick < LOCK;
    const done = s.tick === END;
    c.font = 'bold 14px "DM Sans", sans-serif';
    c.textBaseline = "middle";
    c.fillStyle = ink;
    c.textAlign = "left";
    const cue = reading ? "Guide the postie to the star" : "Land in the basket";
    if (!done) c.fillText(cue, 12, 13);
    c.textAlign = "right";
    let status = reading ? "SIGNAL" : "LAND";
    if (done) status = result(s).success ? "DELIVERED" : "MISSED";
    c.fillText(status, 348, 13);
    poly(
      c,
      [
        [258, 24],
        [348, 24],
      ],
      null,
      "#d6c9b1",
    );
    const progress = reading ? s.tick / LOCK : (s.tick - LOCK) / (END - LOCK);
    poly(
      c,
      [
        [258, 24],
        [258 + 90 * progress, 24],
      ],
      null,
      reading ? blue : "#bc6154",
    );
    const target = s.target * 360;
    c.setLineDash([2, 6]);
    poly(
      c,
      [
        [target, 57],
        [target, 209],
      ],
      null,
      "#b89354",
    );
    c.setLineDash([]);
    for (const pad of s.docks) {
      const x = pad * 360;
      poly(
        c,
        [
          [x - 18, 216],
          [x + 18, 216],
          [x + 16, 231],
          [x - 16, 231],
        ],
        pad === s.target ? "#fff0be" : mint,
        ink,
      );
      if (pad === s.target) star(c, x, 223, 7.8);
      else oval(c, x, 223, 2, 2, "#648777");
    }
    const height = (t) => 66 + (90 * t) / END;
    for (const [x, t] of s.trail) oval(c, x * 360, height(t), 1.3, 1.3, "#ccad96");
    postie(c, 360 * s.receiver, Math.abs(s.receiver - s.dock) > 0.001, s.tick);
    parcel(c, 360 * s.parcel, height(s.tick));
    c.restore();
  }

  globalThis.MotionGames ||= {};
  globalThis.MotionGames.signal = {
    title: "Send a Signal",
    instruction:
      "Steer the parcel to guide the postie to the star. If they overshoot, ease toward the center. At LAND, steer into their basket.",
    create,
    step,
    draw,
    result,
    control,
  };
})();
