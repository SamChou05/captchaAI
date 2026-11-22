(() => {
  "use strict";

  const span = 132;
  const budget = 72 * 0.205 ** 2;
  const ink = "#283f46";
  const brass = "#efbb4f";
  const coral = "#d85c47";
  const cream = "#fff2d7";
  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
  const stage = (s) => Math.min(2, Math.floor(s.tick / 24));
  const progress = (s) => clamp((s.tick - stage(s) * 24) / 12, 0, 1);

  function create(seed, level = 0, variant = 0) {
    let hash = 2166136261;
    for (const c of String(seed)) hash = Math.imul(hash ^ c.charCodeAt(0), 16777619);
    const random = () => {
      hash = (Math.imul(1664525, hash) + 1013904223) >>> 0;
      return hash / 4294967296;
    };
    // Six possible sign patterns contain at least one crossing.
    const pattern = 1 + Math.floor(6 * random());
    const loads = Array.from({ length: 3 }, (_, i) => {
      const center = ((pattern >> i) & 1 ? 1 : -1) * (0.16 + 0.41 * random());
      const direction = random() < 0.5 ? -1 : 1;
      const limit = Math.min(0.96 - center * direction, (0.96 + center * direction) / 2);
      const offset = direction * limit * (0.68 + 0.32 * random());
      return { center, offset };
    });
    return { tick: 0, level, variant, loads, weight: 0, load: 0, slip: 0,
      heel: 0, energy: 0, peakHeel: 0 };
  }

  // Counterweight and incoming cargo each have total mass three.
  function step(s, x) {
    if (s.tick >= 72) return s;
    const i = stage(s);
    const handover = clamp((s.tick - i * 24 + 1) / 12, 0, 1);
    const previous = i === 0 ? 0 : s.loads[i - 1].center;
    s.load = previous + handover * (s.loads[i].center - previous);
    s.weight += clamp(2 * clamp(x, 0, 1) - 1 - s.weight, -0.085, 0.085);
    s.slip = clamp(0.88 * s.slip + 0.025 * s.heel, -0.075, 0.075);
    s.heel += 0.27 * (s.weight + s.load + s.slip - s.heel);
    s.peakHeel = Math.max(s.peakHeel, Math.abs(s.heel));
    s.energy += s.heel ** 2;
    s.tick++;
    return s;
  }

  function result(s) {
    return { success: s.tick === 72 && s.energy < budget, strain: s.energy / budget,
      rmsHeel: Math.sqrt(s.energy / Math.max(1, s.tick)), peakHeel: s.peakHeel };
  }

  function control(s) {
    return clamp((1 - s.loads[stage(s)].center - s.slip) / 2, 0, 1);
  }

  function line(c, x, y, u, v, color, width = 1) {
    c.beginPath();
    c.moveTo(x, y);
    c.lineTo(u, v);
    c.strokeStyle = color;
    c.lineWidth = width;
    c.stroke();
  }

  function disk(c, x, y, radius, color) {
    c.fillStyle = color;
    c.beginPath();
    c.arc(x, y, radius, 0, 2 * Math.PI);
    c.fill();
  }

  function poly(c, corners, color) {
    c.beginPath();
    c.moveTo(...corners[0]);
    for (const pt of corners.slice(1)) c.lineTo(...pt);
    c.closePath();
    c.fillStyle = color;
    c.fill();
  }

  function sea(c, y, t, color) {
    c.beginPath();
    c.moveTo(-8, y);
    for (let x = -8; x <= 370; x += 4) c.lineTo(x, y + 2.3 * Math.sin(x * 0.093 + t * 0.055));
    c.lineTo(370, 241);
    c.lineTo(-8, 241);
    c.closePath();
    c.fillStyle = color;
    c.fill();
  }

  function sky(c, t) {
    c.fillStyle = cream;
    c.fillRect(0, 0, 360, 240);
    disk(c, 312, 42, 21, "#f6cf84");
    for (const [x, y, w] of [[22, 66, 58], [281, 51, 55], [266, 57, 35], [46, 60, 19]]) {
      line(c, x, y, x + w, y, "#fffbeb", 4);
    }
    for (const [x, y] of [[277, 28], [263, 37]]) {
      line(c, x - 4, y - 2, x, y, "#84776a", 1.4);
      line(c, x, y, x + 4, y - 3, "#84776a", 1.4);
    }
    poly(c, [[0, 158], [25, 145], [41, 150], [60, 146], [81, 158]], "#a1b7ab");
    poly(c, [[15, 149], [18, 112], [24, 112], [28, 149]], "#d69e81");
    line(c, 18, 127, 24, 127, cream, 5);
    poly(c, [[14, 112], [21, 106], [28, 112]], "#ab7463");
    sea(c, 158, t, "#a4d3c8");
    sea(c, 179, -t, "#86bfb7");
  }

  function stack(c, x, count, y, hanging) {
    const top = y - count * 17;
    if (hanging) {
      line(c, x, -250, x, top - 9, "#88765e", 1.5);
      line(c, x, top - 9, x - 11, top, ink);
      line(c, x, top - 9, x + 11, top, ink);
    }
    for (let j = 0; j < count; j++) {
      const h = y - (j + 1) * 17;
      c.fillStyle = "#774333";
      c.fillRect(x - 13, h, 26, 17);
      c.fillStyle = "#dc865b";
      c.fillRect(x - 11, h + 1, 22, 14);
      for (const dy of [5, 10]) line(c, x - 10, h + dy, x + 10, h + dy, "#b46548");
      line(c, x - 9, h + 13, x + 9, h + 3, "#f7bb83", 3);
    }
  }

  function draw(c, s) {
    c.save();
    c.lineCap = "round";
    sky(c, s.tick);
    c.save();
    c.translate(180, 142);
    c.rotate(clamp(s.heel * 0.56, -0.32, 0.32));
    poly(c, [[-156, -4], [156, -4], [139, 34], [114, 49], [-116, 49], [-141, 34]], ink);
    poly(c, [[-143, 30], [140, 30], [131, 39], [-132, 39]], coral);
    line(c, -154, -3, 154, -3, "#927458", 5);
    line(c, -153, 1, 153, 1, cream, 2);
    for (let x = -132; x <= 132; x += 22) line(c, x, 12, x, 20, "#719493");
    line(c, -span, 16, span, 16, "#b6cebf", 2);
    line(c, 0, 5, 0, 27, "#e6dcc1", 2);
    const bx = s.weight * span;
    poly(c, [[bx - 9, 6], [bx + 9, 6], [bx + 16, 25], [bx - 16, 25]], brass);
    line(c, bx - 5, 9, bx + 5, 9, "#fff1a3", 2);
    for (const dx of [-3, 0, 3]) line(c, bx + dx, 15, bx + dx, 20, "#855630", 1.5);
    const { center, offset } = s.loads[stage(s)];
    const mid = (center + s.slip) * span;
    const p = progress(s);
    const y = -6 - 43 * (1 - p);
    if (s.level) {
      stack(c, mid + offset * span, 2, y, p < 1);
      stack(c, mid - 2 * offset * span, 1, y, p < 1);
    } else stack(c, mid, 3, y, p < 1);
    if (s.variant) {
      // Crew pennant points at the cargo centroid, never at the ideal player action.
      const flagY = y - 56;
      poly(c, [[mid - 9, flagY - 12], [mid + 9, flagY - 12], [mid, flagY + 1]], ink);
      poly(c, [[mid - 6, flagY - 10], [mid + 6, flagY - 10], [mid, flagY - 2]], "#31c4b4");
    }
    c.restore();
    sea(c, 194, s.tick, "#5ba9ad");
    sea(c, 213, -s.tick, "#498f9c");
    for (let k = 0; k < 16; k++) {
      const x = (k * 83 + s.tick * 0.28) % 370 - 10;
      const y = 201 + (k * 13) % 34;
      line(c, x, y, x + 7 + k % 9, y, "#aad9cc", 1.7);
    }
    c.fillStyle = ink;
    c.font = 'bold 10px "DM Sans", sans-serif';
    c.textAlign = "left";
    c.textBaseline = "alphabetic";
    c.fillText("STRAIN", 12, 18);
    const ratio = Math.min(1, s.energy / budget);
    line(c, 13, 28, 65, 28, "#d6cbb4", 6);
    if (ratio > 0) line(c, 13, 28, 13 + 52 * ratio, 28, ratio < 0.75 ? "#408785" : coral, 6);
    c.restore();
  }

  globalThis.MotionGames ||= {};
  globalThis.MotionGames.ferry = { title: "Steady the Ferry",
    instruction: "Slide the gold weight opposite the crates. Keep the strain gauge from filling.",
    create, step, draw, result, control };
})();
