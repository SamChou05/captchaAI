/* Catch the Handoff. Simulation is entirely in logical pixels and fixed ticks. */
(() => {
  "use strict";
  const bays = [44, 112, 180, 248, 316];
  const release = 54;
  const deadline = 72;
  const railY = 191;
  const speed = 3.6;
  const radius = 18;
  const ink = "#263b40";
  const cream = "#fff2d6";
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const mix = (a, b, t) => a + (b - a) * t;

  function ease(t, from, to) {
    const x = clamp((t - from) / (to - from), 0, 1);
    return x * x * (3 - 2 * x);
  }

  function generator(seed) {
    let word = 2166136261;
    for (const char of String(seed)) {
      word = Math.imul(word ^ char.charCodeAt(0), 16777619);
    }
    return () => {
      word = (word + 0x9e3779b9) | 0;
      let x = Math.imul(word ^ (word >>> 16), 0x21f0aaad);
      x = Math.imul(x ^ (x >>> 15), 0x735a2d97);
      return ((x ^ (x >>> 15)) >>> 0) / 4294967296;
    };
  }

  function create(seed, level, variant) {
    const random = generator(seed);
    const bay = Math.floor(random() * 5);
    const neighbor = (bay + 1 + Math.floor(random() * 4)) % 5;
    const nominal = bays[bay] + random() * 10 - 5;
    const body = 148 + 64 * random();
    return {
      t: 0, hand: 180, body, bay, nominal, aim: nominal,
      level: Number(level) === 1, variant: Number(variant) === 1,
      glance: bays[neighbor], side: random() < 0.5 ? -1 : 1,
      hand24: 180, hand48: 180, handRelease: 180, travel: 0
    };
  }

  function step(s, x) {
    if (s.t >= deadline) return s;
    const target = Number.isFinite(x) ? clamp(x * 360, 22, 338) : s.hand;
    const delta = clamp(target - s.hand, -speed, speed);
    s.hand += delta;
    s.travel += Math.abs(delta);
    s.t += 1;
    if (s.t >= 15 && s.t <= release) {
      const adjusted = s.nominal + clamp(0.26 * (s.hand - s.nominal), -16, 16);
      s.aim = mix(s.aim, adjusted, 0.12);
    }
    if (s.t === 24) s.hand24 = s.hand;
    if (s.t === 48) s.hand48 = s.hand;
    if (s.t === release) s.handRelease = s.hand;
    return s;
  }

  function pose(s) {
    const prep = Math.min(release, s.t);
    const lean = clamp((s.aim - s.body) / 125, -1, 1);
    const push = ease(prep, 10, release);
    const wind = Math.sin(Math.PI * ease(prep, 0, 22));
    const pivotX = s.body + 6 * lean * push;
    const pivotY = 76 + 3 * wind;
    // The last part of the push shows the true direction through the pivot and box.
    const reach = 0.21 + 0.21 * push;
    const heldX = pivotX + (s.aim - pivotX) * reach * ease(prep, 7, 29) - 9 * lean * wind;
    const heldY = mix(pivotY, railY, reach);
    const recoil = ease(s.t, release, 68);
    const flight = clamp((s.t - release) / (deadline - release), 0, 1);
    return {
      pivotX, pivotY,
      gripX: mix(heldX, pivotX + 9 * lean, recoil),
      gripY: mix(heldY, 99, recoil),
      boxX: mix(heldX, s.aim, flight),
      boxY: mix(heldY, railY, 0.36 * flight + 0.64 * flight * flight),
      tilt: lean * (-0.10 * push + 0.28 * Math.sin(flight * Math.PI))
    };
  }

  function result(s) {
    const error = Math.abs(s.hand - s.aim);
    return {
      success: s.t >= deadline && error <= radius, error,
      read24: Math.abs(s.hand24 - s.nominal),
      read48: Math.abs(s.hand48 - s.nominal),
      releaseError: Math.abs(s.handRelease - s.aim),
      adjustment: s.aim - s.nominal, nominal: s.nominal,
      landing: s.aim, hand: s.hand, travel: s.travel, bay: s.bay
    };
  }

  // Privileged control for reachability checks.
  function control(s) {
    return (s.t < release ? s.nominal : s.aim) / 360;
  }

  function rect(c, x, y, w, h, r, fill, border) {
    c.beginPath();
    c.roundRect(x, y, w, h, r);
    c.fillStyle = fill;
    c.fill();
    if (border) {
      c.strokeStyle = border;
      c.lineWidth = 2;
      c.stroke();
    }
  }

  function oval(c, x, y, rx, ry, fill) {
    c.beginPath();
    c.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
    c.fillStyle = fill;
    c.fill();
  }

  function line(c, points, color, width) {
    c.beginPath();
    c.moveTo(points[0], points[1]);
    for (let j = 2; j < points.length; j += 2) c.lineTo(points[j], points[j + 1]);
    c.strokeStyle = color;
    c.lineWidth = width;
    c.stroke();
  }

  function background(c) {
    c.fillStyle = "#f9e9ca";
    c.fillRect(0, 0, 360, 240);
    // Softly printed warehouse windows and stacked mail at the sides.
    for (const x of [-23, 288]) {
      rect(c, x, -7, 95, 69, 12, "#eddbbb");
      rect(c, x + 4, -7, 87, 65, 9, "#fff4dc");
      line(c, [x + 44, 0, x + 44, 59], "#eddbbb", 3);
      line(c, [x + 3, 25, x + 92, 25], "#eddbbb", 3);
    }
    for (const [x,y,w,h] of [[-12,70,49,25],[8,51,25,19],[38,77,22,18],[316,65,50,30],[337,43,28,22]]) {
      rect(c, x, y, w, h, 2, "#e4c99d");
      rect(c, x + w * 0.46, y, 4, h * 0.55, 0, "#f3dfbd");
    }
    c.fillStyle = "#f9efd9";
    c.fillRect(0, 95, 360, 146);
    line(c, [0, 95, 360, 95], "#ceae7f", 3);
    for (const x of [10,78,146,214,282,350]) {
      line(c, [180 + 0.60 * (x-180), 99, x, 205], "#eee0c8", 1);
    }
    c.fillStyle = "#ecd3aa";
    c.fillRect(0, 212, 360, 30);
    line(c, [0, 214, 360, 214], "#c59f71", 4);
    for (const x of bays) {
      oval(c, x, 202, 21, 4, "#decaa9");
      line(c, [x-6, 222, x+6, 222], "#c5a578", 2);
    }
  }

  function robot(c, s, p) {
    const looking = mix(s.variant ? s.glance : s.nominal, s.aim, ease(s.t, 28, 46));
    const gaze = clamp((looking - s.body) / 105, -1, 1);
    const x = p.pivotX;
    oval(c, s.body, 104, 40, 5, "#ddcfb5");
    rect(c, s.body - 25, 91, 50, 12, 6, ink);
    for (let dx=-17; dx<=17; dx+=11) oval(c,s.body+dx,97,3,3,"#82938b");

    const sort = s.level ? Math.sin(Math.PI * ease(s.t, 8, 51)) : 0;
    const dir = s.side;
    const fx = x + dir * (31 + 29 * sort);
    const fy = 91 + 15 * sort;
    const path = [x + dir*16,72,x + dir*38,75,fx,fy];
    line(c,path,ink,10);
    line(c,path,"#81afa2",6);
    line(c,[fx-4,fy+5,fx-4,fy,fx+4,fy,fx+4,fy+5],ink,3.5);

    rect(c, x-23, 61, 46, 35, 11, "#54ad9c", ink);
    rect(c, x-18, 84, 36, 8, 3, "#3c897e");
    c.save();
    c.translate(x+gaze*2.5,42);
    c.rotate(gaze*0.075);
    line(c, [0,-17,3,-29], ink,3);
    oval(c,3,-31,5,5,ink);
    oval(c,3,-31,3.3,3.3,"#ffc654");
    rect(c,-39,-8,78,20,6,"#468d82",ink);
    rect(c,-34,-21,68,46,16,"#7ccdb0",ink);
    line(c,[-22,-16,-6,-16],"#b4eed2",2);
    rect(c,-28,-13,56,29,11,ink);
    for (const dx of [-10,10]) {
      oval(c,dx + gaze*8,-1,3.1,5.0,"#b8ffe1");
    }
    const mx=gaze*6;
    line(c,[mx-3,7,mx,8,mx+3,7],"#abe8cb",1.5);
    for (const dx of [-20,20]) oval(c,dx,7,3,1.5,"#f99872");
    c.restore();
    const arm=[p.pivotX,p.pivotY,p.gripX,p.gripY];
    line(c,arm,ink,13);
    line(c,arm,"#add1bd",8);
    const cuff=[mix(p.pivotX,p.gripX,.64),mix(p.pivotY,p.gripY,.64),p.gripX,p.gripY];
    line(c,cuff,"#3c897e",9);
    oval(c,p.pivotX,p.pivotY,8,8,ink);
    oval(c,p.pivotX,p.pivotY,5,5,"#f3bd60");
    oval(c,p.gripX,p.gripY,9,7,ink);
  }

  function parcel(c,p) {
    c.save();
    c.translate(p.boxX,p.boxY);
    c.rotate(p.tilt);
    rect(c,-14,-11,28,23,3,"#e87c34",ink);
    rect(c,-13,-10,26,6,2,"#ffb353");
    rect(c,-4,-10,6,21,0,"#ffde8e");
    rect(c,4,1,7,6,1,cream);
    line(c,[5,4,9,4],ink,1);
    c.restore();
  }

  function glove(c,x,closed) {
    c.save();
    c.translate(x,207);
    rect(c,-10,12,20,27,3,"#3c67b4",ink);
    // Cupped palm and outstretched thumb below the parcel.
    c.beginPath();
    c.moveTo(-11,12);
    c.bezierCurveTo(-13,6,-22,4,-23,-5);
    c.bezierCurveTo(-25,-13,-18,-14,-16,-9);
    c.quadraticCurveTo(-10,-4,0,-5);
    c.quadraticCurveTo(13,-5,15,closed ? -14 : -10);
    c.bezierCurveTo(21,-16,25,-11,22,-5);
    c.quadraticCurveTo(21,4,11,11);
    c.closePath();
    c.fillStyle="#5785e0"; c.fill();
    c.strokeStyle=ink; c.lineWidth=2.2; c.stroke();
    line(c,[-17,-6,-11,-1,-6,0],"#9bbdf8",2);
    line(c,[9,3,15,0],"#355b9e",1.5);
    rect(c,-13,10,26,8,3,"#7ca4ef",ink);
    c.restore();
  }

  function draw(c,s) {
    c.save();
    c.lineCap="round";
    c.lineJoin="round";
    background(c);
    const p=pose(s);
    robot(c,s,p);
    if (s.t>release) oval(c,p.boxX,p.boxY+16,11,3,"rgba(92,61,24,.15)");
    parcel(c,p);
    const caught=result(s).success;
    glove(c,s.hand,caught);
    if (caught) {
      for (const side of [-1,1]) {
        line(c,[s.aim+side*19,181,s.aim+side*24,177],"#d68d26",3);
        line(c,[s.aim+side*14,173,s.aim+side*16,169],"#d68d26",3);
      }
    }
    c.restore();
  }

  globalThis.MotionGames ||= {};
  globalThis.MotionGames.handoff = {
    title:"Catch the Handoff",
    instruction:"Slide the blue glove under the orange parcel before it lands.",
    create, step, draw, result, control
  };
})();
