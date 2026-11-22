// Invoked by packets.py with pg and addTool from the authors' JS context.
const fs = require("node:fs");
const path = require("node:path");
const { createCanvas } = require("@napi-rs/canvas");

function markOrigin(ctx, x, y, color) {
  ctx.beginPath();
  ctx.moveTo(x - 4, y);
  ctx.lineTo(x + 4, y);
  ctx.moveTo(x, y - 4);
  ctx.lineTo(x, y + 4);
  ctx.strokeStyle = "white";
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.stroke();
}

function drawRulers(ctx, left, top) {
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#82909c";
  ctx.fillStyle = "#536474";
  ctx.font = "12px Arial";
  for (let v = 0; v <= 600; v += 10) {
    const length = v % 50 === 0 ? 8 : 3;
    ctx.beginPath();
    ctx.moveTo(left + v, top - 1);
    ctx.lineTo(left + v, top - length);
    ctx.moveTo(left + v, top + 600);
    ctx.lineTo(left + v, top + 600 + length);
    ctx.moveTo(left - 1, top + v);
    ctx.lineTo(left - length, top + v);
    ctx.moveTo(left + 600, top + v);
    ctx.lineTo(left + 600 + length, top + v);
    ctx.stroke();
    if (v % 50 === 0) {
      ctx.textAlign = "center";
      ctx.fillText(String(v), left + v, top - 11);
      ctx.fillText(String(v), left + v, top + 620);
      ctx.textAlign = "right";
      ctx.fillText(String(v), left - 11, top + v + 4);
    }
  }
}

function firstShot({ scene }) {
  const board = createCanvas(600, 600);
  pg.loadFromDict(scene.world).draw(board);
  const card = createCanvas(800, 700);
  const ctx = card.getContext("2d");
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, card.width, card.height);
  ctx.fillStyle = "#18222f";
  ctx.font = "bold 21px Arial";
  ctx.fillText(scene.sucText, 35, 28);
  ctx.drawImage(board, 40, 61);
  drawRulers(ctx, 40, 61);

  ctx.fillStyle = "#18222f";
  ctx.font = "16px Arial";
  ctx.textAlign = "center";
  ctx.fillText("Available tools", 725, 80);
  for (let j = 0; j < 3; j++) {
    const x = 725;
    const y = 184 + 165 * j;
    ctx.fillStyle = "#39495a";
    ctx.font = "bold 17px Arial";
    ctx.fillText("Tool " + (j + 1), x, y - 60);
    // Polygon vertices come relative to the native, y-up placement origin.
    for (const poly of scene.tools["obj" + (j + 1)]) {
      ctx.fillStyle = "#6666ff";
      ctx.strokeStyle = "blue";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(x + poly[0][0], y - poly[0][1]);
      for (const [dx, dy] of poly.slice(1)) {
        ctx.lineTo(x + dx, y - dy);
      }
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
    markOrigin(ctx, x, y, "#202638");
  }
  ctx.fillStyle = "#39495a";
  ctx.font = "13px Arial";
  ctx.fillText("+ marks release", 725, 600);
  ctx.fillText("point on each tool", 725, 618);
  ctx.fillText("Tools to scale", 725, 644);
  return card;
}

function steering({ scene, tool, x, y }, board, card) {
  const dict = addTool(scene.world, scene.tools[tool], [x, y]);
  dict.objects.PLACED.color = "purple";
  dict.bts = 0.01;
  const world = pg.loadFromDict(dict);
  const ctx = card.getContext("2d");
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, card.width, card.height);
  ctx.fillStyle = "#1c2733";
  ctx.font = "bold 21px Arial";
  ctx.fillText(scene.sucText, 10, 26);
  ctx.fillStyle = "#672477";
  ctx.font = "15px Arial";
  ctx.fillText("Purple = released tool     + = starting release point", 10, 48);
  let step = 0;
  // Capture nominal times using the same step size as replay.DRIVER.
  for (const [i, target] of [0, 5, 15, 40].entries()) {
    while (step < target) {
      world.step(0.1);
      step++;
    }
    world.draw(board);
    const left = 10 + (i % 2) * 370;
    const top = 77 + Math.floor(i / 2) * 390;
    ctx.fillStyle = "#334353";
    ctx.font = "bold 15px Arial";
    ctx.fillText(i === 0 ? "Release" : target / 10 + " seconds", left, top - 6);
    ctx.drawImage(board, left, top, 360, 360);
    if (i === 0) {
      markOrigin(ctx, left + (x * 360) / 600, top + ((600 - y) * 360) / 600, "#301336");
    }
  }
  return card;
}

const board = createCanvas(600, 600);
const feedback = createCanvas(750, 840);
for (const item of JSON.parse(fs.readFileSync(0, "utf8"))) {
  const card = item.tool ? steering(item, board, feedback) : firstShot(item);
  fs.writeFileSync(path.join(process.argv[1], item.id + ".png"), card.toBuffer("image/png"));
}
