const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const html = fs.readFileSync("site/index.html", "utf8");
const app = fs.readFileSync("site/assets/app.js", "utf8");
const ids = [...html.matchAll(/id="([^"]+)"/g)].map((match) => match[1]);
const values = {
  users: "24",
  receivers: "2",
  spread: "63",
  bandwidth: "20",
  frequency: "2.4",
  txPower: "-5",
  nearFar: "18",
  noiseFigure: "7",
  pathLoss: "2.4",
  shadowing: "4",
  taps: "3",
  maxDelay: "2",
  fading: "rayleigh",
  channelError: "2",
  seed: "20261207",
  targetKbps: "96"
};

const drawingContext = {
  clearRect() {}, fillRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
  stroke() {}, strokeRect() {}, arc() {}, fill() {}, fillText() {}
};

class FakeElement {
  constructor(id) {
    this.id = id;
    this.value = values[id] ?? "";
    this.textContent = "";
    this.innerHTML = "";
    this.className = "";
    this.disabled = false;
    this.listeners = {};
    this.width = id === "venueMap" ? 800 : undefined;
    this.height = id === "venueMap" ? 440 : undefined;
  }
  addEventListener(name, callback) { this.listeners[name] = callback; }
  getContext() { return drawingContext; }
  click() {}
}

const elements = new Map(ids.map((id) => [id, new FakeElement(id)]));
let readyCallback = null;
global.document = {
  getElementById(id) {
    const element = elements.get(id);
    assert.ok(element, "Missing page element: " + id);
    return element;
  },
  addEventListener(name, callback) {
    if (name === "DOMContentLoaded") readyCallback = callback;
  }
};
global.window = {
  setTimeout(callback) { callback(); return 1; }
};

vm.runInThisContext(app, { filename: "site/assets/app.js" });
assert.equal(typeof readyCallback, "function", "DOMContentLoaded handler was not registered");
readyCallback();

assert.match(elements.get("aggregateBer").textContent, /^\d+\.\d{3}%$/);
assert.match(elements.get("medianSinr").textContent, /^-?\d+\.\d dB$/);
assert.match(elements.get("runSummary").textContent, /^24 users/);
assert.match(elements.get("berDistribution").innerHTML, /distribution-row/);
assert.match(elements.get("rateBudget").innerHTML, /kbit\/s per user/);
assert.match(elements.get("weakUsers").innerHTML, /MIC 0/);
assert.equal(elements.get("exportCsv").disabled, false);

console.log("Browser simulation smoke test passed.");
