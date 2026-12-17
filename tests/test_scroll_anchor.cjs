const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const appSource = fs.readFileSync(path.join(__dirname, "..", "web", "app.js"), "utf8");
const helperStart = appSource.indexOf("function captureWorkScrollAnchor()");
const helperEnd = appSource.indexOf("\nfunction rememberExport(", helperStart);
assert.notEqual(helperStart, -1, "scroll-anchor capture helper must exist");
assert.notEqual(helperEnd, -1, "scroll-anchor helper block must have a clear boundary");

function card(id, top, width = 200, height = 100) {
  return {
    dataset: { scrollAnchor: id },
    getBoundingClientRect: () => ({ top, bottom: top + height, width, height }),
  };
}

function makeHarness({ screen = "artworks", artworks = [], exports = [], scrollY = 640 } = {}) {
  const lists = {
    "artwork-grid": { querySelectorAll: () => artworks },
    "export-grid": { querySelectorAll: () => exports },
  };
  const frames = [];
  const scrollCalls = [];
  const context = {
    state: { selectedScreen: screen },
    $(id) {
      return lists[id];
    },
    window: {
      innerHeight: 800,
      scrollY,
      scrollBy(x, y) {
        scrollCalls.push(["by", x, y]);
      },
      scrollTo(x, y) {
        scrollCalls.push(["to", x, y]);
      },
    },
    requestAnimationFrame(callback) {
      frames.push(callback);
    },
  };
  vm.runInNewContext(appSource.slice(helperStart, helperEnd), context);
  return { ...context, frames, scrollCalls, lists };
}

test("captures visible cards from the active list only", () => {
  const harness = makeHarness({
    artworks: [card("visible-work", 120), card("no-layout", 0, 0, 0), card("below-view", 900)],
    exports: [card("hidden-export", 0)],
  });

  const anchor = harness.captureWorkScrollAnchor();

  assert.equal(anchor.screen, "artworks");
  assert.deepEqual([...anchor.candidates].map((item) => item.id), ["visible-work"]);
});

test("restores to the next surviving visible card when the anchor was exported", () => {
  const neighbor = card("neighbor", 330);
  const harness = makeHarness({
    artworks: [card("exported-work", 100), card("neighbor", 450)],
    exports: [card("hidden-export", 0)],
  });
  const anchor = harness.captureWorkScrollAnchor();
  harness.lists["artwork-grid"].querySelectorAll = () => [neighbor];

  harness.restoreWorkScrollAnchor(anchor);
  harness.frames[0]();

  assert.deepEqual(harness.scrollCalls, [["by", 0, -120]]);
});

test("does not restore after navigation changes and falls back to the saved offset", () => {
  const harness = makeHarness({ artworks: [], exports: [card("export-card", 0, 0, 0)], scrollY: 640 });
  const anchor = harness.captureWorkScrollAnchor();
  assert.equal(anchor.candidates.length, 0);
  harness.state.selectedScreen = "exports";
  harness.restoreWorkScrollAnchor(anchor);
  assert.equal(harness.frames.length, 0);

  const fallback = harness.captureWorkScrollAnchor();
  harness.restoreWorkScrollAnchor(fallback);
  harness.frames[0]();
  assert.deepEqual(harness.scrollCalls, [["to", 0, 640]]);
});
