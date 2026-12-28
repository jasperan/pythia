import assert from "node:assert/strict";
import { test } from "node:test";
import "./dom_stub.mjs";

const { duration, quoted } = await import("../../src/pythia/web/static/dom.js");

test("durations carry over to the next minute", () => {
  assert.equal(duration(59_940), "59.9 s");
  assert.equal(duration(59_960), "1 min 0 s");
  assert.equal(duration(119_700), "2 min 0 s");
  assert.equal(duration(435_000), "7 min 15 s");
});

test("long questions are cut at a word when quoted", () => {
  assert.equal(quoted("Why?"), "“Why?”");
  assert.equal(quoted("oven ".repeat(60)), `“${"oven ".repeat(24).trim()}…”`);
});
