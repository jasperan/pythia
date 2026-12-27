import assert from "node:assert/strict";
import { test } from "node:test";
import "./dom_stub.mjs";

const { parse, render } = await import("../../src/pythia/web/static/markdown.js");
const { readEvents } = await import("../../src/pythia/web/static/api.js");
const { h } = await import("../../src/pythia/web/static/dom.js");

const cite = (ids) => h("sup", ids.join("+"));
const html = (text, claims) =>
  render(parse(text), { cite, claims })
    .map((node) => node.outer)
    .join("");

test("model output never becomes markup or a script link", () => {
  const out = html('<img src=x onerror=alert(1)> [go](javascript:alert(1)) [ok](https://a.org)');
  assert.ok(!out.includes("<a href=\"javascript"));
  assert.ok(out.startsWith("<p>") && out.includes("<img src=x"), "stays as text");
  assert.match(out, /<a [^>]*href="https:\/\/a\.org"/);
});

test("text that is still streaming renders at every length", () => {
  const text = "# T\n\nA **bold** and `code` [1].\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```py\nx\n```\n1. one\n   - two [2, 3]";
  for (let n = 0; n <= text.length; n++) html(text.slice(0, n));
  const out = html(text);
  assert.match(out, /<strong>bold<\/strong>/);
  assert.match(out, /<td>1<\/td>/);
  assert.match(out, /<sup>2\+3<\/sup>/);
  assert.match(html("Fact [1][2] [3]."), /<sup>1\+2\+3<\/sup>\./);
});

test("a claim covers its own sentence and no other", () => {
  const text = "Fine. Delphi had **one** priestess [1]. Next.";
  const start = text.indexOf("Delphi");
  const end = text.indexOf(" Next");
  const out = html(text, [{ start, end, sources: [1], supported: false }]);
  const marked = [...out.matchAll(/<span class="claim doubtful"[^>]*>(.*?)<\/span>/g)].map((m) => m[1]);
  const inside = marked.join("").replace(/<[^>]+>/g, "");
  assert.ok(inside.startsWith("Delphi had"));
  assert.ok(!inside.includes("Fine") && !inside.includes("Next"));
});

test("events survive being cut anywhere, even inside a character", async () => {
  const wire = new TextEncoder().encode(
    ': ping\r\n\r\nevent: token\r\ndata: {"content": "Δελφοί"}\r\n\r\nevent: done\ndata: {"ok": 1}\n\n',
  );
  for (const size of [1, 2, 3, 7, wire.length]) {
    const chunks = (async function* () {
      for (let i = 0; i < wire.length; i += size) yield wire.slice(i, i + size);
    })();
    const events = [];
    for await (const event of readEvents(chunks)) events.push(event);
    assert.deepEqual(events, [
      { type: "token", data: { content: "Δελφοί" } },
      { type: "done", data: { ok: 1 } },
    ]);
  }
});
