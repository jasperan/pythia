// Memory: everything stored, drawn by meaning.

import { get, remove } from "../api.js";
import { checkHealth } from "../app.js";
import { askLink } from "../composer.js";
import { ago, button, count, duration, h, put, s } from "../dom.js";
import { distinct, questionRow } from "./home.js";

const WIDTH = 1000;
const HEIGHT = 520;
const PAD = 36;

export function memoryView(page) {
  document.title = "Memory · Pythia";
  const summary = h("p", { class: "lede" });
  const map = h("div", { class: "map" });
  const recent = h("div");
  page.classList.add("memory-page");
  page.append(h("h1", "Memory"), summary, map, recent);

  const failed = (error) =>
    page.append(h("p", { class: "problem", role: "alert" }, error.message));

  Promise.all([get("/stats"), get("/history?limit=200")])
    .then(([stats, history]) => {
      put(summary, describe(stats));
      if (!stats.answers && !stats.findings) return;
      const asked = distinct(history.filter((r) => !r.query.startsWith("[research] "))).slice(0, 30);
      if (asked.length) {
        recent.append(h("section", h("h2", "Asked"), h("ul", { class: "rows" }, asked.map(questionRow))));
      }
      if (stats.answers) recent.append(h("div", { class: "actions" }, forget));

      // Laying the map out takes a second or two, and nothing else here waits for it.
      map.append(h("div", { class: "map-pending" }, "Drawing the map"));
      return get("/memory/map").then((layout) => map.replaceChildren(draw(layout)));
    })
    .catch(failed);

  const forget = button("Forget all answers", {
    icon: "forget",
    onclick: async () => {
      if (!confirm("Forget every stored answer? Research is kept.")) return;
      try {
        await remove("/cache");
      } catch (error) {
        return failed(error);
      }
      checkHealth();
      page.replaceChildren();
      memoryView(page);
    },
  });
}

function describe(stats) {
  if (!stats.answers && !stats.findings) {
    return [
      "Nothing remembered yet. Answers are kept and reused when the same question comes up again, in any wording. Research findings are recalled by later research.",
    ];
  }
  const kept = [
    stats.answers && [h("span", { class: "memory" }, count(stats.answers, "answer")), " to reuse"],
    stats.findings && [h("span", { class: "web" }, count(stats.findings, "research finding")), " to build on"],
  ].filter(Boolean);
  return [
    ...kept.flatMap((part, i) => (i ? [" and ", ...part] : part)),
    ". ",
    stats.cache_hits
      ? `${stats.cache_hits} of ${count(stats.total_searches, "question")} came from memory, typically in ${duration(stats.median_hit_ms)} instead of ${duration(stats.median_miss_ms)}.`
      : "",
  ];
}

function draw({ points, links }) {
  const x = (p) => PAD + p.x * (WIDTH - 2 * PAD);
  const y = (p) => PAD + p.y * (HEIGHT - 2 * PAD);
  const label = h("p", { class: "map-label", "aria-hidden": "true" });
  const caption = (p) => {
    put(
      label,
      h("span", { class: p ? (p.kind === "answer" ? "dot memory" : "dot web") : "dot" }),
      p
        ? `${p.label} · ${p.kind === "answer" ? "answer" : "research finding"}, ${ago(p.created_at)}`
        : matchMedia("(hover: hover)").matches
          ? "Close together means close in meaning. Point at a dot to read it, press it to open it."
          : "Close together means close in meaning. Tap a dot to open it.",
    );
  };
  caption(null);
  const lines = links.map(([a, b]) =>
    s("line", { x1: x(points[a]), y1: y(points[a]), x2: x(points[b]), y2: y(points[b]), "data-ends": `${a} ${b}` }),
  );
  const dots = points.map((p, i) =>
    s(
      "a",
      {
        href: p.kind === "answer" ? askLink(p.label) : `#/research/${p.slug}`,
        "aria-label": p.label,
        class: p.kind,
      },
      s("circle", { cx: x(p), cy: y(p), r: 14, class: "target" }),
      s("circle", { cx: x(p), cy: y(p), r: p.kind === "answer" ? 5 : 4 }),
      {
        onpointerenter: () => focus(i),
        onfocus: () => focus(i),
        onpointerleave: () => focus(null),
        onblur: () => focus(null),
      },
    ),
  );
  const focus = (i) => {
    caption(points[i]);
    lines.forEach((line, n) => line.classList.toggle("lit", links[n].includes(i)));
  };
  const names = placeNames(points.map((p) => ({ x: x(p), y: y(p), text: shorten(p.label) })));
  return h(
    "figure",
    s(
      "svg",
      { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, role: "group", "aria-label": "Remembered items by meaning" },
      lines,
      names,
      dots,
    ),
    label,
  );
}

/** The subject of a question: "What is the population of Iceland?" is "Population of Iceland". */
const shorten = (text) => {
  const subject = text
    .replace(/\?$/, "")
    .replace(/^(what|how|why|who|when|where|which) (is|are|was|were|do|does|did|has|have|can) (the |a |an |i |you |we )?/i, "");
  const bare = subject.length > 36 ? `${subject.slice(0, 36).replace(/\s+\S*$/, "")}…` : subject;
  return bare[0].toUpperCase() + bare.slice(1);
};

/** Name as many dots as fit without covering a dot or another name. */
function placeNames(items) {
  const height = 18;
  const taken = items.map(({ x, y }) => [x - 8, y - 8, x + 8, y + 8]);
  const free = ([l, t, r, b]) =>
    l > 4 && r < WIDTH - 4 && taken.every(([l2, t2, r2, b2]) => r < l2 || l > r2 || b < t2 || t > b2);
  const names = [];
  for (const { x, y, text } of items) {
    const width = text.length * 7;
    const spots = [
      ["start", x + 12, y + 5, [x + 10, y - height / 2, x + 12 + width, y + height / 2]],
      ["end", x - 12, y + 5, [x - 12 - width, y - height / 2, x - 10, y + height / 2]],
      ["middle", x, y + 25, [x - width / 2, y + 11, x + width / 2, y + 11 + height]],
      ["middle", x, y - 14, [x - width / 2, y - 11 - height, x + width / 2, y - 11]],
    ];
    const spot = spots.find(([, , , box]) => free(box));
    if (!spot) continue;
    const [anchor, left, baseline, box] = spot;
    taken.push(box);
    names.push(s("text", { x: left, y: baseline, "text-anchor": anchor, "aria-hidden": "true" }, text));
  }
  return names;
}
