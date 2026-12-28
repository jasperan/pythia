// Router, page frame, and the state that outlives a page change.

import { get } from "./api.js";
import { button, h, put, s } from "./dom.js";
import { askView } from "./views/ask.js";
import { homeView } from "./views/home.js";
import { memoryView } from "./views/memory.js";
import { libraryView, reportView, runView } from "./views/research.js";

const routes = [
  [/^\/?$/, homeView],
  [/^\/ask$/, askView],
  [/^\/research$/, libraryView],
  [/^\/research\/([^/]+)$/, reportView],
  [/^\/run\/([^/]+)$/, runView],
  [/^\/memory$/, memoryView],
];

export const settings = {
  get model() {
    return localStorage.getItem("model") || "";
  },
  set model(name) {
    if (name) localStorage.setItem("model", name);
    else localStorage.removeItem("model");
  },
};

const main = h("main", { id: "main", tabindex: "-1" });
const links = [
  ["#/", "Ask", /^\/?(ask.*)?$/],
  ["#/research", "Research", /^\/(research|run)/],
  ["#/memory", "Memory", /^\/memory/],
].map(([href, label, active]) => ({ active, node: h("a", { href }, label) }));

const tripod = s(
  "svg",
  { viewBox: "0 0 32 32", class: "mark", "aria-hidden": "true" },
  s("path", { d: "M6 9h20M10 9 6.5 27M22 9l3.5 18M16 9v13M9 19.5h14" }),
);

const status = h("button", { type: "button", class: "health", hidden: true });
const statusDetail = h("div", { class: "health-detail", id: "health-detail", popover: "auto" });
status.setAttribute("popovertarget", "health-detail");

const themeToggle = button("", {
  icon: "theme",
  class: "quiet",
  "aria-label": "Switch between light and dark",
  onclick() {
    const root = document.documentElement;
    const dark =
      root.dataset.theme === "dark" ||
      (!root.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
    root.dataset.theme = dark ? "light" : "dark";
    localStorage.setItem("theme", root.dataset.theme);
  },
});

document.body.append(
  h("a", { class: "skip", href: "#main", onclick: (e) => (e.preventDefault(), main.focus()) }, "Skip to content"),
  h(
    "header",
    { class: "top" },
    h("a", { class: "wordmark", href: "#/", "aria-label": "Pythia, home" }, tripod, "Pythia"),
    h("nav", { "aria-label": "Main" }, links.map((l) => l.node)),
    h("div", { class: "top-end" }, status, statusDetail, themeToggle),
  ),
  main,
);

let leave = null;

async function navigate() {
  const [path, search = ""] = (location.hash.slice(1) || "/").split(/\?(.*)/s);
  leave?.();
  leave = null;
  for (const { active, node } of links) {
    if (active.test(path)) node.setAttribute("aria-current", "page");
    else node.removeAttribute("aria-current");
  }
  for (const [pattern, view] of routes) {
    const match = path.match(pattern);
    if (!match) continue;
    document.title = "Pythia";
    scrollTo({ top: 0, behavior: "instant" });
    const page = h("div", { class: "page" });
    main.replaceChildren(page);
    leave = view(page, { params: match.slice(1).map(decodeURIComponent), query: new URLSearchParams(search) });
    return;
  }
  main.replaceChildren(h("div", { class: "page" }, h("h1", "There is no page here"), h("a", { href: "#/" }, "Ask a question")));
}

const SERVICES = [
  ["llm", "Language model", (d) => d.model, "Not answering. Is Ollama running?"],
  ["searxng", "Web search", ({ engines_refusing: refusing = [] }) =>
      refusing.length ? `SearXNG. Refused last time: ${refusing.join(", ")}` : "SearXNG",
    "Not answering. Questions cannot be searched."],
  ["oracle", "Memory", (d) => `${d.cache_size} answers in Oracle`, "Not answering. Pythia still answers, but forgets."],
];

export async function checkHealth() {
  let health;
  status.hidden = false;
  try {
    health = await get("/health");
  } catch (error) {
    status.className = "health down";
    put(status, h("span", { class: "dot" }), "Pythia is not running");
    put(statusDetail, h("p", error.message));
    return;
  }
  const down = SERVICES.filter(([key]) => !health[key]);
  status.className = down.length ? "health down" : "health";
  put(
    status,
    h("span", { class: "dot" }),
    down.length ? down.length === 1 ? `${down[0][1]} is down` : `${down.length} services are down` : health.model,
  );
  put(
    statusDetail,
    h(
      "dl",
      SERVICES.map(([key, name, detail, problem]) => [
        h("dt", { class: health[key] ? "up" : "down" }, name),
        h("dd", health[key] ? detail(health) : problem),
      ]),
    ),
    down.length ? h("p", "Run ", h("code", "pythia doctor"), " to see what to fix.") : null,
  );
}

addEventListener("hashchange", () => {
  navigate();
  // The link that was followed may be gone. Without this the keyboard starts again at the top, and
  // a screen reader does not notice that the page changed.
  if (!main.contains(document.activeElement)) main.focus({ preventScroll: true });
});
addEventListener("keydown", (e) => {
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName);
  if (e.key === "/" && !typing && !e.metaKey && !e.ctrlKey) {
    const field = main.querySelector("textarea");
    if (field) {
      e.preventDefault();
      field.focus();
    }
  }
});
navigate();
checkHealth();
setInterval(checkHealth, 30_000);
