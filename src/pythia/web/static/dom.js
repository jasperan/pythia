// A hyperscript helper. Children become nodes or text, never HTML.

const SVG = "http://www.w3.org/2000/svg";

function fill(element, args) {
  for (const arg of args.flat(Infinity)) {
    if (arg == null || arg === false) continue;
    if (arg instanceof Node) element.append(arg);
    else if (typeof arg === "object") {
      for (const [name, value] of Object.entries(arg)) {
        if (value == null || value === false) continue;
        if (name.startsWith("on")) element.addEventListener(name.slice(2), value);
        else if (name === "value") element.value = value;
        else element.setAttribute(name, value === true ? "" : value);
      }
    } else element.append(String(arg));
  }
  return element;
}

/** h("p", {class: "note"}, "text", child) */
export const h = (tag, ...args) => fill(document.createElement(tag), args);

/** The same for SVG elements. */
export const s = (tag, ...args) => fill(document.createElementNS(SVG, tag), args);

const PATHS = {
  arrow: "M8 13V3M3.5 7.5 8 3l4.5 4.5",
  follow: "M4 3v5a2 2 0 0 0 2 2h7M10 7l3 3-3 3",
  copy: "M5.5 5.5V3h7.5v7.5h-2.5M3 5.5h7.5V13H3z",
  check: "m3 8.5 3.5 3.5L13 4.5",
  again: "M13 8a5 5 0 1 1-1.6-3.7M13 2.5v3h-3",
  save: "M8 2.5v8M4.5 7.5 8 11l3.5-3.5M3 13.5h10",
  forget: "M3 4.5h10M6.5 4.5v-2h3v2M4.5 4.5l.6 9h5.8l.6-9",
  theme: "M8 2.5a5.5 5.5 0 1 0 0 11zM8 2.5a5.5 5.5 0 0 1 0 11",
  stop: "M4.5 4.5h7v7h-7z",
};

/** Replace what is in a node. Like `h`, it skips null and false, which the DOM would print. */
export function put(node, ...args) {
  node.replaceChildren();
  return fill(node, args);
}

export const icon = (name) =>
  s("svg", { viewBox: "0 0 16 16", class: "icon", "aria-hidden": "true" }, s("path", { d: PATHS[name] }));

export function button(label, { icon: name, ...props } = {}) {
  return h("button", { type: "button", ...props }, name && icon(name), label);
}

export const host = (url) => {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
};

/** 8.4 s, 3 min 12 s */
export function duration(ms) {
  if (ms < 1000) return `${ms} ms`;
  if (ms < 59_950) return `${(ms / 1000).toFixed(1)} s`;
  const seconds = Math.round(ms / 1000);
  return `${Math.floor(seconds / 60)} min ${seconds % 60} s`;
}

/** A question quoted in a sentence, cut at a word when it would swamp the sentence. */
export const quoted = (text) => `“${text.length > 120 ? `${text.slice(0, 120).replace(/\s+\S*$/, "")}…` : text}”`;

/** A line that says what is going on. Only the message is read out, not the seconds going by. */
export function stateLine() {
  const dot = h("span", { class: "dot working" });
  const message = h("span", { role: "status" });
  const extra = h("span", { class: "elapsed" });
  return {
    element: h("p", { class: "state" }, dot, message, extra),
    set(tone, content, more = "") {
      dot.className = `dot ${tone}`;
      if (message.textContent !== content) put(message, content);
      put(extra, more);
    },
  };
}

const RELATIVE = new Intl.RelativeTimeFormat("en", { numeric: "auto" });

export function ago(iso) {
  const seconds = (new Date(iso) - Date.now()) / 1000;
  for (const [unit, size] of [["day", 86400], ["hour", 3600], ["minute", 60]]) {
    if (Math.abs(seconds) >= size) {
      if (unit === "day" && Math.abs(seconds) > 30 * size) {
        return new Date(iso).toLocaleDateString("en", { dateStyle: "medium" });
      }
      return RELATIVE.format(Math.round(seconds / size), unit);
    }
  }
  return "just now";
}

export const count = (n, one, many = `${one}s`) => `${n.toLocaleString("en")} ${n === 1 ? one : many}`;
