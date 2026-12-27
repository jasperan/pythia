// Scholia: sources in the margin, level with the sentence that cites them.
//
// A Document owns one piece of cited text. It numbers sources in the order they are first cited,
// draws a note for each beside the text, and ties sentence, citation and note together on hover.

import { h, host } from "./dom.js";
import { parse, plain, render } from "./markdown.js";

const GAP = 12;
const OUT_OF_SIGHT = 640;

export class CitedText {
  constructor({ onheadings } = {}) {
    this.sources = new Map();
    this.claims = [];
    this.text = "";
    this.order = []; // source indices by first citation
    this.notes = new Map();
    this.onheadings = onheadings;
    this.prose = h("div", { class: "prose" });
    this.margin = h("aside", { class: "margin", "aria-label": "Sources cited" });
    this.element = h("div", { class: "cited" }, this.prose, this.margin);
    this.element.addEventListener("pointerover", (e) => this.#point(e.target));
    this.element.addEventListener("pointerleave", () => this.#highlight(null));
    this.element.addEventListener("focusin", (e) => this.#point(e.target));
    this.resize = new ResizeObserver(() => this.#place());
    this.resize.observe(this.prose);
  }

  addSource(source) {
    this.sources.set(source.index, source);
  }

  append(text) {
    this.text += text;
    // Several tokens arrive per frame; one render covers them all.
    this.frame ??= requestAnimationFrame(() => {
      this.frame = null;
      this.#draw();
    });
  }

  set(text, claims = []) {
    this.text = text;
    this.claims = claims;
    this.#draw();
  }

  check(claims) {
    this.claims = claims;
    this.#draw();
  }

  clear() {
    this.set("");
  }

  /** The number a reader sees for a source. */
  number(index) {
    let at = this.order.indexOf(index);
    if (at < 0) at = this.order.push(index) - 1;
    return at + 1;
  }

  uncited() {
    return [...this.sources.values()].filter((s) => !this.order.includes(s.index));
  }

  /** The text as markdown, with numbering as shown and a source list. */
  toMarkdown() {
    const body = this.text.replace(/\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\](?!\()/g, (whole, ids) =>
      ids
        .split(",")
        .map(Number)
        .filter((id) => this.sources.has(id))
        .map((id) => `[${this.number(id)}]`)
        .join(""),
    );
    const list = this.order.map((index, n) => {
      const source = this.sources.get(index);
      return `${n + 1}. [${source.title || host(source.url)}](${source.url})`;
    });
    return `${body.trim()}\n\n## Sources\n\n${list.join("\n")}\n`;
  }

  #draw() {
    this.order = [];
    const blocks = parse(this.text);
    this.prose.replaceChildren(
      ...render(blocks, { claims: this.claims, cite: (ids, claim) => this.#citation(ids, claim) }),
    );
    this.onheadings?.(
      blocks
        .filter((b) => b.type === "heading")
        .map((b, n) => ({ level: b.level, title: plain(b.children), node: this.headingNodes()[n] })),
    );
    this.#drawNotes();
    this.#place();
  }

  headingNodes() {
    return this.prose.querySelectorAll("h1, h2, h3, h4, h5, h6");
  }

  #citation(ids, claim) {
    // A model sometimes cites a number it was never given. Showing it would look like a source.
    const known = ids.filter((id) => this.sources.has(id));
    return h(
      "span",
      { class: "cites" },
      known.map((id) => {
        const source = this.sources.get(id);
        return h(
          "a",
          {
            class: claim && !claim.supported ? "cite doubtful" : "cite",
            href: atPassage(source.url, claim?.quotes?.[id]),
            target: "_blank",
            rel: "noreferrer",
            "data-source": id,
            "aria-label": `Source ${this.number(id)}: ${host(source.url)}, ${source.title}`,
          },
          this.number(id),
        );
      }),
    );
  }

  #drawNotes() {
    for (const [key, note] of this.notes) {
      if (!this.order.includes(Number(key.split(":")[0]))) this.#dropNote(key, note);
    }
    for (const index of this.order) this.#drawNote(`${index}:0`, index);
  }

  /** Create or refresh one note. ``key`` is the source and which of its notes this is. */
  #drawNote(key, index) {
    const first = key.endsWith(":0");
    const doubts = first
      ? this.claims.filter((c) => !c.supported && c.sources.includes(index))
      : [];
    const fresh = this.#note(index, doubts);
    const old = this.notes.get(key);
    if (old && old.dataset.key === fresh.dataset.key) return old;
    if (!first) fresh.classList.add("again");
    if (old) {
      fresh.style.transform = old.style.transform;
      old.replaceWith(fresh);
    } else this.margin.append(fresh);
    this.notes.set(key, fresh);
    return fresh;
  }

  #dropNote(key, note) {
    note.remove();
    this.notes.delete(key);
  }

  #note(index, doubts) {
    const { title, url, snippet } = this.sources.get(index);
    const number = this.number(index);
    const missing = [...new Set(doubts.flatMap((c) => c.missing_numbers))];
    const doubt =
      doubts.length > 0 &&
      (missing.length ? `Does not mention ${missing.join(", ")}` : "Wording not found in the text read");
    return h(
      "a",
      {
        class: doubt ? "note doubtful" : "note",
        href: url,
        target: "_blank",
        rel: "noreferrer",
        tabindex: "-1",
        "data-source": index,
        "data-key": `${number}|${doubt}|${url}`,
      },
      h("span", { class: "note-number" }, number),
      h(
        "span",
        { class: "note-body" },
        h("span", { class: "note-host" }, host(url)),
        h("span", { class: "note-title" }, title),
        doubt && h("span", { class: "note-doubt" }, doubt),
        h("span", { class: "note-snippet" }, snippet),
      ),
    );
  }

  /**
   * Put each note level with its first citation, pushing down any that would overlap. A source cited
   * again further down, where its note has scrolled away, gets a short one there.
   */
  #place({ settled = true } = {}) {
    if (getComputedStyle(this.margin).position !== "absolute") {
      this.element.parentElement?.style.removeProperty("min-height");
      return;
    }
    const top = this.prose.getBoundingClientRect().top;
    const cites = [...this.prose.querySelectorAll(".cite")].map((cite) => ({
      index: Number(cite.dataset.source),
      y: cite.getBoundingClientRect().top - top - 4,
    }));
    const last = new Map();
    const used = new Set();
    let free = 0;
    for (const { index, y: level } of cites) {
      const before = last.get(index);
      if (before && level - before.y < OUT_OF_SIGHT) continue;
      const nth = before ? before.nth + 1 : 0;
      const key = `${index}:${nth}`;
      const note = this.#drawNote(key, index);
      const y = Math.max(level, free);
      note.style.transform = `translateY(${Math.round(y)}px)`;
      free = y + note.offsetHeight + GAP;
      last.set(index, { y, nth });
      used.add(key);
    }
    for (const [key, note] of this.notes) if (!used.has(key)) this.#dropNote(key, note);
    // Keep room for notes that reach below the text, without pushing down what follows it.
    const parent = this.element.parentElement;
    if (parent && settled) {
      const offset = this.element.getBoundingClientRect().top - parent.getBoundingClientRect().top;
      parent.style.minHeight = `${Math.round(offset + free)}px`;
    }
  }

  #point(target) {
    const sourced = target.closest?.("[data-source]");
    if (sourced) {
      const claim = sourced.closest("[data-claim]");
      this.#highlight(Number(sourced.dataset.source), claim);
    } else this.#highlight(null);
  }

  #highlight(index, claim) {
    if (this.lit === index && !claim) return;
    this.lit = index;
    for (const node of this.element.querySelectorAll(".lit")) node.classList.remove("lit");
    if (index != null) {
      const quote = claim && this.claims[claim.dataset.claim]?.quotes?.[index];
      for (const words of this.margin.querySelectorAll(`[data-source="${index}"] .note-snippet`)) {
        words.textContent = quote ? `“${quote}”` : this.sources.get(index).snippet;
      }
      for (const node of this.element.querySelectorAll(`[data-source="${index}"]`)) {
        node.classList.add("lit");
        if (!claim) node.closest("[data-claim]")?.classList.add("lit");
      }
      claim?.classList.add("lit");
    }
    // The lit note shows its passage and needs more room.
    this.#place({ settled: false });
  }
}

/** A link that opens the page scrolled to the quoted passage, in browsers that can. */
function atPassage(url, quote) {
  if (!quote || url.includes("#")) return url;
  const opening = quote.split(/\s+/).slice(0, 7).join(" ").replace(/[\s.,;:…]+$/, "");
  return `${url}#:~:text=${encodeURIComponent(opening).replaceAll("-", "%2D")}`;
}
