// Scholia: sources in the margin, level with the sentence that cites them.
//
// A Document owns one piece of cited text. It numbers sources in the order they are first cited,
// draws a note for each beside the text, and ties sentence, citation and note together on hover.

import { h, host, put } from "./dom.js";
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
    this.element.addEventListener("click", (e) => this.#tap(e));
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
    const doubt = whyDoubted(claim && !claim.supported ? [claim] : []);
    return h(
      "span",
      { class: "cites" },
      known.map((id) => {
        const source = this.sources.get(id);
        return h(
          "a",
          {
            class: doubt ? "cite doubtful" : "cite",
            href: atPassage(source.url, claim?.quotes?.[id]),
            target: "_blank",
            rel: "noreferrer",
            "data-source": id,
            "aria-label": `Source ${this.number(id)}: ${host(source.url)}, ${source.title}${doubt ? `. ${doubt}` : ""}`,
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
    // Under the text there is one note per source, so it answers for every sentence that cites it.
    for (const index of this.order) {
      this.#drawNote(`${index}:0`, index, this.claims.filter((c) => !c.supported && c.sources.includes(index)));
    }
  }

  /** Create or refresh one note. ``key`` is the source and which of its notes this is. */
  #drawNote(key, index, doubts) {
    const fresh = this.#note(index, doubts);
    const old = this.notes.get(key);
    if (old && old.dataset.key === fresh.dataset.key) return old;
    if (!key.endsWith(":0")) fresh.classList.add("again");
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
    const doubt = whyDoubted(doubts);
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
    if (!this.#hasMargin()) {
      this.element.parentElement?.style.removeProperty("min-height");
      return;
    }
    const top = this.prose.getBoundingClientRect().top;
    const cites = [...this.prose.querySelectorAll(".cite")].map((cite) => ({
      index: Number(cite.dataset.source),
      claim: this.claims[cite.closest("[data-claim]")?.dataset.claim],
      y: cite.getBoundingClientRect().top - top - 4,
    }));
    // First which citations each note stands for, so that it only shows doubts about those
    const latest = new Map();
    const wanted = [];
    for (const { index, y, claim } of cites) {
      let note = latest.get(index);
      if (!note || y - note.y >= OUT_OF_SIGHT) {
        note = { index, y, key: `${index}:${note ? note.nth + 1 : 0}`, nth: note ? note.nth + 1 : 0, doubts: [] };
        latest.set(index, note);
        wanted.push(note);
      }
      if (claim && !claim.supported) note.doubts.push(claim);
    }
    const used = new Set();
    let free = 0;
    for (const { index, key, doubts, y: level } of wanted) {
      const note = this.#drawNote(key, index, doubts);
      const y = Math.max(level, free);
      note.style.transform = `translateY(${Math.round(y)}px)`;
      free = y + note.offsetHeight + GAP;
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

  /** Without a margin or a mouse there is nothing to point at, so a tap brings the passage up. */
  #tap(event) {
    const cite = event.target.closest(".cite");
    if (!cite || event.metaKey || event.ctrlKey) return;
    if (this.#hasMargin() && matchMedia("(hover: hover)").matches) return;
    event.preventDefault();
    const index = Number(cite.dataset.source);
    const claim = this.claims[cite.closest("[data-claim]")?.dataset.claim];
    showPassage(this.number(index), this.sources.get(index), claim, cite.href);
  }

  #hasMargin() {
    return getComputedStyle(this.margin).position === "absolute";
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

/** What the citation check found missing, or false if it found nothing. */
function whyDoubted(claims) {
  if (!claims.length) return false;
  const all = (key) => [...new Set(claims.flatMap((c) => c[key] ?? []))].join(", ");
  if (all("missing_numbers")) return `Does not mention ${all("missing_numbers")}`;
  if (all("misplaced_numbers")) return `Uses ${all("misplaced_numbers")} for something else`;
  return "Wording not found in the text read";
}

let sheet;

function showPassage(number, source, claim, href) {
  if (!sheet) {
    sheet = h("dialog", { class: "sheet", "aria-label": "Source" });
    sheet.addEventListener("click", (e) => e.target === sheet && sheet.close());
    document.body.append(sheet);
    addEventListener("hashchange", () => sheet.close());
  }
  const quote = claim?.quotes?.[source.index];
  const doubt = whyDoubted(claim && !claim.supported ? [claim] : []);
  put(
    sheet,
    h(
      "div",
      { class: "sheet-body" },
      h("p", { class: "sheet-host" }, h("span", { class: "note-number" }, number), host(source.url)),
      h("h2", source.title),
      doubt && h("p", { class: "note-doubt" }, doubt),
      h("p", { class: "sheet-passage" }, quote ? `“${quote}”` : source.snippet),
      h(
        "div",
        { class: "actions" },
        h("a", { href, target: "_blank", rel: "noreferrer" }, "Open source"),
        h("button", { type: "button", onclick: () => sheet.close() }, "Close"),
      ),
    ),
  );
  sheet.showModal();
}

/** A link that opens the page scrolled to the quoted passage, in browsers that can. */
function atPassage(url, quote) {
  if (!quote || url.includes("#")) return url;
  const opening = quote.split(/\s+/).slice(0, 7).join(" ").replace(/[\s.,;:…]+$/, "");
  return `${url}#:~:text=${encodeURIComponent(opening).replaceAll("-", "%2D")}`;
}
