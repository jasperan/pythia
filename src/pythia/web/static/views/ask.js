// A thread: one question, its answer, and the follow-ups under it.

import { stream } from "../api.js";
import { checkHealth, settings } from "../app.js";
import { askLink, questionField } from "../composer.js";
import { ago, button, count, duration, h, host, icon, put, quoted, stateLine } from "../dom.js";
import { CitedText } from "../scholia.js";
import { startResearch } from "./research.js";

// Fewer results than this make for a thin answer when it is the search engines' doing
const THIN = 6;

export function askView(page, { query }) {
  const question = query.get("q")?.trim();
  if (!question) {
    location.hash = "#/";
    return;
  }
  const turns = [];
  const thread = h("div", { class: "thread" });
  const follow = questionField({
    label: "Ask a follow-up",
    placeholder: "Ask a follow-up",
    onsubmit: (text) => add(text),
  });
  const dock = h("div", { class: "dock" }, follow.element);
  page.append(thread, dock);

  // The follow-ups live in the address, each with the question it was understood as, so that a
  // reload or a shared link brings the whole thread back from memory.
  const remember = () => {
    const search = new URLSearchParams({ q: question });
    for (const turn of turns.slice(1)) {
      search.append("then", turn.question);
      search.append("as", turn.standalone ?? "");
    }
    history.replaceState(null, "", `#/ask?${search}`);
  };

  const add = (text, { standalone, stored } = {}) => {
    turns.at(-1)?.abort();
    const conversation = turns
      .filter((t) => t.text.text)
      .flatMap((t) => [
        { role: "user", content: t.question },
        { role: "assistant", content: t.text.text.slice(0, 20000) },
      ])
      .slice(-10);
    const turn = new Turn(text, { conversation, standalone, stored, onask: add, onsettled: remember });
    turns.push(turn);
    thread.append(turn.element);
    if (turns.length > 1) {
      remember();
      if (!standalone) turn.element.scrollIntoView({ block: "start" });
    }
    return turn;
  };

  document.title = `${question} · Pythia`;
  let left = false;
  (async () => {
    await add(question, { stored: query.get("m") }).finished;
    const understood = query.getAll("as");
    for (const [i, text] of query.getAll("then").entries()) {
      // Whoever asks something new meanwhile wants that, not the rest of the old thread
      if (left || turns.length !== i + 1) return;
      await add(text, { standalone: understood[i] }).finished;
    }
  })();
  return () => {
    left = true;
    turns.forEach((t) => t.abort());
  };
}

class Turn {
  constructor(question, { conversation, standalone, stored, onask, onsettled }) {
    this.question = question;
    this.conversation = conversation;
    this.standalone = standalone || null;
    this.onsettled = onsettled;
    this.onask = onask;
    this.text = new CitedText();
    this.state = stateLine();
    this.notice = h("div", { class: "notices" });
    this.after = h("div", { class: "after" });
    this.element = h(
      "article",
      { class: "turn" },
      questionTitle(question),
      this.state.element,
      this.notice,
      this.text.element,
      this.after,
    );
    this.finished = this.run({ stored });
  }

  abort() {
    this.controller?.abort();
    clearInterval(this.clock);
  }

  #working(message) {
    this.message = message;
    const seconds = Math.floor((performance.now() - this.started) / 1000);
    this.state.set("working", message, seconds > 1 && `${seconds} s`);
  }

  async run({ fresh = false, stored = null } = {}) {
    this.abort();
    this.controller = new AbortController();
    this.started = performance.now();
    this.memory = null;
    this.grounding = null;
    this.suggestions = [];
    this.text.sources.clear();
    this.text.clear();
    this.notice.replaceChildren();
    this.after.replaceChildren();
    this.#working("Searching");
    this.clock = setInterval(() => this.#working(this.message), 1000);
    try {
      const { events } = await stream("/search", {
        signal: this.controller.signal,
        body: {
          query: this.standalone ?? this.question,
          deep: true,
          fresh,
          ...(stored && { reuse: stored }),
          ...(settings.model && { model: settings.model }),
          ...(!this.standalone && this.conversation.length && { conversation_history: this.conversation }),
        },
      });
      for await (const { type, data } of events) this.#receive(type, data);
    } catch (error) {
      if (error.name !== "AbortError") this.#failed(error.message);
    } finally {
      clearInterval(this.clock);
    }
  }

  #receive(type, data) {
    if (type === "status") {
      if (data.rewritten) {
        this.standalone = data.rewritten;
        this.notice.append(h("p", { class: "notice" }, `Understood as ${quoted(data.rewritten)}`));
      }
      if (data.searched_for) {
        this.notice.append(h("p", { class: "notice" }, `Searched for ${quoted(data.searched_for)}`));
      }
      this.#working(describe(data.message, [...this.text.sources.values()]) ?? this.message);
    } else if (type === "cache" && data.state === "hit") this.memory = data;
    else if (type === "cache") {
      this.notice.append(
        h(
          "p",
          { class: "notice memory" },
          h("span", { class: "dot" }),
          h(
            "span",
            `Pythia remembers ${quoted(data.query)} but did not use it: ${data.reason}. `,
            h("a", { href: `${askLink(data.query)}&m=${data.id}` }, "Show that answer"),
          ),
        ),
      );
    } else if (type === "source") this.text.addSource(data);
    else if (type === "token") this.text.append(data.content);
    else if (type === "grounding") {
      this.grounding = data;
      this.text.check(data.claims);
      if (!this.memory) this.#working("Thinking of follow-ups");
      this.#finishText();
    } else if (type === "suggestions") {
      this.suggestions = data.suggestions;
    } else if (type === "done") {
      if (data.error) this.#failed(data.error);
      else this.#done(data);
    }
  }

  #failed(message) {
    clearInterval(this.clock);
    this.state.set("failed", "No answer");
    put(this.after,
      h("p", { class: "problem", role: "alert" }, message),
      h("div", { class: "actions" }, button("Try again", { icon: "again", onclick: () => this.run() })),
    );
    checkHealth();
  }

  #done(data) {
    clearInterval(this.clock);
    this.state.set(
      this.memory ? "memory" : "web",
      this.memory
        ? `From memory in ${duration(data.response_time_ms)}, answered ${ago(this.memory.created_at)}`
        : `From ${count(data.sources_count, "search result")} in ${duration(data.response_time_ms)}`,
      `with ${data.model}`,
    );
    const refusing = data.engines_refusing ?? [];
    if (refusing.length && data.sources_count < THIN) {
      this.notice.append(
        h("p", { class: "notice" }, `${count(refusing.length, "search engine")} refused to answer, so this rests on few results.`),
      );
    }
    this.onsettled();
    if (this.memory && this.memory.query.toLowerCase() !== (this.standalone ?? this.question).toLowerCase()) {
      this.notice.append(
        h("p", { class: "notice memory" }, h("span", { class: "dot" }), h("span", `First asked as ${quoted(this.memory.query)}`)),
      );
    }
    if (this.suggestions.length) {
      this.after.append(
        h(
          "section",
          { class: "follow-ups" },
          h("h2", "Next"),
          h(
            "ul",
            { class: "rows" },
            this.suggestions.map((text) =>
              h(
                "li",
                h(
                  "button",
                  { type: "button", class: "row", onclick: () => this.onask(text) },
                  icon("follow"),
                  h("span", { class: "row-title" }, text),
                ),
              ),
            ),
          ),
        ),
      );
    }
  }

  #finishText() {
    const problem = h("p", { class: "problem", role: "alert", hidden: true });
    put(this.after,
      groundingLine(this.grounding, this.text),
      h(
        "div",
        { class: "actions" },
        copyButton(() => this.text.toMarkdown()),
        button(this.memory ? "Ask the web again" : "Search again", {
          icon: "again",
          onclick: () => this.run({ fresh: true }),
        }),
        button("Research this", {
          icon: "follow",
          onclick: async () => {
            const query = this.standalone ?? this.question;
            try {
              await startResearch("/research", { query }, query);
            } catch (error) {
              problem.textContent = error.message;
              problem.hidden = false;
            }
          },
        }),
      ),
      problem,
      uncitedList(this.text),
    );
  }
}

function describe(message, sources) {
  if (/^Searching web|^Searching\.|^Found/.test(message)) return "Searching the web";
  if (/^Scraping/.test(message)) {
    const hosts = [...new Set(sources.slice(0, 5).map((s) => host(s.url)))];
    return `Reading ${hosts.join(", ")}`;
  }
  if (/^Synthesizing/.test(message)) return `Writing from ${count(sources.length, "result")}`;
  if (/^Reading the conversation/.test(message)) return "Reading the conversation";
  return null;
}

/** The question as a heading. A very long one is cut short until asked for. */
export function questionTitle(question) {
  const title = h("h1", { class: question.length > 90 ? "question long" : "question" }, question);
  if (question.length < 280) return title;
  title.classList.add("cut");
  const more = button("Show all of it", {
    class: "link",
    "aria-expanded": "false",
    onclick: () => {
      const cut = title.classList.toggle("cut");
      more.setAttribute("aria-expanded", String(!cut));
      more.textContent = cut ? "Show all of it" : "Show less of it";
    },
  });
  return h("div", title, more);
}

/** What the citation check found. It compares words and figures, and claims no more than that. */
export function groundingLine(grounding, text) {
  const { total_claims: total, grounded_claims: matched } = grounding;
  if (!total) {
    return h("p", { class: "grounding" }, "Nothing in this answer cites a source, so nothing was checked.");
  }
  if (matched === total) {
    return h(
      "p",
      { class: "grounding" },
      total === 1
        ? "The words and figures of the cited sentence appear in its source."
        : `The words and figures of all ${total} cited sentences appear in their sources.`,
    );
  }
  return h(
    "p",
    { class: "grounding" },
    `The words and figures of ${matched} of ${count(total, "cited sentence")} appear in their sources. `,
    showDoubtful(text, total - matched === 1 ? "Show the other" : "Show the others"),
  );
}

/** Steps through the sentences the check could not match. */
export function showDoubtful(text, label) {
  return button(label, {
    class: "link",
    onclick: () => {
      const all = [...text.prose.querySelectorAll(".claim.doubtful")];
      const at = (text.shown = ((text.shown ?? -1) + 1) % all.length);
      all[at]?.scrollIntoView({ block: "center" });
      for (const node of all) node.classList.toggle("lit", node === all[at]);
    },
  });
}

export function uncitedList(text) {
  const rest = text.uncited();
  if (!rest.length) return null;
  return h(
    "details",
    { class: "uncited" },
    h("summary", `${count(rest.length, "result")} found but not cited`),
    h(
      "ul",
      rest.map((source) =>
        h("li", h("a", { href: source.url, target: "_blank", rel: "noreferrer" }, source.title || source.url)),
      ),
    ),
  );
}

export function copyButton(content, label = "Copy") {
  const node = button(label, {
    icon: "copy",
    onclick: async () => {
      let outcome = "Copied";
      try {
        await navigator.clipboard.writeText(content());
      } catch {
        outcome = "Copying is blocked here";
      }
      node.lastChild.textContent = outcome;
      setTimeout(() => (node.lastChild.textContent = label), 1600);
    },
  });
  return node;
}
