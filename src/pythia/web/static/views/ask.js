// A thread: one question, its answer, and the follow-ups under it.

import { stream } from "../api.js";
import { checkHealth, settings } from "../app.js";
import { askLink, questionField } from "../composer.js";
import { ago, button, count, duration, h, icon, put } from "../dom.js";
import { CitedText } from "../scholia.js";
import { startResearch } from "./research.js";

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

  const add = (text, options = {}) => {
    turns.at(-1)?.abort();
    const history = turns
      .filter((t) => t.text.text)
      .flatMap((t) => [
        { role: "user", content: t.question },
        { role: "assistant", content: t.text.text.slice(0, 20000) },
      ])
      .slice(-10);
    const turn = new Turn(text, { history, onask: (next) => add(next), ...options });
    turns.push(turn);
    thread.append(turn.element);
    if (turns.length > 1) turn.element.scrollIntoView({ behavior: "smooth", block: "start" });
    return turn;
  };

  document.title = `${question} · Pythia`;
  add(question, { deep: query.has("deep") });
  return () => turns.forEach((t) => t.abort());
}

class Turn {
  constructor(question, { history = [], deep = false, onask }) {
    this.question = question;
    this.history = history;
    this.deep = deep;
    this.onask = onask;
    this.text = new CitedText();
    this.state = h("p", { class: "state", role: "status" });
    this.notice = h("div", { class: "notices" });
    this.after = h("div", { class: "after" });
    this.element = h(
      "article",
      { class: "turn" },
      h("h1", { class: question.length > 90 ? "question long" : "question" }, question),
      this.state,
      this.notice,
      this.text.element,
      this.after,
    );
    this.run();
  }

  abort() {
    this.controller?.abort();
    clearInterval(this.clock);
  }

  #working(message) {
    this.message = message;
    const seconds = Math.floor((performance.now() - this.started) / 1000);
    put(this.state,
      h("span", { class: "dot working" }),
      message,
      seconds > 1 && h("span", { class: "elapsed", "aria-hidden": "true" }, `${seconds} s`),
    );
  }

  async run({ fresh = false } = {}) {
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
          query: this.question,
          deep: this.deep,
          fresh,
          ...(settings.model && { model: settings.model }),
          ...(this.history.length && { conversation_history: this.history }),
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
        this.notice.append(h("p", { class: "notice" }, "Searching for “", data.rewritten, "”"));
      }
      this.#working(describe(data.message, this.text.sources.size) ?? this.message);
    } else if (type === "cache" && data.state === "hit") this.memory = data;
    else if (type === "cache") {
      this.notice.append(
        h(
          "p",
          { class: "notice memory" },
          h("span", { class: "dot" }),
          h(
            "span",
            "Remembered “",
            h("a", { href: askLink(data.query) }, data.query),
            "”, but ",
            data.reason,
            ". Asking the web instead.",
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
    put(this.state, h("span", { class: "dot failed" }), "No answer");
    put(this.after,
      h("p", { class: "problem", role: "alert" }, message),
      h("div", { class: "actions" }, button("Try again", { icon: "again", onclick: () => this.run() })),
    );
    checkHealth();
  }

  #done(data) {
    clearInterval(this.clock);
    put(this.state,
      h("span", { class: this.memory ? "dot memory" : "dot web" }),
      this.memory
        ? h(
            "span",
            { class: "memory" },
            `From memory in ${duration(data.response_time_ms)}, answered ${ago(this.memory.created_at)}`,
          )
        : h(
            "span",
            { class: "web" },
            `From ${count(data.sources_count, "search result")} in ${duration(data.response_time_ms)}`,
          ),
      h("span", { class: "with" }, `with ${data.model}`),
    );
    if (this.memory && this.memory.query.toLowerCase() !== this.question.toLowerCase()) {
      this.notice.append(
        h("p", { class: "notice memory" }, h("span", { class: "dot" }), h("span", "First asked as “", this.memory.query, "”")),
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

function describe(message, found) {
  if (/^Searching web|^Searching\.|^Found/.test(message)) return "Searching the web";
  if (/^Scraping/.test(message)) return "Reading the top pages";
  if (/^Scraped/.test(message)) return message.replace("Scraped", "Read");
  if (/^Synthesizing/.test(message)) return `Writing from ${count(found, "result")}`;
  if (/^Reading the conversation/.test(message)) return "Reading the conversation";
  return null;
}

/** How many cited sentences the check could match, and a way to the ones it could not. */
export function groundingLine(grounding, text) {
  const { total_claims: total, grounded_claims: matched } = grounding;
  if (!total) {
    return h("p", { class: "grounding doubtful" }, "Nothing in this answer cites a source, so nothing was checked.");
  }
  const doubtful = total - matched;
  return h(
    "p",
    { class: doubtful ? "grounding doubtful" : "grounding" },
    icon(doubtful ? "stop" : "check"),
    h(
      "span",
      doubtful
        ? `${matched} of ${count(total, "cited sentence")} match the source they cite. `
        : `${total === 1 ? "The cited sentence matches its source" : `All ${total} cited sentences match the source they cite`}. `,
      doubtful > 0 &&
        h(
          "button",
          {
            type: "button",
            class: "link",
            onclick: () => {
              const all = [...text.prose.querySelectorAll(".claim.doubtful")];
              const at = (text.shown = ((text.shown ?? -1) + 1) % all.length);
              all[at]?.scrollIntoView({ behavior: "smooth", block: "center" });
              for (const node of all) node.classList.toggle("lit", node === all[at]);
            },
          },
          doubtful === 1 ? "Show the other" : "Show the others",
        ),
    ),
  );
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
