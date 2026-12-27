// Research: the library, a run while it happens, and a stored report.

import { get, Offline, remove, stream } from "../api.js";
import { settings } from "../app.js";
import { questionField } from "../composer.js";
import { ago, button, count, duration, h, put } from "../dom.js";
import { CitedText } from "../scholia.js";
import { copyButton, groundingLine, uncitedList } from "./ask.js";

const VERDICTS = {
  pass: ["web", "Checked"],
  pass_with_notes: ["web", "Checked and corrected"],
  unchecked: ["", "Not checked"],
  fail: ["failed", "Weakly sourced"],
};
const CHANGES = {
  contradiction: "Contradicts",
  update: "Updates",
  confirmation: "Still holds",
};

/** Start a run on the server and go to its page. The run does not depend on this tab. */
export async function startResearch(path, body, label) {
  const controller = new AbortController();
  const { runId } = await stream(path, {
    signal: controller.signal,
    body: { ...body, background: true, ...(settings.model && { model: settings.model }) },
  });
  controller.abort();
  sessionStorage.setItem(`run:${runId}`, label);
  location.hash = `#/run/${runId}`;
}

// --- Library ----------------------------------------------------------------------------------

export function libraryView(page) {
  document.title = "Research · Pythia";
  const problem = h("p", { class: "problem", role: "alert", hidden: true });
  const composer = questionField({
    label: "Start research",
    placeholder: "What should Pythia look into?",
    onsubmit: (query) =>
      startResearch("/research", { query }, query).catch((error) => {
        problem.textContent = error.message;
        problem.hidden = false;
      }),
  });
  const list = h("div");
  page.append(h("h1", "Research"), composer.element, problem, list);

  Promise.all([get("/runs"), get("/research")])
    .then(([running, sessions]) => {
      if (!running.length && !sessions.length) {
        list.append(
          h(
            "p",
            { class: "empty" },
            "Nothing here yet. A session takes a few minutes: Pythia splits the question up, searches and reads in rounds until it sees no gaps, then writes a report and checks it. What it learns is remembered for the next one.",
          ),
        );
        return;
      }
      list.append(
        h(
          "ul",
          { class: "sessions" },
          running.map((run) =>
            h(
              "li",
              h(
                "a",
                { href: `#/run/${run.id}` },
                h("span", { class: "session-title" }, run.query),
                h("span", { class: "session-meta web" }, h("span", { class: "dot working" }), `Running for ${duration(run.elapsed_ms)}`),
              ),
            ),
          ),
          sessions.map((session) => {
            const [tone, verdict] = VERDICTS[session.verification_status] ?? VERDICTS.unchecked;
            return h(
              "li",
              h(
                "a",
                { href: `#/research/${session.slug}` },
                h("span", { class: "session-title" }, session.query),
                h(
                  "span",
                  { class: "session-meta" },
                  h("span", { class: `dot ${tone}` }),
                  [
                    verdict,
                    count(session.total_sources, "source"),
                    count(session.rounds_used, "round"),
                    session.versions > 1 && `version ${session.versions}`,
                    ago(session.created_at),
                  ]
                    .filter(Boolean)
                    .join(" · "),
                ),
              ),
            );
          }),
        ),
      );
    })
    .catch((error) => list.append(h("p", { class: "problem", role: "alert" }, error.message)));
}

// --- A run ------------------------------------------------------------------------------------

export function runView(page, { params: [id] }) {
  const controller = new AbortController();
  let view;
  page.classList.add("report-page");
  const follow = async () => {
    view?.stop();
    view = new RunView(id);
    page.replaceChildren(view.element);
    const { events } = await stream(`/runs/${id}`, { signal: controller.signal });
    for await (const { type, data } of events) view.receive(type, data);
    view.ended();
  };
  (async () => {
    // The run goes on without this page, so a lost connection is worth picking up again. The server
    // replays everything from the start.
    for (let attempt = 1; ; attempt++) {
      try {
        return await follow();
      } catch (error) {
        if (error.name === "AbortError") return;
        if (!(error instanceof Offline) || attempt === 5) return view.failed(error.message);
        await new Promise((resolve) => setTimeout(resolve, attempt * 1000));
        if (controller.signal.aborted) return;
      }
    }
  })();
  return () => {
    controller.abort();
    view.stop();
  };
}

class RunView {
  constructor(id) {
    this.id = id;
    this.query = sessionStorage.getItem(`run:${id}`) ?? "Research";
    this.questions = new Map();
    this.sources = 0;
    this.started = Date.now();
    this.title = h("h1", { class: "question" }, this.query);
    this.state = h("p", { class: "state", role: "status" });
    this.trail = h("ol", { class: "trail" });
    this.text = new CitedText();
    this.report = h("section", { class: "draft", hidden: true }, h("h2", "Draft"), this.text.element);
    this.cancel = button("Stop", {
      icon: "stop",
      onclick: async () => {
        this.cancel.disabled = true;
        await remove(`/runs/${id}`).catch(() => {});
      },
    });
    this.element = h(
      "article",
      { class: "turn" },
      this.title,
      this.state,
      h("p", { class: "aside" }, "This keeps going if you close the tab. Find it again under Research."),
      h("div", { class: "actions" }, this.cancel),
      this.trail,
      this.report,
    );
    this.#say("Starting");
    this.clock = setInterval(() => this.#say(this.message), 1000);
    get("/runs").then((runs) => {
      const run = runs.find((r) => r.id === id);
      if (!run) return;
      this.started = run.started_at * 1000;
      this.query = run.query;
      this.title.textContent = run.query;
      document.title = `${run.query} · Pythia`;
    }, () => {});
  }

  stop() {
    clearInterval(this.clock);
  }

  #say(message) {
    this.message = message;
    put(this.state,
      h("span", { class: "dot working" }),
      message,
      h("span", { class: "elapsed", "aria-hidden": "true" }, duration(Math.floor((Date.now() - this.started) / 1000) * 1000 || 1000).replace(".0 s", " s")),
      this.sources ? h("span", { class: "elapsed" }, count(this.sources, "source")) : null,
    );
  }

  #step(title, ...content) {
    const step = h("li", h("h2", title), content);
    this.trail.append(step);
    return step;
  }

  receive(type, data) {
    this.lastType = type;
    if (type === "status") this.#say(describe(data.message) ?? this.message);
    else if (type === "recall") {
      this.#step(
        "Remembered",
        h(
          "ul",
          { class: "recalled" },
          data.findings.map((f) =>
            h("li", h("a", { href: `#/research/${f.slug}` }, f.sub_query), h("span", `from “${f.from_query}”`)),
          ),
        ),
      ).classList.add("memory");
    } else if (type === "plan") this.slug = data.slug;
    else if (type === "round_start") {
      const list = h("ul", { class: "questions" });
      for (const question of data.questions) {
        const row = h("li", { class: "open" }, h("span", { class: "dot working" }), h("span", question));
        this.questions.set(question, row);
        list.append(row);
      }
      this.#step(data.round === 1 ? "Splitting the question up" : "Filling the gaps", list);
      this.#say(data.round === 1 ? "Searching and reading" : `Round ${data.round}: searching and reading`);
    } else if (type === "finding") {
      this.sources += data.num_sources;
      for (const source of data.sources) this.text.addSource(source);
      const row = findingRow(data);
      this.questions.get(data.sub_query)?.replaceWith(row);
      this.questions.set(data.sub_query, row);
      this.#say(this.message);
    } else if (type === "gap_analysis") {
      if (data.sufficient) this.#step("No gaps left", h("p", data.reasoning));
      else if (data.reasoning) this.#step("Something is missing", h("p", data.reasoning));
    } else if (type === "completeness_check") {
      this.#step(
        { COMPLETE: "The report answers the question", INCOMPLETE: "The report leaves something open", STUCK: "Searching further will not help" }[data.status],
        h("p", data.reasoning),
      );
    } else if (type === "evolution") this.#step("What changed since last time", changes(data.changes));
    else if (type === "draft_start") {
      this.text.clear();
      this.report.hidden = false;
      this.#say("Writing the report");
    } else if (type === "token") this.text.append(data.content);
    else if (type === "verify") {
      this.#step("Checked every cited sentence", h("p", data.summary), corrections(data.issues));
    } else if (type === "done") {
      if (data.error) this.failed(data.error);
      else if (location.hash === `#/run/${this.id}`) location.replace(`#/research/${data.slug}`);
      this.finished = true;
    }
  }

  ended() {
    if (!this.finished) this.failed("Stopped before the report was finished.");
  }

  failed(message) {
    this.stop();
    this.cancel.remove();
    put(this.state, h("span", { class: "dot failed" }), "No report");
    this.element.querySelector(".aside").replaceWith(
      h("p", { class: "problem", role: "alert" }, message, " ", h("a", { href: "#/research" }, "Back to research")),
    );
    for (const dot of this.trail.querySelectorAll(".working")) dot.className = "dot";
  }
}

function describe(message) {
  const known = [
    [/^Searching knowledge/, "Checking what it already knows"],
    [/^Planning|Generating focused|Planning continuation/, "Planning"],
    [/^Loading/, "Loading the earlier report"],
    [/^Analyzing/, "Looking for gaps"],
    [/^Synthesizing/, "Writing the report"],
    [/^Verifying report/, "Asking whether the report is complete"],
    [/^Verifying/, "Checking the report against its sources"],
    [/^Report incomplete/, "Looking further"],
  ];
  return known.find(([pattern]) => pattern.test(message))?.[1];
}

function findingRow(finding) {
  const summary = new CitedText();
  for (const source of finding.sources) summary.addSource(source);
  const read = finding.sources.length;
  const row = h(
    "details",
    {
      ontoggle: () => {
        if (row.open && !summary.text) summary.set(finding.summary);
      },
    },
    h(
      "summary",
      h("span", { class: finding.summary_failed || !read ? "dot" : "dot web" }),
      h("span", finding.sub_query),
      h("span", { class: "elapsed" }, read ? count(read, "source") : "nothing new"),
    ),
    summary.prose,
  );
  return h("li", row);
}

const changes = (list) =>
  h(
    "ul",
    { class: "changes" },
    list.map((change) =>
      h(
        "li",
        { class: change.type },
        h("h3", CHANGES[change.type]),
        h("p", { class: "past" }, change.past_finding),
        h("p", { class: "now" }, change.new_finding),
        change.explanation && h("p", { class: "why" }, change.explanation),
      ),
    ),
  );

const corrections = (issues) =>
  issues.length > 0 &&
  h(
    "ul",
    { class: "issues" },
    issues.map((issue) => h("li", h("q", issue.claim), " ", issue.explanation)),
  );

// --- A stored report --------------------------------------------------------------------------

export function reportView(page, { params: [slug] }) {
  page.classList.add("report-page");
  let observer;
  get(`/research/${encodeURIComponent(slug)}`)
    .then((research) => {
      document.title = `${research.query} · Pythia`;
      const contents = h("nav", { class: "contents", "aria-label": "Contents" });
      const text = new CitedText({
        onheadings: (headings) => {
          observer?.disconnect();
          const sections = headings.filter((x) => x.level > 1 && x.level < 4);
          if (sections.length < 3) return contents.replaceChildren();
          const top = Math.min(...sections.map((x) => x.level));
          const entries = sections
            .filter((x) => x.level === top)
            .map((x) => ({
              ...x,
              link: h(
                "a",
                {
                  href: location.hash,
                  onclick: (e) => {
                    e.preventDefault();
                    x.node.scrollIntoView({ behavior: "smooth", block: "start" });
                  },
                },
                x.title,
              ),
            }));
          contents.replaceChildren(h("ul", entries.map((x) => h("li", x.link))));
          observer = new IntersectionObserver(
            () => {
              const current = entries.findLast((x) => x.node.getBoundingClientRect().top < 160) ?? entries[0];
              for (const x of entries) x.link.classList.toggle("current", x === current);
            },
            { rootMargin: "0px 0px -60% 0px", threshold: [0, 1] },
          );
          for (const x of entries) observer.observe(x.node);
        },
      });
      for (const source of research.sources) text.addSource(source);
      // The report opens with its own title, and the page already has one.
      const report = research.report.replace(/^\s*# [^\n]*\n/, (title) => " ".repeat(title.length - 1) + "\n");
      text.set(report, research.grounding.claims);
      page.append(contents, article(research, text));
    })
    .catch((error) =>
      page.append(h("h1", "Report not found"), h("p", { class: "problem", role: "alert" }, error.message), h("a", { href: "#/research" }, "All research")),
    );
  return () => observer?.disconnect();
}

function article(research, text) {
  const { slug } = research;
  const [tone, verdict] = VERDICTS[research.verification_status] ?? VERDICTS.unchecked;
  const problem = h("p", { class: "problem", role: "alert", hidden: true });
  const begin = (path, body, label) =>
    startResearch(path, body, label).catch((error) => {
      problem.textContent = error.message;
      problem.hidden = false;
    });

  const rounds = Map.groupBy(research.findings, (f) => f.round_num);
  const markdown = () => `# ${research.query}\n\n${text.toMarkdown()}`;
  const refine = questionField({
    label: "Go deeper",
    placeholder: "Go deeper on one part of this",
    onsubmit: (directive) =>
      begin(`/research/refine/${encodeURIComponent(slug)}`, { directive }, directive),
  });

  return h(
    "article",
    { class: "turn" },
    h("h1", { class: research.query.length > 90 ? "question long" : "question" }, research.query),
    h(
      "p",
      { class: "state" },
      h("span", { class: `dot ${tone}` }),
      h("span", verdict),
      h(
        "span",
        { class: "with" },
        [
          `${text.order.length} of ${count(research.total_sources, "source")} cited`,
          count(research.rounds_used, "round"),
          duration(research.elapsed_ms),
          research.model_used,
          ago(research.created_at),
        ].join(" · "),
      ),
    ),
    research.verification_status !== "pass" &&
      research.verification_summary &&
      h("p", { class: "notice" }, research.verification_summary),
    h(
      "details",
      { class: "method" },
      h("summary", "How this was researched"),
      h(
        "ol",
        { class: "trail" },
        [...rounds].map(([number, findings]) =>
          h("li", h("h2", `Round ${number}`), h("ul", { class: "questions" }, findings.map(findingRow))),
        ),
      ),
    ),
    text.element,
    h(
      "div",
      { class: "after" },
      groundingLine(research.grounding, text),
      h(
        "div",
        { class: "actions" },
        copyButton(markdown),
        button("Save as Markdown", {
          icon: "save",
          onclick: () => {
            const url = URL.createObjectURL(new Blob([markdown()], { type: "text/markdown" }));
            h("a", { href: url, download: `${slug}.md` }).click();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
          },
        }),
        button("Look for what is missing", {
          icon: "follow",
          onclick: () => begin(`/research/continue/${encodeURIComponent(slug)}`, {}, research.query),
        }),
        button("Forget", {
          icon: "forget",
          onclick: async () => {
            if (!confirm("Forget this report and everything learned from it?")) return;
            await remove(`/research/${encodeURIComponent(slug)}`);
            location.hash = "#/research";
          },
        }),
      ),
      problem,
      uncitedList(text),
      h("section", { class: "refine" }, refine.element),
    ),
  );
}

