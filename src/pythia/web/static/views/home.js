import { get } from "../api.js";
import { settings } from "../app.js";
import { askLink, modelPicker, questionField } from "../composer.js";
import { ago, h } from "../dom.js";
import { startResearch } from "./research.js";

const MODES = {
  answer: {
    label: "Answer",
    hint: "One search, one cited answer, in seconds",
    placeholder: "Ask a question",
  },
  read: {
    label: "Read first",
    hint: "Reads the top pages in full before answering",
    placeholder: "Ask something worth reading for",
  },
  research: {
    label: "Research",
    hint: "Several rounds of searching and a checked report, in minutes",
    placeholder: "What should Pythia look into?",
  },
};

const EXAMPLES = [
  ["answer", "Why did the Bronze Age collapse?"],
  ["read", "What changed in Python 3.14?"],
  ["research", "Tradeoffs between RISC-V and ARM for edge AI"],
];

export function homeView(page) {
  let mode = sessionStorage.getItem("mode") || "answer";
  if (!MODES[mode]) mode = "answer";

  const problem = h("p", { class: "problem", role: "alert", hidden: true });
  const go = async (question, chosen = mode) => {
    if (chosen !== "research") {
      location.hash = askLink(question, { deep: chosen === "read" });
      return;
    }
    problem.hidden = true;
    try {
      await startResearch("/research", { query: question }, question);
    } catch (error) {
      problem.textContent = `Research did not start: ${error.message}`;
      problem.hidden = false;
      composer.field.value = question;
      composer.grow();
    }
  };

  const composer = questionField({
    label: "Ask",
    placeholder: MODES[mode].placeholder,
    autofocus: matchMedia("(hover: hover)").matches,
    onsubmit: (question) => go(question),
  });

  const hint = h("p", { class: "mode-hint", id: "mode-hint" });
  const modes = h(
    "fieldset",
    { class: "modes" },
    h("legend", { class: "hidden" }, "How to answer"),
    Object.entries(MODES).map(([key, { label }]) =>
      h(
        "label",
        h("input", {
          type: "radio",
          name: "mode",
          value: key,
          checked: key === mode,
          "aria-describedby": "mode-hint",
          onchange: () => choose(key),
        }),
        h("span", label),
      ),
    ),
  );
  const choose = (key) => {
    mode = key;
    sessionStorage.setItem("mode", key);
    hint.textContent = MODES[key].hint;
    composer.field.placeholder = MODES[key].placeholder;
  };
  choose(mode);

  const shelf = h("div", { class: "shelf" });
  page.classList.add("home");
  page.append(
    h("h1", { class: "hidden" }, "Ask Pythia"),
    h("section", { class: "composer" }, composer.element, h("div", { class: "options" }, modes, hint, modelPicker(settings)), problem),
    shelf,
    h(
      "footer",
      { class: "maxim" },
      h("span", { lang: "grc", class: "maxim-greek" }, "ΕΓΓΥΑ ΠΑΡΑ Δ’ ΑΤΑ"),
      h("span", "“Certainty brings ruin.” Carved at Delphi, where the first Pythia worked. So check the sources."),
    ),
  );

  const examples = () =>
    h(
      "section",
      h("h2", "Try one"),
      h(
        "ul",
        { class: "rows" },
        EXAMPLES.map(([key, question]) =>
          h(
            "li",
            h(
              "button",
              { type: "button", class: "row", onclick: () => go(question, key) },
              h("span", { class: "row-title" }, question),
              h("span", { class: "row-meta" }, MODES[key].label),
            ),
          ),
        ),
      ),
    );

  Promise.all([get("/history?limit=40"), get("/research?limit=5"), get("/runs")])
    .then(([history, sessions, running]) => {
      const recent = distinct(history.filter((r) => !r.query.startsWith("[research] "))).slice(0, 6);
      if (!recent.length && !sessions.length && !running.length) {
        shelf.replaceChildren(examples());
        return;
      }
      shelf.replaceChildren(
        ...[
          recent.length
            ? h(
                "section",
                h("h2", "Asked recently"),
                h("ul", { class: "rows" }, recent.map((item) => questionRow(item))),
              )
            : examples(),
          (sessions.length || running.length) &&
            h(
              "section",
              h("h2", "Research"),
              h(
                "ul",
                { class: "rows" },
                running.map((run) =>
                  h(
                    "li",
                    h(
                      "a",
                      { class: "row", href: `#/run/${run.id}` },
                      h("span", { class: "row-title" }, run.query),
                      h("span", { class: "row-meta web" }, "Running"),
                    ),
                  ),
                ),
                sessions.map((session) =>
                  h(
                    "li",
                    h(
                      "a",
                      { class: "row", href: `#/research/${session.slug}` },
                      h("span", { class: "row-title" }, session.query),
                      h("span", { class: "row-meta" }, `${session.total_sources} sources`),
                    ),
                  ),
                ),
              ),
            ),
        ].filter(Boolean),
      );
    })
    .catch(() => shelf.replaceChildren(examples()));
}

export function distinct(history) {
  const seen = new Set();
  return history.filter((item) => {
    const key = item.query.toLowerCase();
    return !seen.has(key) && seen.add(key);
  });
}

export const questionRow = (item) =>
  h(
    "li",
    h(
      "a",
      { class: "row", href: askLink(item.query) },
      h("span", { class: "row-title" }, item.query),
      h(
        "span",
        { class: "row-meta", title: new Date(item.created_at).toLocaleString() },
        ago(item.created_at),
      ),
    ),
  );
