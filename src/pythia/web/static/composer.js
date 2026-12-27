// The question field, on the home page and under every answer.

import { get } from "./api.js";
import { h, icon } from "./dom.js";

let models;

/** A textarea that submits on Enter and grows with its content. */
export function questionField({ placeholder, label, onsubmit, value = "", autofocus = false }) {
  const field = h("textarea", {
    rows: 1,
    placeholder,
    "aria-label": label,
    maxlength: 4000,
    enterkeyhint: "go",
    value,
  });
  const send = h("button", { type: "submit", class: "send", "aria-label": label }, icon("arrow"));
  const form = h("form", { class: "question-field" }, field, send);
  const grow = () => {
    field.style.height = "auto";
    field.style.height = `${field.scrollHeight}px`;
    send.disabled = !field.value.trim();
  };
  field.addEventListener("input", grow);
  field.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      form.requestSubmit();
    }
  });
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = field.value.trim();
    if (!text) return;
    onsubmit(text);
    field.value = "";
    grow();
  });
  requestAnimationFrame(() => {
    grow();
    if (autofocus) field.focus({ preventScroll: true });
  });
  return { element: form, field, grow };
}

/** Choose among the models the backend has. Hidden while there is nothing to choose. */
export function modelPicker(settings) {
  const select = h("select", {
    "aria-label": "Model",
    onchange: () => (settings.model = select.value === models.default ? "" : select.value),
  });
  const wrapper = h("label", { class: "model", hidden: true }, "Model", select);
  models ??= undefined;
  (models ? Promise.resolve(models) : get("/models"))
    .then((found) => {
      models = found;
      select.append(...found.models.map((name) => h("option", { value: name }, name)));
      select.value = found.models.includes(settings.model) ? settings.model : found.default;
      wrapper.hidden = found.models.length < 2;
    })
    .catch(() => {});
  return wrapper;
}

export const askLink = (question, { deep } = {}) =>
  `#/ask?q=${encodeURIComponent(question)}${deep ? "&deep=1" : ""}`;
