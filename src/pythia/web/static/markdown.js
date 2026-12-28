// Markdown to a small tree, and that tree to DOM nodes.
//
// Answers are written by a model that has just read strangers' web pages, so nothing here ever
// produces HTML: unknown syntax stays text and only http(s) links become links. Every inline node
// knows where it started in the source, which is how a sentence is matched to the check that the
// server ran on it.

import { h } from "./dom.js";

const BULLET = /^(\s*)([-*+]|\d{1,3}[.)])\s+/;
const HEADING = /^(#{1,6})\s+(.*?)\s*#*$/;
const RULE = /^\s*([-*_])(\s*\1){2,}\s*$/;
const TABLE_RULE = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
const INLINE = new RegExp(
  [
    "(?<code>`[^`\\n]+`)",
    "(?<cite>\\[\\d{1,3}(?:\\s*,\\s*\\d{1,3})*\\](?!\\())",
    "(?<link>\\[(?<label>[^\\]\\n]+)\\]\\((?<href>[^\\s)]+)\\))",
    "(?<strong>\\*\\*(?=\\S)(?<strongText>.+?\\S|\\S)\\*\\*|__(?=\\S)(?<strongText2>.+?\\S|\\S)__(?!\\w))",
    "(?<em>\\*(?=[^\\s*])(?<emText>[^*\\n]*[^\\s*])\\*|(?<!\\w)_(?=[^\\s_])(?<emText2>[^_\\n]*[^\\s_])_(?!\\w))",
  ].join("|"),
  "gs",
);

/** Parse inline markdown. `start` is the position of `text` in the whole document. */
export function parseInline(text, start = 0) {
  const nodes = [];
  let last = 0;
  const push = (value, at) => value && nodes.push({ type: "text", value, start: start + at });
  for (const match of text.matchAll(INLINE)) {
    const { groups: g, index } = match;
    const between = text.slice(last, index);
    if (g.cite && nodes.at(-1)?.type === "cite" && !between.trim()) {
      // [1][2] and [1] [2] are one citation of two sources.
      nodes.at(-1).ids.push(...g.cite.match(/\d+/g).map(Number));
      last = index + match[0].length;
      continue;
    }
    // A citation stays on the line of the word before it: no space, and a word joiner in its place.
    push(g.cite ? between.trimEnd() && `${between.trimEnd()}\u2060` : between, last);
    const at = start + index;
    if (g.code) nodes.push({ type: "code", value: g.code.slice(1, -1), start: at });
    else if (g.cite) nodes.push({ type: "cite", ids: g.cite.match(/\d+/g).map(Number), start: at });
    else if (g.link && /^https?:\/\//i.test(g.href)) {
      nodes.push({ type: "link", href: g.href, children: parseInline(g.label, at + 1), start: at });
    } else if (g.link) push(g.label, index + 1);
    else if (g.strong) {
      const inner = g.strongText ?? g.strongText2;
      nodes.push({ type: "strong", children: parseInline(inner, at + 2), start: at });
    } else {
      const inner = g.emText ?? g.emText2;
      nodes.push({ type: "em", children: parseInline(inner, at + 1), start: at });
    }
    last = index + match[0].length;
  }
  push(text.slice(last), last);
  return nodes;
}

function splitRow(line, start) {
  const cells = [];
  const body = line.replace(/\|\s*$/, "");
  let from = body.match(/^\s*\|?/)[0].length;
  for (let i = from; i <= body.length; i++) {
    if (i === body.length || (body[i] === "|" && body[i - 1] !== "\\")) {
      const raw = body.slice(from, i);
      const lead = raw.length - raw.trimStart().length;
      cells.push(parseInline(raw.trim(), start + from + lead));
      from = i + 1;
    }
  }
  return cells;
}

/** Parse a document into blocks. Safe to call on a half-streamed one. */
export function parse(source) {
  const lines = [];
  let offset = 0;
  for (const text of source.split("\n")) {
    lines.push({ text: text.replace(/\r$/, ""), start: offset });
    offset += text.length + 1;
  }
  return parseLines(lines);
}

function parseLines(lines) {
  const blocks = [];
  let i = 0;
  const blank = (n) => n >= lines.length || !lines[n].text.trim();
  const opensBlock = (n) => {
    const t = lines[n].text;
    return HEADING.test(t) || BULLET.test(t) || RULE.test(t) || /^\s*(```|~~~|>)/.test(t);
  };

  while (i < lines.length) {
    const { text, start } = lines[i];
    if (!text.trim()) {
      i++;
      continue;
    }

    const fence = text.match(/^\s*(```+|~~~+)\s*([\w+#.-]*)/);
    if (fence) {
      const body = [];
      for (i++; i < lines.length && !lines[i].text.trim().startsWith(fence[1]); i++) {
        body.push(lines[i].text);
      }
      i++;
      blocks.push({ type: "code", lang: fence[2], value: body.join("\n") });
      continue;
    }

    const heading = text.match(HEADING);
    if (heading) {
      const at = start + text.indexOf(heading[2], heading[1].length);
      blocks.push({ type: "heading", level: heading[1].length, children: parseInline(heading[2], at) });
      i++;
      continue;
    }

    if (RULE.test(text)) {
      blocks.push({ type: "rule" });
      i++;
      continue;
    }

    if (/^\s*>/.test(text)) {
      const quoted = [];
      for (; i < lines.length && /^\s*>/.test(lines[i].text); i++) {
        const prefix = lines[i].text.match(/^\s*>\s?/)[0].length;
        quoted.push({ text: lines[i].text.slice(prefix), start: lines[i].start + prefix });
      }
      blocks.push({ type: "quote", children: parseLines(quoted) });
      continue;
    }

    if (text.includes("|") && lines[i + 1] && TABLE_RULE.test(lines[i + 1].text)) {
      const head = splitRow(text, start);
      const rows = [];
      for (i += 2; !blank(i) && lines[i].text.includes("|"); i++) {
        rows.push(splitRow(lines[i].text, lines[i].start));
      }
      blocks.push({ type: "table", head, rows });
      continue;
    }

    if (BULLET.test(text)) {
      const [, indent, marker] = text.match(BULLET);
      const ordered = /\d/.test(marker);
      const items = [];
      while (i < lines.length) {
        const m = lines[i].text.match(BULLET);
        if (!m || m[1].length > indent.length + 1 || /\d/.test(m[2]) !== ordered) break;
        if (m[1].length < indent.length) break;
        const width = m[0].length;
        const item = [{ text: lines[i].text.slice(width), start: lines[i].start + width }];
        for (i++; i < lines.length; i++) {
          const line = lines[i];
          const lead = line.text.length - line.text.trimStart().length;
          if (!line.text.trim()) {
            // A blank line ends the item unless indented content follows it.
            const next = lines[i + 1];
            if (!next || !/^\s{2,}/.test(next.text)) break;
            item.push(line);
          } else if (lead > indent.length + 1) {
            const cut = Math.min(lead, width);
            item.push({ text: line.text.slice(cut), start: line.start + cut });
          } else if (opensBlock(i)) break;
          else item.push(line);
        }
        items.push(parseLines(item));
        // Items separated by a blank line still belong to one list.
        if (blank(i) && i + 1 < lines.length) {
          const next = lines[i + 1].text.match(BULLET);
          if (next && next[1].length === indent.length && /\d/.test(next[2]) === ordered) i++;
        }
      }
      blocks.push({ type: "list", ordered, start: ordered ? parseInt(marker, 10) : 1, items });
      continue;
    }

    const first = i;
    for (i++; i < lines.length && !blank(i) && !opensBlock(i); i++);
    const raw = lines.slice(first, i);
    // Lines of one paragraph are contiguous in the source unless a prefix was cut off them.
    const joined = raw.every((l, n) => !n || l.start === raw[n - 1].start + raw[n - 1].text.length + 1);
    const children = joined
      ? parseInline(raw.map((l) => l.text).join("\n"), raw[0].start)
      : raw.flatMap((l, n) => [
          ...(n ? [{ type: "text", value: " ", start: l.start }] : []),
          ...parseInline(l.text, l.start),
        ]);
    blocks.push({ type: "paragraph", children });
  }
  return blocks;
}

/** Break text nodes at sentence boundaries, then group nodes that belong to the same claim. */
function byClaim(nodes, claims) {
  const groups = [];
  const claimAt = (pos) => claims.findIndex((c) => pos >= c.start && pos < c.end);
  const add = (node, claim) => {
    const current = groups.at(-1);
    if (current && current.claim === claim) current.nodes.push(node);
    else groups.push({ claim, nodes: [node] });
  };
  for (const node of nodes) {
    if (node.type !== "text") {
      add(node, claimAt(node.start));
      continue;
    }
    let from = 0;
    while (from < node.value.length) {
      const at = node.start + from;
      const claim = claimAt(at);
      const limit =
        claim >= 0
          ? claims[claim].end
          : Math.min(...claims.filter((c) => c.start > at).map((c) => c.start), Infinity);
      const to = Math.min(node.value.length, limit - node.start);
      add({ ...node, value: node.value.slice(from, to), start: at }, claim);
      from = to;
    }
  }
  return groups;
}

/**
 * Render parsed blocks to DOM nodes.
 *
 * `cite(ids, claim)` returns the node for a citation. `claims` are the server's checked sentences,
 * each `{start, end, supported}`; a sentence inside one is wrapped in `span.claim`.
 */
export function render(blocks, { cite, claims = [], headingOffset = 1 }) {
  const inline = (nodes, claim) =>
    nodes.map((node) => {
      if (node.type === "text") return node.value;
      if (node.type === "code") return h("code", node.value);
      if (node.type === "cite") return cite(node.ids, claim);
      if (node.type === "link") {
        return h("a", { href: node.href, target: "_blank", rel: "noreferrer" }, inline(node.children, claim));
      }
      return h(node.type, inline(node.children, claim));
    });

  const prose = (nodes) =>
    byClaim(nodes, claims).flatMap(({ claim, nodes: group }) =>
      claim < 0
        ? inline(group, null)
        : [
            h(
              "span",
              { class: claims[claim].supported ? "claim" : "claim doubtful", "data-claim": claim },
              inline(group, claims[claim]),
            ),
          ],
    );

  const block = (node, tight = false) => {
    switch (node.type) {
      case "heading": {
        const level = Math.min(6, node.level + headingOffset);
        return h(`h${level}`, prose(node.children));
      }
      case "paragraph":
        return tight ? h("span", prose(node.children)) : h("p", prose(node.children));
      case "code":
        return h("pre", h("code", node.value));
      case "rule":
        return h("hr");
      case "quote":
        return h("blockquote", node.children.map((child) => block(child)));
      case "list":
        return h(
          node.ordered ? "ol" : "ul",
          node.ordered && node.start !== 1 ? { start: node.start } : {},
          node.items.map((item) => h("li", item.map((child) => block(child, true)))),
        );
      case "table":
        return h(
          "div",
          { class: "table" },
          h(
            "table",
            h("thead", h("tr", node.head.map((cell) => h("th", prose(cell))))),
            h("tbody", node.rows.map((row) => h("tr", row.map((cell) => h("td", prose(cell)))))),
          ),
        );
    }
  };
  return blocks.map((node) => block(node));
}

/** Plain text of inline nodes, for titles and tables of contents. */
export function plain(nodes) {
  return nodes
    .map((n) => (n.type === "cite" ? "" : (n.value ?? plain(n.children))))
    .join("")
    .trim();
}
