// The little of the DOM that dom.js touches, enough to look at what the renderer builds.

export class Node {
  constructor(tag, text) {
    Object.assign(this, { tag, text, attributes: {}, childNodes: [] });
  }
  append(...nodes) {
    this.childNodes.push(...nodes.map((n) => (n instanceof Node ? n : new Node(null, n))));
  }
  setAttribute(name, value) {
    this.attributes[name] = String(value);
  }
  addEventListener() {}
  get outer() {
    if (this.tag === null) return this.text;
    const attributes = Object.entries(this.attributes).map(([k, v]) => ` ${k}="${v}"`);
    return `<${this.tag}${attributes.join("")}>${this.childNodes.map((n) => n.outer).join("")}</${this.tag}>`;
  }
}

globalThis.Node = Node;
globalThis.document = {
  createElement: (tag) => new Node(tag),
  createElementNS: (_, tag) => new Node(tag),
  createTextNode: (text) => new Node(null, text),
};
