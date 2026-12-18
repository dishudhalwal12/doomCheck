const SVG_NS = "http://www.w3.org/2000/svg";

export interface ElAttrs {
  class?: string;
  id?: string;
  text?: string;
  type?: string;
  placeholder?: string;
  value?: string;
  href?: string;
  target?: string;
  rel?: string;
  src?: string;
  alt?: string;
  title?: string;
  role?: string;
  hidden?: boolean;
  dataset?: Record<string, string>;
  ariaLabel?: string;
}

export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs?: ElAttrs,
  children?: Array<Node | string>,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (attrs) {
    if (attrs.class) node.className = attrs.class;
    if (attrs.id) node.id = attrs.id;
    if (attrs.text !== undefined) node.textContent = attrs.text;
    if (attrs.type) node.setAttribute("type", attrs.type);
    if (attrs.placeholder) node.setAttribute("placeholder", attrs.placeholder);
    if (attrs.value !== undefined) node.setAttribute("value", attrs.value);
    if (attrs.href) node.setAttribute("href", attrs.href);
    if (attrs.target) node.setAttribute("target", attrs.target);
    if (attrs.rel) node.setAttribute("rel", attrs.rel);
    if (attrs.src) node.setAttribute("src", attrs.src);
    if (attrs.alt !== undefined) node.setAttribute("alt", attrs.alt);
    if (attrs.title) node.setAttribute("title", attrs.title);
    if (attrs.role) node.setAttribute("role", attrs.role);
    if (attrs.hidden) node.hidden = true;
    if (attrs.ariaLabel) node.setAttribute("aria-label", attrs.ariaLabel);
    if (attrs.dataset) {
      for (const [key, value] of Object.entries(attrs.dataset)) {
        node.dataset[key] = value;
      }
    }
  }
  if (children) {
    for (const child of children) {
      node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
    }
  }
  return node;
}

export function clearChildren(node: Element): void {
  while (node.firstChild) node.removeChild(node.firstChild);
}

export function svgEl(name: string, attrs?: Record<string, string>): SVGElement {
  const node = document.createElementNS(SVG_NS, name);
  if (attrs) {
    for (const [key, value] of Object.entries(attrs)) {
      node.setAttribute(key, value);
    }
  }
  return node;
}

export function onTap(node: HTMLElement, handler: () => void): void {
  node.addEventListener("click", (event) => {
    event.preventDefault();
    handler();
  });
}
