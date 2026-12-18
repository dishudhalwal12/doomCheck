const SVG_NS = "http://www.w3.org/2000/svg";
export const DIAL_TICKS = 60;

export interface DialCounts {
  verified: number;
  misleading: number;
  flagged: number;
}

function tickColor(index: number, counts: DialCounts): string {
  const total = counts.verified + counts.misleading + counts.flagged;
  if (total <= 0) return "rgba(255, 255, 255, 0.18)";
  const scaled = ((index + 0.5) / DIAL_TICKS) * total;
  if (scaled < counts.verified) return "#6BBF73";
  if (scaled < counts.verified + counts.misleading) return "#B5A092";
  if (scaled < counts.verified + counts.misleading + counts.flagged) return "#E11D48";
  return "rgba(255, 255, 255, 0.18)";
}

/** Build (once) the 60 radial ticks; call renderDial to recolor by counts. */
export function buildDial(svg: SVGSVGElement): void {
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  const cx = 119;
  const cy = 119;
  for (let i = 0; i < DIAL_TICKS; i += 1) {
    const rect = document.createElementNS(SVG_NS, "rect");
    rect.setAttribute("class", "dial-tick");
    rect.setAttribute("x", String(cx - 2));
    rect.setAttribute("y", "8");
    rect.setAttribute("width", "4");
    rect.setAttribute("height", i % 5 === 0 ? "22" : "14");
    rect.setAttribute("rx", "2");
    rect.setAttribute("fill", "rgba(255, 255, 255, 0.18)");
    rect.setAttribute("transform", "rotate(" + String(i * 6) + " " + String(cx) + " " + String(cy) + ")");
    rect.style.animationDelay = String(i * 18) + "ms";
    svg.appendChild(rect);
  }
}

export function renderDial(svg: SVGSVGElement, counts: DialCounts): void {
  const ticks = svg.querySelectorAll(".dial-tick");
  ticks.forEach((node, index) => {
    if (node instanceof SVGRectElement) {
      node.setAttribute("fill", tickColor(index, counts));
    }
  });
}
