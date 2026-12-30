// Small charts without a library: bars or a line, with a tooltip and a table of the same numbers.
const SVG = "http://www.w3.org/2000/svg";

function shape(tag, attributes, parent, text) {
  const element = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  if (text !== undefined) element.textContent = text;
  parent.append(element);
  return element;
}

// The end of the axis: the next round number, such as 1, 2, 5, 10, 20, 50.
function roundUp(value) {
  if (value <= 0) return 1;
  const power = 10 ** Math.floor(Math.log10(value));
  return [1, 2, 5, 10].map((step) => step * power).find((step) => step >= value);
}

const readable = (value) => (value === null || value === undefined ? "–" : Number(value.toFixed(2)).toLocaleString("en"));

// rows: [{label: "09:00", in: 4, out: 2}, ...]   series: [{key: "in", name: "In"}, ...], at most two of them
function drawChart(box, rows, series, { kind = "bars", unit = "", height = 190 } = {}) {
  box.replaceChildren();
  if (!rows.length) { box.append(make("p", { className: "soft", textContent: "No numbers for this time." })); return; }
  if (series.length > 1) {
    const legend = make("div", { className: "legend" });
    series.forEach((one, i) => {
      const mark = make("i");
      mark.style.background = `var(--series-${i + 1})`;
      legend.append(make("span", {}, mark, one.name));
    });
    box.append(legend);
  }
  const holder = make("div", { className: "chart" });
  box.append(holder);
  const tip = make("div", { className: "tip", hidden: true });

  const paint = () => {
    const width = Math.max(260, holder.clientWidth), left = 44, bottom = 24, top = 10;
    const highest = roundUp(Math.max(...rows.flatMap((row) => series.map((one) => row[one.key] ?? 0))));
    const y = (value) => top + (height - top - bottom) * (1 - value / highest);
    const slot = (width - left) / rows.length;
    const svg = document.createElementNS(SVG, "svg");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("height", height);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", `${series.map((one) => one.name).join(" and ")}. The table below has the numbers.`);
    for (const part of [0, 0.5, 1]) {
      shape("line", { x1: left, x2: width, y1: y(highest * part), y2: y(highest * part), stroke: part ? "var(--grid)" : "var(--axis)" }, svg);
      shape("text", { x: left - 8, y: y(highest * part) + 4, "text-anchor": "end" }, svg, readable(highest * part));
    }
    const everyLabel = Math.ceil(56 / slot);
    rows.forEach((row, i) => {
      if (i % everyLabel === 0) shape("text", { x: left + slot * (i + 0.5), y: height - 6, "text-anchor": "middle" }, svg, row.label);
    });
    series.forEach((one, s) => {
      const colour = `var(--series-${s + 1})`;
      if (kind === "line") {
        const points = rows.map((row, i) => [left + slot * (i + 0.5), row[one.key]]).filter((point) => point[1] !== null && point[1] !== undefined);
        shape("polyline", { points: points.map(([x, value]) => `${x},${y(value)}`).join(" "), fill: "none", stroke: colour, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
        if (points.length <= 40) points.forEach(([x, value]) => shape("circle", { cx: x, cy: y(value), r: 4, fill: colour, stroke: "var(--card)", "stroke-width": 2 }, svg));
        return;
      }
      const thick = Math.max(1, Math.min(24, (slot * 0.7 - 2 * (series.length - 1)) / series.length));
      rows.forEach((row, i) => {
        const value = row[one.key];
        if (!value) return;
        const x = left + slot * (i + 0.5) - (thick * series.length + 2 * (series.length - 1)) / 2 + s * (thick + 2);
        const r = Math.min(4, thick / 2, y(0) - y(value));
        shape("path", { d: `M${x},${y(0)}V${y(value) + r}Q${x},${y(value)} ${x + r},${y(value)}H${x + thick - r}Q${x + thick},${y(value)} ${x + thick},${y(value) + r}V${y(0)}Z`, fill: colour }, svg);
      });
    });
    // One wide invisible area per row, so the tooltip is easy to reach.
    rows.forEach((row, i) => {
      const area = shape("rect", { x: left + slot * i, y: 0, width: slot, height, fill: "transparent" }, svg);
      area.addEventListener("pointerenter", () => {
        tip.replaceChildren(make("b", { textContent: row.label }), ...series.map((one) => make("div", { textContent: `${one.name}: ${readable(row[one.key])}${unit && " " + unit}` })));
        tip.hidden = false;
        tip.style.left = `${Math.min(left + slot * (i + 0.5), width - 150)}px`;
        tip.style.top = "0px";
      });
      area.addEventListener("pointerleave", () => { tip.hidden = true; });
    });
    holder.replaceChildren(svg, tip);
  };
  paint();
  let lastWidth = holder.clientWidth;
  new ResizeObserver(() => { if (holder.isConnected && Math.abs(holder.clientWidth - lastWidth) > 4) { lastWidth = holder.clientWidth; paint(); } }).observe(holder);

  const table = makeTable(["", ...series.map((one) => one.name + (unit && ` (${unit})`))], rows.map((row) => [row.label, ...series.map((one) => readable(row[one.key]))]));
  box.append(make("details", {}, make("summary", { textContent: "Show as a table" }), table));
}
