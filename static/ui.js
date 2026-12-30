// Small helpers for all parts of the page. No framework needed.
const $ = (id) => document.getElementById(id);

function setStatus(text, kind = "") {
  $("status").textContent = text;
  $("status").className = "status " + kind;
}

// Call the API and turn error replies into readable messages.
async function callApi(url, options) {
  const reply = await fetch(url, options);
  if (!reply.ok) {
    let message = "Something went wrong. Please try again.";
    try {
      const detail = (await reply.json()).detail;
      if (typeof detail === "string") message = detail;
    } catch { /* the reply was not JSON */ }
    throw new Error(message);
  }
  return reply;
}

const getJson = async (url) => (await callApi(url)).json();
const sendJson = async (method, url, body = {}) => (await callApi(url, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();

// Make an element. Text always goes in as text, never as HTML.
function make(tag, properties = {}, ...children) {
  const element = Object.assign(document.createElement(tag), properties);
  element.append(...children);
  return element;
}

function makeTable(titles, rows) {
  const head = make("tr", {}, ...titles.map((title) => make("th", { textContent: title })));
  const body = rows.map((row) => make("tr", {}, ...row.map((cell) => (cell instanceof Node ? make("td", {}, cell) : make("td", { textContent: cell ?? "–" })))));
  return make("div", { className: "scroll" }, make("table", {}, make("thead", {}, head), make("tbody", {}, ...body)));
}

const makeStats = (numbers) => make("div", { className: "stats" }, ...numbers.map(([value, name]) => make("div", {}, make("b", { textContent: value ?? "–" }), make("span", { textContent: name }))));

function makeButton(text, action, quiet = true) {
  const button = make("button", { type: "button", className: quiet ? "quiet" : "", textContent: text });
  button.addEventListener("click", action);
  return button;
}

// Run something from a click. A failure is shown in the status line and never lost.
async function attempt(action, busy = "") {
  try {
    if (busy) setStatus(busy, "busy");
    await action();
    if (busy) setStatus("");
  } catch (error) { setStatus(error.message, "error"); }
}

function setupTabs(pages) {
  const nav = $("tabs");
  nav.setAttribute("role", "tablist");
  pages.forEach(([id, title]) => {
    const button = make("button", { type: "button", textContent: title, id: `tab-${id}` });
    button.setAttribute("role", "tab");
    button.addEventListener("click", () => openTab(id));
    nav.append(button);
  });
  window.openTab = (id) => {
    pages.forEach(([other]) => {
      $(other).hidden = other !== id;
      $(`tab-${other}`).setAttribute("aria-selected", other === id);
    });
    setStatus("");
    attempt(pages.find(([other]) => other === id)[2]);
  };
  openTab(pages[0][0]);
}

const percent = (share, digits = 0) => (share === null || share === undefined ? "–" : `${(100 * share).toFixed(digits)}%`);

// Let the user pick files or drop them.
function setupDrop(id, onFiles) {
  const drop = $(id), input = drop.querySelector("input[type=file]");
  input.addEventListener("change", () => { const files = [...input.files]; input.value = ""; if (files.length) onFiles(files); });
  ["dragenter", "dragover"].forEach((name) => drop.addEventListener(name, (event) => { event.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((name) => drop.addEventListener(name, (event) => { event.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (event) => { if (event.dataTransfer.files.length) onFiles([...event.dataTransfer.files]); });
}

// Draw boxes on a photo. A colour alone is not enough, so every box also has its name.
const COLOURS = ["#ffc800", "#4cc3ff", "#ff7ac6", "#7ee081", "#ff9d4d", "#c8a2ff"];
function drawBoxes(canvas, image, boxes, nameOf, selected = null) {
  const pen = canvas.getContext("2d"), thick = Math.max(2, canvas.width / 400), size = Math.max(12, canvas.width / 55);
  pen.drawImage(image, 0, 0, canvas.width, canvas.height);
  pen.font = `600 ${size}px system-ui`;
  pen.textBaseline = "top";
  boxes.forEach((item, place) => {
    const [x1, y1, x2, y2] = item.box.map((value, i) => value * (i % 2 ? canvas.height : canvas.width)), text = nameOf(item);
    pen.lineWidth = place === selected ? 2 * thick : thick;
    pen.strokeStyle = pen.fillStyle = COLOURS[item.class % COLOURS.length];
    pen.setLineDash(item.suggested ? [4 * thick, 3 * thick] : []);
    pen.strokeRect(x1, y1, x2 - x1, y2 - y1);
    pen.setLineDash([]);
    pen.fillRect(x1 - thick / 2, y1 - size - 5, pen.measureText(text).width + 8, size + 5);
    pen.fillStyle = "#111";
    pen.fillText(text, x1 + 4, y1 - size - 2);
  });
}

const loadImage = (url) => new Promise((good, bad) => { const image = new Image(); image.onload = () => good(image); image.onerror = () => bad(new Error("The photo could not be loaded.")); image.src = url; });
