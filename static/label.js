// The page Label: draw boxes on a photo.
const labelling = { wanted: null, photo: null, image: null, boxes: [], class: 0, selected: null, start: null, timer: null };
const board = $("label-board");

const paint = () => drawBoxes(board, labelling.image, labelling.boxes, (item) => factory.project.classes[item.class], labelling.selected);

function showClasses() {
  $("label-classes").replaceChildren(...factory.project.classes.map((name, number) => makeButton(number < 9 ? `${number + 1} ${name}` : name, () => chooseClass(number), number !== labelling.class)));
}

function chooseClass(number) {
  if (number >= factory.project.classes.length) return;
  labelling.class = number;
  if (labelling.selected !== null) Object.assign(labelling.boxes[labelling.selected], { class: number, suggested: false });
  showClasses();
  if (labelling.image) paint();
}

async function openPhoto(number) {
  const photo = await getJson(`/api/photos/${number}`);
  const image = await loadImage(`/api/photos/${number}.jpg`);
  const boxes = photo.state === "new" ? photo.suggested.map((item) => ({ ...item, suggested: true })) : photo.boxes;
  Object.assign(labelling, { photo, image, boxes, selected: null, start: null });
  [board.width, board.height] = [photo.width, photo.height];
  board.hidden = false;
  $("label-title").textContent = `${photo.name} (${photo.side}, ${photo.state === "new" ? "not labelled" : "labelled"})`;
  paint();
}

async function showLabel() {
  await loadProject();
  if (labelling.class >= factory.project.classes.length) labelling.class = 0;
  showClasses();
  const number = labelling.wanted ?? (await getJson(`/api/projects/${factory.id}/next`)).photo;
  labelling.wanted = null;
  if (number) await openPhoto(number);
  else {
    Object.assign(labelling, { photo: null, image: null, boxes: [] });
    board.hidden = true;
    $("label-title").textContent = "All photos are labelled";
  }
  const work = factory.project.label_work;
  $("label-work").textContent = work ? `Suggestions in ${work.photos} photos so far: ${work.kept} were right, ${work.changed} were changed, ${work.deleted} were deleted, and ${work.added} boxes were missing.` : "";
  if (!factory.project.classes.length) setStatus("Add a class on the page Photos first, so that a box can have a name.");
  await watchSorting();
}

// Where on the photo is the mouse? From 0 to 1.
function placeOf(event) {
  const area = board.getBoundingClientRect();
  return [(event.clientX - area.left) / area.width, (event.clientY - area.top) / area.height].map((value) => Math.min(1, Math.max(0, value)));
}

board.addEventListener("pointerdown", (event) => {
  if (!labelling.image) return;
  board.setPointerCapture(event.pointerId);
  labelling.start = placeOf(event);
});
board.addEventListener("pointermove", (event) => {
  if (!labelling.start) return;
  const [x, y] = placeOf(event), [a, b] = labelling.start;
  labelling.draft = { class: labelling.class, box: [Math.min(a, x), Math.min(b, y), Math.max(a, x), Math.max(b, y)] };
  drawBoxes(board, labelling.image, [...labelling.boxes, labelling.draft], (item) => factory.project.classes[item.class] ?? "?");
});
board.addEventListener("pointerup", (event) => {
  if (!labelling.start) return;
  const draft = labelling.draft, isBox = draft && draft.box[2] - draft.box[0] > 0.005 && draft.box[3] - draft.box[1] > 0.005;
  if (isBox && factory.project.classes.length) {
    labelling.boxes.push(draft);
    labelling.selected = labelling.boxes.length - 1;
  } else {                                   // a click: select the smallest box at this place
    const [x, y] = placeOf(event), area = ({ box }) => (box[2] - box[0]) * (box[3] - box[1]);
    const here = labelling.boxes.filter(({ box }) => box[0] <= x && x <= box[2] && box[1] <= y && y <= box[3]).sort((a, b) => area(a) - area(b));
    labelling.selected = here.length ? labelling.boxes.indexOf(here[0]) : null;
  }
  Object.assign(labelling, { start: null, draft: null });
  paint();
});

board.addEventListener("pointercancel", () => Object.assign(labelling, { start: null, draft: null }));

function deleteBox() {
  if (labelling.selected === null) return;
  labelling.boxes.splice(labelling.selected, 1);
  labelling.selected = null;
  paint();
}

async function saveAndNext() {
  if (!labelling.photo) return;
  await sendJson("PUT", `/api/photos/${labelling.photo.id}/labels`, labelling.boxes.map((item) => ({ class: item.class, box: item.box })));
  await showLabel();
  setStatus("Saved.");
}

async function watchSorting() {
  clearTimeout(labelling.timer);
  const state = await getJson(`/api/projects/${factory.id}/sort`);
  $("label-sort").disabled = state.running;
  $("label-sort").textContent = state.running ? `Looking at photo ${state.done} of ${state.all}…` : "Sort new photos: difficult ones first";
  if (state.problem) setStatus(state.problem, "error");
  if (state.running && !$("label").hidden) labelling.timer = setTimeout(() => attempt(watchSorting), 1000);
}

$("label-delete").addEventListener("click", deleteBox);
$("label-save").addEventListener("click", () => attempt(saveAndNext));
$("label-suggest").addEventListener("click", () => attempt(async () => {
  if (!labelling.photo) return;
  const photo = await sendJson("POST", `/api/photos/${labelling.photo.id}/suggest`);
  if (photo.state !== "new") return setStatus("This photo already has labels from a person.");
  labelling.boxes = photo.suggested.map((item) => ({ ...item, suggested: true }));
  labelling.selected = null;
  paint();
  setStatus(`${photo.suggested.length} boxes suggested.`);
}));
$("label-remove").addEventListener("click", () => attempt(async () => {
  if (!labelling.photo || !confirm("Remove this photo from the project?")) return;
  await callApi(`/api/photos/${labelling.photo.id}`, { method: "DELETE" });
  await showLabel();
}));
$("label-sort").addEventListener("click", () => attempt(async () => { await sendJson("POST", `/api/projects/${factory.id}/sort`); await watchSorting(); }));
document.addEventListener("keydown", (event) => {
  if ($("label").hidden || event.target.matches("input, select, textarea")) return;
  if (/^[1-9]$/.test(event.key)) chooseClass(Number(event.key) - 1);
  else if (event.key === "Delete" || event.key === "Backspace") deleteBox();
  else if (event.key === "Enter" && !event.target.matches("button")) attempt(saveAndNext);
});
