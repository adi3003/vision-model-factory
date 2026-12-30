// The page Photos: add photos, and see what the project has.
const photoList = { page: 1, pages: 1 };

async function addFiles(files) {
  const zip = files.find((file) => file.name.toLowerCase().endsWith(".zip")), form = new FormData();
  let report;
  if (zip) {
    form.append("file", zip);
    report = await (await callApi(`/api/projects/${factory.id}/archive`, { method: "POST", body: form })).json();
  } else {
    files.forEach((file) => form.append("files", file));
    form.append("together", $("together").checked);
    report = await (await callApi(`/api/projects/${factory.id}/photos`, { method: "POST", body: form })).json();
  }
  await showPhotos();
  const words = [`${report.added ?? 0} photos added`];
  if (report.form) words.push(`form: ${report.form}`);
  if (report.double) words.push(`${report.double} were already there`);
  if (report.moved) words.push(`${report.moved} moved to another side, because a similar photo is there`);
  if (report["not readable"]) words.push(`${report["not readable"]} could not be read`);
  if (report.refused?.length) words.push(...report.refused.slice(0, 3));
  return words.join(". ") + ".";
}

async function showPhotos() {
  await loadProject();
  const sides = Object.entries(factory.project.photos);
  $("photo-counts").replaceChildren(makeTable(["Side", "Labelled", "Not labelled"], sides.map(([side, count]) => [side, count.labelled, count.new])));
  $("class-counts").replaceChildren(factory.project.things.length ? makeTable(["Class", "train", "val", "test"], factory.project.things.map((row) => [row.name, row.train, row.val, row.test])) : make("p", { className: "soft", textContent: "No classes yet. Add the things that the model shall find." }));
  const query = new URLSearchParams({ state: $("photo-state").value, side: $("photo-side").value, page: photoList.page });
  const reply = await getJson(`/api/projects/${factory.id}/photos?${query}`);
  photoList.pages = reply.pages;
  $("gallery").replaceChildren(...reply.photos.map((photo) => {
    const button = make("button", { type: "button", title: photo.name }, make("img", { src: `/api/photos/${photo.id}.jpg?small=true`, alt: photo.name, loading: "lazy" }), make("span", { textContent: `${photo.side} · ${photo.state === "new" ? "not labelled" : "labelled"}` }));
    button.addEventListener("click", () => { labelling.wanted = photo.id; openTab("label"); });
    return button;
  }));
  $("page-number").textContent = `Page ${photoList.page} of ${reply.pages}, ${reply.total} photos`;
  $("page-back").disabled = photoList.page <= 1;
  $("page-on").disabled = photoList.page >= reply.pages;
}

const turnPage = (step) => attempt(async () => { photoList.page += step; await showPhotos(); });
setupDrop("photo-drop", (files) => attempt(async () => {
  setStatus("Adding the photos…", "busy");
  setStatus(await addFiles(files));
}));
["photo-state", "photo-side"].forEach((id) => $(id).addEventListener("change", () => { photoList.page = 1; attempt(showPhotos); }));
$("page-back").addEventListener("click", () => turnPage(-1));
$("page-on").addEventListener("click", () => turnPage(1));
$("add-class").addEventListener("click", () => attempt(async () => {
  await sendJson("POST", `/api/projects/${factory.id}/classes`, [$("class-name").value]);
  $("class-name").value = "";
  await showPhotos();
}));
