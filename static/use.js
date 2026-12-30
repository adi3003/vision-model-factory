// The page Use: ask the live model, and say if the answer was right.
const using = { answer: null };

async function askModel(file) {
  const form = new FormData();
  form.append("file", file);
  const reply = await (await callApi(`/api/projects/${factory.id}/predict`, { method: "POST", body: form })).json();
  const url = URL.createObjectURL(file), image = await loadImage(url), canvas = $("use-board"), counts = {};
  URL.revokeObjectURL(url);
  [canvas.width, canvas.height] = [reply.width, reply.height];
  canvas.hidden = false;
  drawBoxes(canvas, image, reply.things, (item) => `${item.name} ${percent(item.score)}`);
  reply.things.forEach((item) => { counts[item.name] = (counts[item.name] ?? 0) + 1; });
  const words = Object.entries(counts).map(([name, count]) => `${count} × ${name}`).join(", ") || "Nothing was found";
  $("use-text").textContent = `${words}. Model ${reply.model}, ${Math.round(reply.ms)} ms.${reply.doubt > 0.3 ? " The model is unsure about this photo." : ""}`;
  using.answer = reply.answer;
  $("use-verdict").hidden = false;
}

async function showUse() {
  await loadProject();
  $("use-address").textContent = `curl -F "file=@photo.jpg" ${location.origin}/api/projects/${factory.id}/predict`;
}

const judge = (verdict) => attempt(async () => {
  await sendJson("PATCH", `/api/answers/${using.answer}`, { verdict });
  $("use-verdict").hidden = true;
  await loadProject();
  setStatus("Thank you. This goes into the quality numbers.");
});
setupDrop("use-drop", (files) => attempt(() => askModel(files[0]), "The model is looking…"));
$("use-right").addEventListener("click", () => judge("right"));
$("use-wrong").addEventListener("click", () => judge("wrong"));
$("use-sample").addEventListener("click", () => attempt(async () => {
  const { photos } = await getJson(`/api/projects/${factory.id}/photos?side=test`);
  if (!photos.length) throw new Error("This project has no test photos yet.");
  const photo = photos[Math.floor(Math.random() * photos.length)];
  await askModel(new File([await (await callApi(`/api/photos/${photo.id}.jpg`)).blob()], photo.name, { type: "image/jpeg" }));
}, "The model is looking…"));
