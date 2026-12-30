// The page Models: start a training, follow it, and compare the results.
const models = { timer: null };
const VERDICTS = { better: "surely better", worse: "surely worse", "not clear": "the difference could be luck" };

function trainingBox(model) {
  const { stage = "waiting", epoch = 0, epochs, rounds = [] } = model.progress;
  const words = { waiting: "Waiting…", preparing: "Preparing the photos…", training: `Round ${epoch} of at most ${epochs}`, testing: "Testing with photos that the model has never seen…" };
  const chart = make("div");
  drawChart(chart, rounds.map((round) => ({ label: round.epoch, map50: 100 * round.map50 })), [{ key: "map50", name: "AP50 on the val photos" }], { kind: "line", unit: "%", height: 150 });
  return make("div", {}, make("p", { textContent: `Model ${model.number}: ${words[stage]}` }), make("progress", { max: epochs ?? 1, value: epoch }), ...(rounds.length ? [chart] : []),
    make("div", { className: "row" }, makeButton("Stop", () => attempt(async () => { await sendJson("POST", `/api/models/${model.id}/stop`); await showModels(); }))));
}

function modelBox(model) {
  const box = make("div", { className: "model" }, make("h3", {}, `Model ${model.number}`, ...(model.live ? [make("span", { className: "tag", textContent: "live" })] : model.state === "ready" ? [] : [make("span", { className: "tag bad", textContent: model.state })])));
  const buttons = make("div", { className: "row" }), { test, compare, limit } = model.result;
  if (test) {
    box.append(makeStats([[percent(test.recall, 1), "of the things found"], [percent(test.precision, 1), "of the answers right"], [percent(test.f1, 1), "F1, both together"], [percent(test.map50, 1), "AP50"]]));
    box.append(make("p", { className: "soft", textContent: `Test with ${test.photos} photos and ${test.things} things. An answer needs a score of ${limit}. Trained from ${model.options.start}${model.result.rounds ? ` in ${model.result.rounds} rounds` : ""}${model.result.seconds ? `, ${Math.ceil(model.result.seconds / 60)} minutes on ${model.result.device}` : ""}.` }));
    if (compare) box.append(make("p", { textContent: `Compared with model ${compare.with} on the same photos: ${VERDICTS[compare.verdict]}. F1 changed by ${(100 * (compare.new_f1 - compare.old_f1)).toFixed(1)} points (95% range: ${(100 * compare.low).toFixed(1)} to ${(100 * compare.high).toFixed(1)}).` }));
    box.append(make("details", {}, make("summary", { textContent: "Every class" }), makeTable(["Class", "Things", "Found", "Right", "AP50"], test.by_class.map((row) => [row.name, row.things, percent(row.recall, 1), percent(row.precision, 1), percent(row.ap50, 1)]))));
    if (model.result.worst?.length) {
      const pictures = model.result.worst.filter((one) => one.photo).map((one) => {
        const button = make("button", { type: "button" }, make("img", { src: `/api/photos/${one.photo}.jpg?small=true`, alt: `Photo ${one.photo}`, loading: "lazy" }), make("span", { textContent: `${one.wrong} wrong, ${one.missed} missed` }));
        button.addEventListener("click", () => { labelling.wanted = one.photo; openTab("label"); });
        return button;
      });
      if (pictures.length) box.append(make("details", {}, make("summary", { textContent: "Photos with most mistakes. Please check their labels, sometimes the label is wrong" }), make("div", { className: "gallery" }, ...pictures)));
    }
    if (!model.live) buttons.append(makeButton("Use this model", () => attempt(async () => { await sendJson("POST", `/api/models/${model.id}/live`); await showModels(); })));
    buttons.append(make("a", { className: "button quiet", href: `/api/models/${model.id}/weights`, textContent: "Download" }));
  } else {
    box.append(make("p", { textContent: model.message }));
    buttons.append(make("a", { className: "button quiet", href: `/api/models/${model.id}/log`, target: "_blank", textContent: "Show the log" }));
  }
  box.append(buttons);
  return box;
}

async function showModels() {
  clearTimeout(models.timer);
  await loadProject();
  const list = await getJson(`/api/projects/${factory.id}/models`), versions = await getJson(`/api/projects/${factory.id}/versions`);
  const busy = list.filter((model) => ["waiting", "training"].includes(model.state)), done = list.filter((model) => !busy.includes(model));
  $("train").disabled = busy.length > 0;
  $("training").replaceChildren(...busy.map(trainingBox));
  if (!models.shown || models.shown !== JSON.stringify([factory.id, done])) {       // do not close the open details every second
    models.shown = JSON.stringify([factory.id, done]);
    const tested = done.filter((model) => model.result.test).reverse();
    if (tested.length > 1) drawChart($("model-chart"), tested.map((model) => ({ label: `Model ${model.number}`, f1: 100 * model.result.test.f1 })), [{ key: "f1", name: "F1 on the test photos" }], { unit: "%", height: 160 });
    else $("model-chart").replaceChildren();
    $("model-list").replaceChildren(...(done.length ? done.map(modelBox) : [make("p", { className: "soft", textContent: "No model yet." })]));
  }
  $("version-list").replaceChildren(versions.length ? makeTable(["Version", "Time", "Train", "Val", "Test", "Fingerprint", ""], versions.map((version) => [version.number, version.created, version.summary.photos.train, version.summary.photos.val, version.summary.photos.test, version.hash, make("a", { href: `/api/versions/${version.id}.zip`, textContent: "Download (YOLO)" })])) : make("p", { className: "soft", textContent: "The first training makes the first version." }));
  if (busy.length && !$("models").hidden) models.timer = setTimeout(() => attempt(showModels), 1500);
}

$("train").addEventListener("click", () => attempt(async () => { await sendJson("POST", `/api/projects/${factory.id}/train`); await showModels(); }));
