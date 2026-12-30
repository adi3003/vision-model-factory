// The chosen project, and the start of the page. Loaded last, when all parts are known.
const factory = { id: null, project: null, open: "photos" };

async function loadProject() {
  factory.project = await getJson(`/api/projects/${factory.id}`);
  $("open-alerts").replaceChildren(...factory.project.alerts.map((alert) => make("p", { className: "warning", textContent: `${alert.kind}: ${alert.text}` })));
}

async function loadProjects(wanted = factory.id) {
  const projects = await getJson("/api/projects");
  $("project").replaceChildren(...projects.map((project) => make("option", { value: project.id, textContent: project.name })));
  factory.id = projects.find((project) => project.id === Number(wanted))?.id ?? projects[0]?.id ?? null;
  $("project").value = factory.id ?? "";
  $("no-project").hidden = factory.id !== null;
  $("delete-project").disabled = factory.id === null;
  $("open-alerts").replaceChildren();
  openTab(factory.open);
}

// Without a project there is nothing to show, except the settings.
const withProject = (id, show) => async () => {
  factory.open = id;
  if (factory.id === null) $(id).hidden = true;
  else await show();
};

$("project").addEventListener("change", () => attempt(() => { photoList.page = 1; return loadProjects($("project").value); }));
$("load-sample").addEventListener("click", () => attempt(async () => loadProjects((await sendJson("POST", "/api/sample")).id), "Loading the sample…"));
$("new-project").addEventListener("click", () => attempt(async () => {
  const name = prompt("Name of the project");
  if (!name) return;
  const classes = prompt("What shall the model find? Write the names with commas between them, for example: screw, nut");
  await loadProjects((await sendJson("POST", "/api/projects", { name, classes: (classes ?? "").split(",") })).id);
}));
$("delete-project").addEventListener("click", () => attempt(async () => {
  if (!confirm(`Delete ${factory.project.name} with all its photos, labels and models?`)) return;
  await callApi(`/api/projects/${factory.id}`, { method: "DELETE" });
  await loadProjects(null);
}));

setupTabs([["photos", "Photos", withProject("photos", showPhotos)], ["label", "Label", withProject("label", showLabel)], ["models", "Models", withProject("models", showModels)], ["use", "Use", withProject("use", showUse)], ["quality", "Quality", withProject("quality", showQuality)], ["settings", "Settings", showSettings]]);
attempt(loadProjects);
