// The page Settings.
function settingInput(field) {
  if (field.kind === "yes/no") return make("input", { type: "checkbox", checked: field.value });
  const input = field.choices.length ? make("select", {}, ...field.choices.map((choice) => make("option", { value: choice, textContent: choice }))) : make("input", { type: "number", step: "any", min: field.low, max: field.high });
  input.value = field.value;
  return input;
}

async function showSettings() {
  const fields = await getJson("/api/settings"), inputs = new Map();
  const rows = fields.map((field) => {
    const input = settingInput(field);
    input.id = `setting-${field.name}`;
    inputs.set(field, input);
    const row = make("div", { className: "setting" }, make("label", { htmlFor: input.id, textContent: field.label }), input);
    if (field.help) row.append(make("small", { textContent: field.help }));
    return row;
  });
  const read = (field, input) => (field.kind === "yes/no" ? input.checked : field.kind === "number" ? (input.value === "" ? null : Number(input.value)) : input.value);
  const save = makeButton("Save", () => attempt(async () => {
    await sendJson("PUT", "/api/settings", Object.fromEntries([...inputs].map(([field, input]) => [field.name, read(field, input)])));
    setStatus("Saved. The new settings are used from now on.");
  }), false);
  $("settings").replaceChildren(make("div", { className: "card wide" }, make("h2", { textContent: "Settings" }), ...rows, make("div", { className: "row" }, save)));
}

