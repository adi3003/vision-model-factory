// The page Quality: how the live model works from day to day.
async function showQuality() {
  await loadProject();
  const reply = await getJson(`/api/projects/${factory.id}/quality`);
  const rows = reply.days.map((day) => ({ ...day, label: day.day.slice(5), score: day.score === null ? null : 100 * day.score }));
  $("quality-alerts").replaceChildren(reply.alerts.length ? makeTable(["Kind", "From", "To", "Model", "What happened"], reply.alerts.map((alert) => [alert.kind, alert.at, alert.ended || "now", alert.model_number, alert.text])) : make("p", { className: "soft", textContent: "No alerts. The factory compares the last photos with the test photos, watches the answers that people call wrong, and the time for an answer." }));
  drawChart($("quality-photos"), rows, [{ key: "photos", name: "Photos" }], { height: 150 });
  drawChart($("quality-score"), rows, [{ key: "score", name: "Average score" }], { kind: "line", unit: "%", height: 150 });
  drawChart($("quality-light"), rows, [{ key: "brightness", name: "Brightness (0 black, 255 white)" }], { kind: "line", height: 150 });
  drawChart($("quality-time"), rows, [{ key: "ms", name: "Time" }], { kind: "line", unit: "ms", height: 150 });
  $("quality-last").replaceChildren(reply.last.length ? makeTable(["Time", "Model", "Things", "Average score", "ms", "Judged"], reply.last.map((row) => [row.at, row.model_number, row.objects, percent(row.score), row.ms, row.verdict || "–"])) : make("p", { className: "soft", textContent: "The live model was not used yet." }));
  $("quality-csv").href = `/api/projects/${factory.id}/answers.csv`;
}
