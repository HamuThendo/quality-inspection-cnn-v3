"use strict";
// Served by the API itself, so every request goes to the same origin.
// All text from files and responses is set with textContent, never as HTML.
const $ = (id) => document.getElementById(id);
const VERDICTS = {
  PASS: "No defect found.",
  FAIL: "Likely defective. Reject the product or check it by hand.",
  REVIEW: "The model cannot judge this photo. A person must decide.",
  DEMO: "Demo mode. No model ran, so this is not an inspection.",
};
const VIEWS = { overlay: "Overlay", original: "Original", heatmap: "Heatmap", comparison: "Side by side" };
let photo = null;
let history = [];

async function call(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The inspection service cannot be reached. Check that it is running.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok && path !== "/health") {
    throw new Error(body?.error?.message ?? `The service answered with error ${response.status}.`);
  }
  return body;
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function loadStatus() {
  try {
    const health = await call("/health");
    const banner = $("banner");
    if (health.status === "healthy") {
      $("status").textContent = "Model ready";
      showModel(await call("/model/info"));
    } else if (health.status === "demo") {
      $("status").textContent = "Demo mode";
      banner.textContent = "Demo mode: no model is loaded. Nothing shown here is an inspection result.";
      banner.className = "demo";
      banner.hidden = false;
    } else {
      $("status").textContent = "Model unavailable";
      banner.textContent = `Inspections are stopped because no model is loaded: ${health.detail}.`;
      banner.hidden = false;
    }
  } catch (error) {
    $("status").textContent = "Offline";
    $("banner").textContent = error.message;
    $("banner").hidden = false;
  }
}

function showModel(info) {
  const test = info.test_metrics;
  $("model-panel").hidden = false;
  if (!test) {
    $("model-text").textContent = "This model has not been evaluated on a test set. Do not rely on its decisions.";
    return;
  }
  const origin = test.synthetic ? "synthetic images, which say nothing about real products" : info.dataset;
  $("model-text").textContent =
    `Measured on ${test.images} photos of ${test.products} products kept out of training. Source: ${origin}. ` +
    "Results on other products or cameras will differ.";
  const rows = [
    ["Defects caught", "recall"],
    ["Defects wrongly passed", "false_acceptance_rate"],
    ["Good products wrongly rejected", "false_rejection_rate"],
  ];
  const percent = (value) => `${(value * 100).toFixed(1)}%`;
  for (const [label, key] of rows) {
    const [low, high] = test.confidence_intervals[key];
    const box = document.createElement("div");
    const value = element("dd", percent(test.metrics[key]));
    value.append(element("small", `95% interval ${percent(low)} to ${percent(high)}`));
    box.append(element("dt", label), value);
    $("model-metrics").append(box);
  }
}

function choosePhoto(file) {
  if (!file) return;
  photo = file;
  if ($("preview").src) URL.revokeObjectURL($("preview").src);
  $("preview").src = URL.createObjectURL(file);
  $("preview").alt = `Preview of ${file.name}`;
  $("preview").hidden = false;
  $("drop-text").textContent = file.name;
  $("inspect").disabled = false;
  $("single-message").textContent = "";
  // An old verdict must not sit next to a new photo.
  $("outcome").hidden = true;
  $("empty").hidden = false;
  $("empty").textContent = "This photo has not been inspected yet.";
}

function showResult(data) {
  $("empty").hidden = true;
  $("outcome").hidden = false;
  $("verdict").textContent = data.quality_status;
  $("verdict").className = data.quality_status;
  $("verdict-text").textContent = VERDICTS[data.quality_status];
  $("warnings").replaceChildren(...data.warnings.map((text) => element("li", text)));
  $("scale").hidden = data.probabilities === null;
  if (data.probabilities) {
    const score = data.probabilities.defective;
    $("fill").style.width = `${score}%`;
    $("mark").style.left = `${data.threshold}%`;
    $("scale-text").textContent = `Defect score ${score}%. The red line marks the ${data.threshold}% rejection limit.`;
  }
  const images = data.images ?? {};
  $("cam").hidden = !images.overlay;
  if (images.overlay) {
    $("cam-note").textContent = data.note;
    const show = (view) => {
      $("cam-image").src = `data:image/png;base64,${images[view]}`;
      for (const tab of $("cam-tabs").children) tab.setAttribute("aria-pressed", tab.dataset.view === view);
    };
    $("cam-tabs").replaceChildren(...Object.entries(VIEWS).map(([view, label]) => {
      const tab = element("button", label);
      tab.dataset.view = view;
      tab.addEventListener("click", () => show(view));
      return tab;
    }));
    show("overlay");
  }
  $("meta").textContent = `Model ${data.model_version}, ${data.inference_time_ms} ms, request ${data.request_id}`;
}

function remember(name, row) {
  history.unshift({
    time: new Date(),
    name,
    status: row.quality_status,
    score: row.probabilities?.defective ?? null,
    details: row.error ?? (row.warnings ?? []).join(" "),
    extra: row.extra ?? {},
  });
}

function drawHistory() {
  const empty = history.length === 0;
  $("history").hidden = empty;
  $("export").disabled = $("clear").disabled = empty;
  const count = (status) => history.filter((row) => row.status === status).length;
  $("totals").textContent = empty ? "Nothing inspected yet." : ["PASS", "FAIL", "REVIEW", "ERROR", "DEMO"]
    .filter((status) => count(status)).map((status) => `${count(status)} ${status}`).join(", ");
  $("history").tBodies[0].replaceChildren(...history.slice(0, 200).map((row) => {
    const line = document.createElement("tr");
    line.append(
      element("td", row.time.toLocaleTimeString()),
      element("td", row.name),
      element("td", row.status, row.status),
      element("td", row.score === null ? "" : `${row.score}%`),
      element("td", row.details),
    );
    return line;
  }));
}

async function busy(button, message, work) {
  const label = button.textContent;
  button.disabled = true;
  button.textContent = "Inspecting…";
  message.textContent = "";
  try {
    await work();
  } catch (error) {
    message.textContent = error.message;
  } finally {
    button.textContent = label;
    button.disabled = false;
    drawHistory();
  }
}

$("inspect").addEventListener("click", () => busy($("inspect"), $("single-message"), async () => {
  const current = photo;
  const form = new FormData();
  form.append("file", current);
  const data = await call($("use-cam").checked ? "/predict/gradcam" : "/predict", { method: "POST", body: form });
  remember(current.name, data);
  if (current === photo) showResult(data);
}));

$("run-batch").addEventListener("click", () => busy($("run-batch"), $("batch-message"), async () => {
  const form = new FormData();
  for (const file of $("batch-files").files) form.append("files", file);
  const manifest = $("batch-csv").files[0];
  if (manifest) form.append("manifest", manifest);
  const path = manifest ? "/predict/batch-csv?output=json" : "/predict/batch";
  const data = await call(path, { method: "POST", body: form });
  const known = ["filename", "quality_status", "predicted_class", "confidence", "error"];
  for (const row of data.results) {
    if (manifest) {
      row.extra = Object.fromEntries(Object.entries(row).filter(([key]) => !known.includes(key)));
      if (row.confidence !== null) {
        const score = row.predicted_class === "defective" ? row.confidence : 100 - row.confidence;
        row.probabilities = { defective: Number(score.toFixed(2)) };
      }
    }
    remember(row.filename, row);
  }
}));

$("export").addEventListener("click", () => {
  const extras = [...new Set(history.flatMap((row) => Object.keys(row.extra)))];
  const cell = (value) => {
    let text = String(value ?? "");
    if (/^[=+\-@\t\r]/.test(text)) text = `'${text}`;
    return `"${text.replaceAll('"', '""')}"`;
  };
  const lines = [["time", "filename", "quality_status", "defect_score_percent", "details", ...extras]];
  for (const row of history) {
    lines.push([row.time.toISOString(), row.name, row.status, row.score, row.details, ...extras.map((key) => row.extra[key])]);
  }
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([lines.map((line) => line.map(cell).join(",")).join("\r\n")], { type: "text/csv" }));
  link.download = "inspections.csv";
  link.click();
  URL.revokeObjectURL(link.href);
});

$("clear").addEventListener("click", () => { history = []; drawHistory(); });
$("file").addEventListener("change", (event) => choosePhoto(event.target.files[0]));
$("batch-files").addEventListener("change", (event) => { $("run-batch").disabled = event.target.files.length === 0; });
for (const type of ["dragover", "dragleave", "drop"]) {
  $("drop").addEventListener(type, (event) => {
    event.preventDefault();
    $("drop").classList.toggle("over", type === "dragover");
    if (type === "drop") choosePhoto(event.dataTransfer.files[0]);
  });
}
loadStatus();
