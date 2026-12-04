// Dashboard logic: send the chosen test or CSV to /api/predict and show the result.
const $ = (id) => document.getElementById(id);

async function predict(requestOptions) {
  const buttons = document.querySelectorAll("button");
  buttons.forEach((b) => (b.disabled = true));
  $("status").textContent = "Predicting and computing SHAP explanation...";
  try {
    const response = await fetch("/api/predict", { method: "POST", ...requestOptions });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Request failed");
    showResult(data);
    $("status").textContent = "";
  } catch (err) {
    $("status").textContent = "Error: " + err.message;
  } finally {
    buttons.forEach((b) => (b.disabled = false));
  }
}

function showResult(data) {
  $("result-title").textContent = data.title;
  $("badge").textContent = data.condition.toUpperCase();
  $("badge").className = "badge " + data.condition;
  $("confidence").textContent = (data.confidence * 100).toFixed(1) + "%";
  $("base-value").textContent = data.base_value.toFixed(3);

  const rows = data.top_features.map((f) => {
    const cls = f.shap >= 0 ? "up" : "down";
    return `<tr><td>${f.name}</td><td>${f.value.toPrecision(4)}</td>` +
           `<td class="${cls}">${f.shap >= 0 ? "+" : ""}${f.shap.toFixed(3)}</td>` +
           `<td class="${cls}">${f.direction}</td></tr>`;
  });
  $("top-features").innerHTML = rows.join("");

  showWhy(data.explanation);

  $("waterfall").src = "data:image/png;base64," + data.waterfall_png;
  $("signal-card").hidden = !data.signal_png;
  if (data.signal_png) $("signals").src = "data:image/png;base64," + data.signal_png;
  $("result").hidden = false;
}

// "Why do you say that?" card: plain-English explanation built on the server from the SHAP values.
function cell(text, className) {
  const td = document.createElement("td");
  td.textContent = text;
  if (className) td.className = className;
  return td;
}

function showWhy(why) {
  $("why-card").hidden = !why;
  if (!why) return;

  $("why-question").textContent = why.question;
  const actual = $("why-actual");
  actual.hidden = !why.actual;
  if (why.actual) {
    const verdict = why.actual.agrees ? "the model agrees" : "the model disagrees";
    actual.textContent = `The actual condition was ${why.actual.condition} (state ${why.actual.state}), ${verdict}.`;
    actual.className = "actual " + (why.actual.agrees ? "agree" : "disagree");
  }
  $("why-verdict").textContent = why.verdict;
  $("why-prob").textContent = why.probability_text;
  $("why-drivers-title").textContent = why.drivers_title;

  const body = $("why-drivers");
  body.replaceChildren();
  why.drivers.forEach((d) => {
    const tr = document.createElement("tr");
    const code = document.createElement("td");
    const c = document.createElement("code");
    c.textContent = d.feature;
    code.appendChild(c);
    tr.append(code, cell(d.meaning), cell((d.shap >= 0 ? "+" : "") + d.shap.toFixed(3), d.shap >= 0 ? "up" : "down"));
    body.appendChild(tr);
  });

  const summary = $("why-summary");
  summary.replaceChildren();
  why.summary.forEach((text) => {
    const p = document.createElement("p");
    p.textContent = text;
    summary.appendChild(p);
  });

  $("why-counter").hidden = !why.counter;
  if (why.counter) $("why-counter").textContent = why.counter;
  $("why-certainty").textContent = why.certainty;
  $("why-caveat").textContent = why.caveat;
}

$("predict-test").addEventListener("click", () =>
  predict({
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ test_id: Number($("test-select").value) }),
  })
);

$("predict-csv").addEventListener("click", () => {
  const file = $("csv-file").files[0];
  if (!file) {
    $("status").textContent = "Choose a CSV file first.";
    return;
  }
  const form = new FormData();
  form.append("file", file);
  predict({ body: form });
});