const PAGES = [
  ["/", "Home"],
  ["/analyzer", "Analyzer"],
  ["/categories", "Categories"],
  ["/dashboard", "Dashboard"],
  ["/comparison", "Models"],
  ["/methodology", "Methodology"],
];

const CLASS_COLORS = {
  "Bank Account": "#22d3ee",
  "Credit Card": "#8b5cf6",
  "Credit Reporting": "#fbbf24",
  "Debt Collection": "#f472b6",
};

const MODEL_NAMES = {
  svm: "SVM",
  lstm: "LSTM",
  logistic_regression: "Logistic Regression",
  fasttext: "FastText",
  naive_bayes: "Naive Bayes",
};

function esc(text) {
  return String(text).replace(/[&<>"']/g, function (c) {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
  });
}

function pct(value, digits) {
  return (value * 100).toFixed(digits === undefined ? 1 : digits) + "%";
}

function modelName(key) {
  return MODEL_NAMES[key] || key;
}

function classColor(name) {
  return CLASS_COLORS[name] || "#8b5cf6";
}

function tag(name) {
  return '<span class="tag" style="--c:' + classColor(name) + '">' + esc(name) + "</span>";
}

async function getJSON(url) {
  const res = await fetch(url);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || "Request failed");
  }
  return data;
}

// One animated horizontal bar: label on the left, value on the right
function bar(label, value, max, color, text) {
  return (
    '<div class="bar-row"><span class="bar-label">' + esc(label) + "</span>" +
    '<div class="bar-track"><div class="bar-fill" data-w="' + ((value / max) * 100).toFixed(1) +
    '" style="--c:' + color + '"></div></div>' +
    '<span class="bar-value">' + text + "</span></div>"
  );
}

// A bar with the label above it (good for long names)
function issueBar(label, value, max, color) {
  return (
    '<div class="issue"><div class="issue-top"><span>' + esc(label) + "</span><span>" +
    value.toLocaleString() + "</span></div>" +
    '<div class="bar-track"><div class="bar-fill" data-w="' + ((value / max) * 100).toFixed(1) +
    '" style="--c:' + color + '"></div></div></div>'
  );
}

function animateBars() {
  setTimeout(function () {
    document.querySelectorAll(".bar-fill[data-w]").forEach(function (el) {
      el.style.width = el.dataset.w + "%";
    });
  }, 50);
}

function renderLayout() {
  const path = location.pathname.replace(/\/$/, "") || "/";
  const links = PAGES.map(function (p) {
    return '<a href="' + p[0] + '" class="' + (p[0] === path ? "active" : "") + '">' + p[1] + "</a>";
  }).join("");

  document.getElementById("nav").innerHTML =
    '<div class="nav-inner"><a class="brand" href="/"><span class="dot"></span>Voice of the Customer</a><nav>' +
    links + "</nav></div>";

  document.getElementById("footer").textContent =
    "Voice of the Customer · NLP graduation project · Data: CFPB Consumer Complaint Database";
}

function setupCharts() {
  if (!window.Chart) return;
  Chart.defaults.color = "#9aa6c4";
  Chart.defaults.borderColor = "rgba(255,255,255,0.08)";
  Chart.defaults.font.family = '"Segoe UI", sans-serif';
}

renderLayout();
setupCharts();
