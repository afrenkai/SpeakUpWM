const clip = document.querySelector("#clip");
const startInput = document.querySelector("#clip-start");
const preview = document.querySelector("#preview");
const forecastOptions = document.querySelector("#forecast-options");
const demoButtons = document.querySelectorAll("[data-demo-src]");
const submittedUploadUrls = new WeakMap();
let uploadUrl = null;
let startWasDetected = false;

function releaseUploadPreview() {
  if (uploadUrl) URL.revokeObjectURL(uploadUrl);
  uploadUrl = null;
  if (startWasDetected) startInput.value = "";
  startWasDetected = false;
}

function selectDemo(selected) {
  forecastOptions.hidden = selected !== null;
  for (const button of demoButtons) {
    const active = button === selected;
    button.setAttribute("aria-pressed", String(active));
    document.getElementById(button.dataset.demoSettings).hidden = !active;
  }
}

for (const button of demoButtons) {
  button.addEventListener("click", () => {
    releaseUploadPreview();
    clip.value = "";
    selectDemo(button);
    preview.hidden = false;
    const {demoSrc, demoStart} = button.dataset;
    preview.src = Number(demoStart) > 0 ? `${demoSrc}#t=${demoStart}` : demoSrc;
    preview.play().catch(() => {
      // The player controls remain available when autoplay is blocked.
    });
  });
}

function showUploadPreview() {
  releaseUploadPreview();
  selectDemo(null);
  const file = clip.files[0];
  uploadUrl = file ? URL.createObjectURL(file) : null;
  preview.hidden = !uploadUrl;
  if (uploadUrl) preview.src = uploadUrl;
  else {
    preview.removeAttribute("src");
    preview.load();
  }
}

clip.addEventListener("change", showUploadPreview);
if (clip.files.length) showUploadPreview();

startInput.addEventListener("input", () => {
  startWasDetected = false;
});

clip.form.addEventListener("htmx:beforeRequest", ({detail}) => {
  submittedUploadUrls.set(detail.xhr, uploadUrl);
});

document.body.addEventListener("htmx:beforeSwap", ({detail}) => {
  if (detail.target?.id === "results" && detail.xhr.getResponseHeader("Content-Type")?.startsWith("text/html")) {
    detail.shouldSwap = true;
    const detectedStart = detail.xhr.getResponseHeader("X-SpeakUp-Start");
    if (
      detectedStart !== null &&
      uploadUrl &&
      submittedUploadUrls.get(detail.xhr) === uploadUrl &&
      startInput.value === ""
    ) {
      startInput.value = detectedStart;
      startWasDetected = true;
    }
  }
});

document.body.addEventListener("htmx:beforeRequest", (event) => {
  if (event.detail.elt.id === "results" && document.hidden) event.preventDefault();
});

document.body.addEventListener("htmx:responseError", ({detail}) => {
  if (detail.xhr.getResponseHeader("Content-Type")?.startsWith("text/html")) return;
  const status = document.querySelector("#run-status");
  if (status) {
    status.classList.add("error");
    status.textContent = detail.xhr.status === 401 || detail.xhr.status === 403
      ? "Reload the page to sign in again."
      : "Forecast unavailable. Try again.";
  }
});
