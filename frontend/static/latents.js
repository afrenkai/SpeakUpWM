const latents = JSON.parse(document.querySelector("#latent-data").content.textContent);
const timeline = document.querySelector("#latent-step");
const timeLabel = document.querySelector("#latent-time");
const playButton = document.querySelector("#latent-play");
const audioContext = document.querySelector("#audio-latents").getContext("2d");
const audioReadouts = ["audio-left", "audio-right", "audio-spatial"].map((id) => document.getElementById(id));

const panels = Array.from(document.querySelectorAll(".video-latents"), (canvas, index) => {
  const context = canvas.getContext("2d");
  context.imageSmoothingQuality = "high";
  return {context, preview: latents.panels[index].preview_png, strip: null};
});
let playback = null;

async function loadVideoPreviews() {
  const results = await Promise.allSettled(panels.map(async (panel) => {
    const png = Uint8Array.from(atob(panel.preview), (byte) => byte.charCodeAt(0));
    panel.strip = await createImageBitmap(new Blob([png], {type: "image/png"}));
  }));
  drawVideo(Number(timeline.value));
  if (results.some((result) => result.status === "rejected")) {
    const message = document.createElement("p");
    message.setAttribute("role", "status");
    message.textContent = "Some forecast images could not be displayed.";
    playButton.after(message);
  }
}

function drawVideo(step) {
  for (const {context, strip} of panels) {
    if (!strip) continue;
    const size = strip.width;
    context.drawImage(strip, 0, step * size, size, size, 0, 0, context.canvas.width, context.canvas.height);
  }
}

function drawAudio(step) {
  const {width, height} = audioContext.canvas;
  const padding = 12;
  const steps = latents.audio_levels.length;
  const colors = ["#155981", "#a1490d", "#67419a"];
  const x = (index) => padding + index * (width - 2 * padding) / Math.max(steps - 1, 1);
  const y = (level) => height - padding - level * (height - 2 * padding) / (latents.audio_max || 1);
  audioContext.clearRect(0, 0, width, height);
  audioContext.strokeStyle = "#aaa";
  audioContext.lineWidth = 2;
  audioContext.strokeRect(padding, padding, width - 2 * padding, height - 2 * padding);
  audioContext.strokeStyle = "#555";
  audioContext.beginPath();
  audioContext.moveTo(x(step), padding);
  audioContext.lineTo(x(step), height - padding);
  audioContext.stroke();

  colors.forEach((color, channel) => {
    audioContext.strokeStyle = color;
    audioContext.fillStyle = color;
    audioContext.lineWidth = 3;
    audioContext.beginPath();
    audioContext.moveTo(x(0), y(latents.audio_levels[0][channel]));
    for (let index = 1; index < steps; index += 1) {
      audioContext.lineTo(x(index), y(latents.audio_levels[index][channel]));
    }
    audioContext.stroke();
    const selected = latents.audio_levels[step][channel];
    audioContext.beginPath();
    audioContext.arc(x(step), y(selected), 5, 0, 2 * Math.PI);
    audioContext.fill();
    audioReadouts[channel].textContent = selected.toFixed(3);
  });
}

function showStep() {
  const step = Number(timeline.value);
  const seconds = (step + 1) / latents.steps_per_second;
  timeLabel.textContent = `${step + 1} of ${latents.steps} · +${seconds.toFixed(2)} s`;
  drawVideo(step);
  drawAudio(step);
}

function stopPlayback() {
  clearInterval(playback);
  playback = null;
  playButton.textContent = "Play forecast";
}

playButton.addEventListener("click", () => {
  if (playback !== null) {
    stopPlayback();
    return;
  }
  if (timeline.value === timeline.max) {
    timeline.value = timeline.min;
    showStep();
  }
  playButton.textContent = "Pause forecast";
  playback = setInterval(() => {
    timeline.stepUp();
    showStep();
    if (timeline.value === timeline.max) stopPlayback();
  }, 1000 / latents.steps_per_second);
});

timeline.addEventListener("input", () => {
  stopPlayback();
  showStep();
});
showStep();
loadVideoPreviews();
