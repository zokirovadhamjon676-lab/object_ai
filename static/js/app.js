
const fileInput = document.getElementById("fileInput");
const fileMeta = document.getElementById("fileMeta");
const uploadBtn = document.getElementById("uploadBtn");
const detectBtn = document.getElementById("detectBtn");
const cameraStartBtn = document.getElementById("cameraStartBtn");
const cameraPauseBtn = document.getElementById("cameraPauseBtn");
const cameraResumeBtn = document.getElementById("cameraResumeBtn");
const cameraStopBtn = document.getElementById("cameraStopBtn");
const trackingBtn = document.getElementById("trackingBtn");
const modelInfo = document.getElementById("modelInfo");
const notice = document.getElementById("notice");
const summaryBox = document.getElementById("summaryBox");
const downloadLink = document.getElementById("downloadLink");
const progressWrap = document.getElementById("progressWrap");
const progressFill = document.getElementById("progressFill");
const progressText = document.getElementById("progressText");

const originalImage = document.getElementById("originalImage");
const originalVideo = document.getElementById("originalVideo");
const resultImage = document.getElementById("resultImage");
const resultVideoStream = document.getElementById("resultVideoStream");
const cameraStream = document.getElementById("cameraStream");
const originalPlaceholder = document.getElementById("originalPlaceholder");
const resultPlaceholder = document.getElementById("resultPlaceholder");

const tabs = document.querySelectorAll(".tab");
const originalPane = document.getElementById("originalPane");
const resultPane = document.getElementById("resultPane");

let selectedFile = null;
let uploadId = null;
let uploadedType = null;
let trackingEnabled = true;
let currentJobId = null;

function setNotice(text) {
  notice.textContent = text;
}

function hideAllMedia() {
  [originalImage, originalVideo, resultImage, resultVideoStream, cameraStream].forEach(el => {
    el.classList.add("hidden");
    if (el.tagName === "VIDEO") {
      el.pause();
      el.removeAttribute("src");
      el.load();
    } else if (el.tagName === "IMG") {
      el.removeAttribute("src");
    }
  });
}

function resetResultOnly() {
  [resultImage, resultVideoStream, cameraStream].forEach(el => {
    el.classList.add("hidden");
    if (el.tagName === "IMG") el.removeAttribute("src");
  });
  resultPlaceholder.classList.remove("hidden");
  downloadLink.classList.add("hidden");
  currentJobId = null;
}

function setSummary(data) {
  summaryBox.textContent = JSON.stringify(data, null, 2);
}

function showTab(name) {
  tabs.forEach(btn => btn.classList.toggle("active", btn.dataset.tab === name));
  originalPane.classList.toggle("active", name === "original");
  resultPane.classList.toggle("active", name === "result");
}

tabs.forEach(btn => btn.addEventListener("click", () => showTab(btn.dataset.tab)));

fileInput.addEventListener("change", () => {
  selectedFile = fileInput.files[0] || null;
  uploadId = null;
  uploadedType = null;
  resetResultOnly();
  hideAllMedia();
  originalPlaceholder.classList.remove("hidden");

  if (!selectedFile) {
    fileMeta.textContent = "Hech qanday fayl tanlanmagan";
    return;
  }

  fileMeta.textContent = `${selectedFile.name} • ${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB`;

  const objectUrl = URL.createObjectURL(selectedFile);
  if (selectedFile.type.startsWith("image/")) {
    originalImage.src = objectUrl;
    originalImage.classList.remove("hidden");
  } else if (selectedFile.type.startsWith("video/")) {
    originalVideo.src = objectUrl;
    originalVideo.classList.remove("hidden");
  }
  originalPlaceholder.classList.add("hidden");
  showTab("original");
  setNotice("Fayl tanlandi");
});

async function loadModelInfo() {
  const res = await fetch("/api/model-info");
  const data = await res.json();
  modelInfo.textContent = data.message || "Model ma'lumoti topilmadi";
}

uploadBtn.addEventListener("click", async () => {
  if (!selectedFile) {
    setNotice("Avval fayl tanlang");
    return;
  }

  const form = new FormData();
  form.append("file", selectedFile);

  setNotice("Fayl yuklanmoqda...");
  uploadBtn.disabled = true;

  try {
    const res = await fetch("/api/upload", { method: "POST", body: form });
    const data = await res.json();

    if (!res.ok || !data.ok) throw new Error(data.error || "Upload xatosi");

    uploadId = data.upload_id;
    uploadedType = data.type;
    setNotice("Fayl muvaffaqiyatli yuklandi");
  } catch (err) {
    setNotice(err.message);
  } finally {
    uploadBtn.disabled = false;
  }
});

detectBtn.addEventListener("click", async () => {
  if (!selectedFile) {
    setNotice("Avval fayl tanlang");
    return;
  }
  if (!uploadId) {
    setNotice("Avval 'Faylni yuklash' tugmasini bosing");
    return;
  }

  detectBtn.disabled = true;
  resetResultOnly();
  setNotice("Aniqlash boshlandi...");

  try {
    const res = await fetch("/api/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ upload_id: uploadId }),
    });
    const data = await res.json();

    if (!res.ok || !data.ok) throw new Error(data.error || "Process xatosi");

    if (data.type === "image") {
      resultImage.src = `${data.result_url}?t=${Date.now()}`;
      resultImage.classList.remove("hidden");
      resultPlaceholder.classList.add("hidden");
      downloadLink.href = data.download_url;
      downloadLink.classList.remove("hidden");
      setSummary(data.summary);
      showTab("result");
      setNotice("Rasm tayyor");
    } else {
      currentJobId = data.job_id;
      progressWrap.classList.remove("hidden");
      progressFill.style.width = "0%";
      progressText.textContent = "0%";
      showTab("result");
      pollJob(data.job_id);
    }
  } catch (err) {
    setNotice(err.message);
  } finally {
    detectBtn.disabled = false;
  }
});

async function pollJob(jobId) {
  let done = false;
  while (!done && currentJobId === jobId) {
    const res = await fetch(`/api/job/${jobId}`);
    const data = await res.json();

    if (!res.ok || !data.ok) {
      setNotice(data.error || "Job holatini olib bo'lmadi");
      progressWrap.classList.add("hidden");
      return;
    }

    progressFill.style.width = `${data.progress || 0}%`;
    progressText.textContent = `${data.progress || 0}%`;
    setNotice(data.message || "Jarayon davom etmoqda");

    if (data.status === "completed") {
      resultVideoStream.src = `${data.preview_stream_url}?t=${Date.now()}`;
      resultVideoStream.classList.remove("hidden");
      resultPlaceholder.classList.add("hidden");
      downloadLink.href = data.download_url;
      downloadLink.classList.remove("hidden");
      setSummary(data.summary);
      progressWrap.classList.add("hidden");
      setNotice("Video tayyor");
      done = true;
      break;
    }

    if (data.status === "error") {
      progressWrap.classList.add("hidden");
      setNotice(data.error || "Video qayta ishlash xatosi");
      done = true;
      break;
    }

    await new Promise(resolve => setTimeout(resolve, 900));
  }
}

trackingBtn.addEventListener("click", async () => {
  trackingEnabled = !trackingEnabled;
  const res = await fetch("/api/tracking", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled: trackingEnabled }),
  });
  const data = await res.json();
  trackingEnabled = !!data.tracking_enabled;
  trackingBtn.textContent = `Tracking: ${trackingEnabled ? "ON" : "OFF"}`;
  setNotice(`Tracking ${trackingEnabled ? "yoqildi" : "o'chirildi"}`);
});

cameraStartBtn.addEventListener("click", async () => {
  const res = await fetch("/api/camera/start", { method: "POST" });
  const data = await res.json();
  setNotice(data.message || "Kamera holati noma'lum");
  if (data.ok) {
    resetResultOnly();
    cameraStream.src = `/video_feed?t=${Date.now()}`;
    cameraStream.classList.remove("hidden");
    resultPlaceholder.classList.add("hidden");
    showTab("result");
  }
});

cameraPauseBtn.addEventListener("click", async () => {
  const res = await fetch("/api/camera/pause", { method: "POST" });
  const data = await res.json();
  setNotice(data.message || "Pause");
});

cameraResumeBtn.addEventListener("click", async () => {
  const res = await fetch("/api/camera/resume", { method: "POST" });
  const data = await res.json();
  setNotice(data.message || "Davom");
  if (data.ok) {
    cameraStream.src = `/video_feed?t=${Date.now()}`;
    cameraStream.classList.remove("hidden");
    resultPlaceholder.classList.add("hidden");
    showTab("result");
  }
});

cameraStopBtn.addEventListener("click", async () => {
  const res = await fetch("/api/camera/stop", { method: "POST" });
  const data = await res.json();
  setNotice(data.message || "Stop");
  cameraStream.classList.add("hidden");
  cameraStream.removeAttribute("src");
  resultPlaceholder.classList.remove("hidden");
});

loadModelInfo();
