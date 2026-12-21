const ACTIVE_JOB_STORAGE_KEY = "subgen_active_job_id";

const state = {
  inputMode: "local",
  selectedFile: null,
  selectedLocalFile: null,
  fsCurrentPath: "",
  fsParentPath: null,
  fsEntries: [],
  currentJobId: null,
  activeJobRunning: false,
  segments: [],
  mediaAvailable: false,
  eventSource: null,
  reconnectTimer: null,
  fallbackPollTimer: null,
  reconnectAttempt: 0,
  syncInFlight: false,
  saveTimer: null,
  pendingEdits: new Map(),
};

const els = {
  envBadges: document.getElementById("env-badges"),
  tabs: document.querySelectorAll(".tab"),
  panelUpload: document.getElementById("panel-upload"),
  panelLocal: document.getElementById("panel-local"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  selectedFile: document.getElementById("selected-file"),
  localPath: document.getElementById("local-path"),
  btnPickNative: document.getElementById("btn-pick-native"),
  btnBrowseFs: document.getElementById("btn-browse-fs"),
  selectedLocalCard: document.getElementById("selected-local-card"),
  selectedLocalName: document.getElementById("selected-local-name"),
  selectedLocalPath: document.getElementById("selected-local-path"),
  btnClearLocal: document.getElementById("btn-clear-local"),
  fsModal: document.getElementById("fs-modal"),
  fsCurrentPath: document.getElementById("fs-current-path"),
  fsRoots: document.getElementById("fs-roots"),
  fsUpBtn: document.getElementById("fs-up-btn"),
  fsFilter: document.getElementById("fs-filter"),
  fsList: document.getElementById("fs-list"),
  fsError: document.getElementById("fs-error"),
  fsCloseBtn: document.getElementById("fs-close-btn"),
  form: document.getElementById("job-form"),
  startBtn: document.getElementById("start-btn"),
  formError: document.getElementById("form-error"),
  sourceLang: document.getElementById("source-lang"),
  whisperModel: document.getElementById("whisper-model"),
  asrBackend: document.getElementById("asr-backend"),
  translator: document.getElementById("translator"),
  translationModel: document.getElementById("translation-model"),
  apiKey: document.getElementById("api-key"),
  apiBaseUrl: document.getElementById("api-base-url"),
  batchSize: document.getElementById("batch-size"),
  contextPrompt: document.getElementById("context-prompt"),
  bilingual: document.getElementById("bilingual"),
  saveSource: document.getElementById("save-source"),
  progressCard: document.getElementById("progress-card"),
  jobTitle: document.getElementById("job-title"),
  progressMsg: document.getElementById("progress-msg"),
  progressPct: document.getElementById("progress-pct"),
  progressBar: document.getElementById("progress-bar"),
  subProgressWrap: document.getElementById("sub-progress-wrap"),
  subProgressLabel: document.getElementById("sub-progress-label"),
  subProgressPct: document.getElementById("sub-progress-pct"),
  subProgressBar: document.getElementById("sub-progress-bar"),
  stagePills: document.querySelectorAll(".pill"),
  workspaceCard: document.getElementById("workspace-card"),
  workspaceGrid: document.querySelector(".workspace-grid"),
  workspaceMeta: document.getElementById("workspace-meta"),
  playerPane: document.getElementById("player-pane"),
  videoPlayer: document.getElementById("video-player"),
  trackMode: document.getElementById("track-mode"),
  saveIndicator: document.getElementById("save-indicator"),
  cueSearch: document.getElementById("cue-search"),
  cueCount: document.getElementById("cue-count"),
  cueList: document.getElementById("cue-list"),
  btnDlZh: document.getElementById("btn-dl-zh"),
  btnDlBilingual: document.getElementById("btn-dl-bilingual"),
  btnDlSource: document.getElementById("btn-dl-source"),
};

function fmtTime(sec) {
  const msTotal = Math.max(0, Math.round(sec * 1000));
  const h = Math.floor(msTotal / 3600000);
  const m = Math.floor((msTotal % 3600000) / 60000);
  const s = Math.floor((msTotal % 60000) / 1000);
  const ms = msTotal % 1000;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
}

async function loadStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const badges = [];
    const hw = data.hardware;
    if (hw) {
      if (hw.primary_accelerator === "apple_silicon") {
        badges.push(`<span class="badge ok">macOS · Apple Silicon</span>`);
      } else if (hw.primary_accelerator === "nvidia_cuda") {
        const gpuLabel = hw.primary_gpu_name || "NVIDIA CUDA";
        badges.push(`<span class="badge ok">${hw.os_name} · ${gpuLabel}</span>`);
      } else if (hw.primary_accelerator === "intel_igpu") {
        const gpuLabel = hw.primary_gpu_name || "Intel GPU";
        badges.push(`<span class="badge ok">${hw.os_name} · ${gpuLabel}</span>`);
      } else {
        badges.push(`<span class="badge">${hw.os_name} · CPU</span>`);
      }

      const autoOpt = els.whisperModel.querySelector('option[value="auto"]');
      if (autoOpt && hw.recommended_whisper_model) {
        autoOpt.textContent = `自动选择（推荐 ${hw.recommended_whisper_model} · ${hw.recommended_backend}）`;
      }
      const autoAsrOpt = els.asrBackend.querySelector('option[value="auto"]');
      if (autoAsrOpt && hw.recommended_backend) {
        autoAsrOpt.textContent = `自动选择（推荐 ${hw.recommended_backend} / ${hw.recommended_device}）`;
      }
    } else if (data.apple_silicon) {
      badges.push(`<span class="badge ok">Apple Silicon</span>`);
    }

    const installedAsr = [];
    if (data.asr_backends.mlx) installedAsr.push("MLX Whisper ✓");
    if (data.asr_backends.faster_whisper) installedAsr.push("faster-whisper ✓");
    if (data.asr_backends.openvino) installedAsr.push("OpenVINO GPU ✓");

    if (installedAsr.length > 0) {
      for (const label of installedAsr) {
        badges.push(`<span class="badge ok">${label}</span>`);
      }
    } else {
      badges.push(`<span class="badge warn">未安装本地 Whisper</span>`);
    }

    badges.push(
      data.ffmpeg_available
        ? `<span class="badge ok">FFmpeg ✓</span>`
        : `<span class="badge warn">缺少 FFmpeg</span>`
    );
    if (data.api_keys_configured.gemini) {
      badges.push(`<span class="badge ok">Gemini API ✓</span>`);
    }
    if (data.api_keys_configured.openai) {
      badges.push(`<span class="badge ok">OpenAI API ✓</span>`);
    }
    if (!data.api_keys_configured.gemini && !data.api_keys_configured.openai) {
      badges.push(`<span class="badge warn">请在 .env 或高级选项填写 API Key</span>`);
    }
    els.envBadges.innerHTML = badges.join("");

    if (data.defaults) {
      els.asrBackend.value = data.defaults.asr_backend || "auto";
      if (data.defaults.whisper_model) {
        els.whisperModel.value = data.defaults.whisper_model;
      }
      els.translator.value = data.defaults.translator || "openai";
      if (data.defaults.openai_base_url) {
        els.apiBaseUrl.value = data.defaults.openai_base_url;
      }
    }
  } catch (err) {
    els.envBadges.innerHTML = `<span class="badge warn">无法连接本地服务</span>`;
  }
}

// Mode tabs
els.tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    state.inputMode = tab.dataset.mode;
    els.tabs.forEach((t) => t.classList.toggle("active", t === tab));
    els.panelUpload.classList.toggle("active", state.inputMode === "upload");
    els.panelLocal.classList.toggle("active", state.inputMode === "local");
  });
});

function fmtBytes(bytes) {
  if (bytes == null) return "";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function setSelectedLocalFile(info) {
  state.selectedLocalFile = info;
  if (!info || !info.path) {
    els.localPath.value = "";
    els.selectedLocalCard.classList.add("hidden");
    return;
  }
  els.localPath.value = info.path;
  const sizeLabel = info.size != null ? ` (${fmtBytes(info.size)})` : "";
  els.selectedLocalName.textContent = `${info.name || info.path}${sizeLabel}`;
  els.selectedLocalPath.textContent = info.path;
  els.selectedLocalCard.classList.remove("hidden");
  els.formError.textContent = "";
}

els.btnClearLocal.addEventListener("click", () => setSelectedLocalFile(null));

els.btnPickNative.addEventListener("click", async () => {
  const originalText = els.btnPickNative.textContent;
  els.btnPickNative.disabled = true;
  els.btnPickNative.textContent = "正在打开系统文件选择器…";
  els.formError.textContent = "";
  try {
    const res = await fetch("/api/pick-file", { method: "POST" });
    const raw = await res.text();
    const data = raw ? JSON.parse(raw) : {};
    if (!res.ok) {
      throw new Error(data.detail || "无法打开系统文件选择器");
    }
    if (!data.cancelled && data.path) {
      setSelectedLocalFile({ path: data.path, name: data.name, size: data.size });
    }
  } catch (err) {
    els.formError.textContent = `${err.message}（可使用「在网页中浏览文件夹」）`;
  } finally {
    els.btnPickNative.disabled = false;
    els.btnPickNative.textContent = originalText;
  }
});

async function loadFsRoots() {
  try {
    const res = await fetch("/api/fs/roots");
    const data = await res.json();
    els.fsRoots.innerHTML = "";
    for (const root of data.roots || []) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "fs-root-chip";
      btn.textContent = root.label;
      btn.title = root.path;
      btn.addEventListener("click", () => loadFsDir(root.path));
      els.fsRoots.appendChild(btn);
    }
  } catch {
    els.fsRoots.innerHTML = "";
  }
}

function renderFsEntries(filter = "") {
  const q = filter.trim().toLowerCase();
  const list = q
    ? state.fsEntries.filter((item) => item.name.toLowerCase().includes(q))
    : state.fsEntries;

  els.fsList.innerHTML = "";
  if (list.length === 0) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.style.padding = "20px";
    empty.style.textAlign = "center";
    empty.textContent = "该目录下没有可选择的视频、音频或 .srt 文件";
    els.fsList.appendChild(empty);
    return;
  }

  const frag = document.createDocumentFragment();
  for (const entry of list) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "fs-entry";

    const nameWrap = document.createElement("span");
    nameWrap.className = "fs-entry-name";
    nameWrap.textContent = `${entry.is_dir ? "📁" : "🎬"} ${entry.name}`;

    const sizeSpan = document.createElement("span");
    sizeSpan.className = "fs-entry-size";
    sizeSpan.textContent = entry.is_dir ? "文件夹" : fmtBytes(entry.size);

    btn.append(nameWrap, sizeSpan);
    btn.addEventListener("click", () => {
      if (entry.is_dir) {
        loadFsDir(entry.path);
      } else {
        setSelectedLocalFile({ path: entry.path, name: entry.name, size: entry.size });
        closeFsModal();
      }
    });
    frag.appendChild(btn);
  }
  els.fsList.appendChild(frag);
}

async function loadFsDir(dirPath = "") {
  els.fsError.textContent = "";
  els.fsFilter.value = "";
  els.fsList.innerHTML = `<div class="muted" style="padding:16px;">加载目录中…</div>`;
  try {
    const query = dirPath ? `?path=${encodeURIComponent(dirPath)}` : "";
    const res = await fetch(`/api/fs/list${query}`);
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "无法读取目录");
    }
    state.fsCurrentPath = data.current_path;
    state.fsParentPath = data.parent_path;
    state.fsEntries = data.entries || [];
    els.fsCurrentPath.textContent = data.current_path;
    els.fsUpBtn.disabled = !data.parent_path;
    renderFsEntries();
  } catch (err) {
    els.fsList.innerHTML = "";
    els.fsError.textContent = err.message;
  }
}

function closeFsModal() {
  els.fsModal.classList.add("hidden");
}

els.btnBrowseFs.addEventListener("click", async () => {
  els.fsModal.classList.remove("hidden");
  await loadFsRoots();
  await loadFsDir(state.fsCurrentPath || "");
});

els.fsCloseBtn.addEventListener("click", closeFsModal);
els.fsModal.addEventListener("click", (e) => {
  if (e.target === els.fsModal) closeFsModal();
});
els.fsUpBtn.addEventListener("click", () => {
  if (state.fsParentPath) loadFsDir(state.fsParentPath);
});
els.fsFilter.addEventListener("input", (e) => renderFsEntries(e.target.value));

// Drag and drop
function selectFile(file) {
  if (!file) return;
  state.selectedFile = file;
  const mb = (file.size / (1024 * 1024)).toFixed(1);
  els.selectedFile.textContent = `已选择: ${file.name} (${mb} MB)`;
  els.selectedFile.classList.remove("hidden");
  els.formError.textContent = "";
}

els.dropzone.addEventListener("click", () => els.fileInput.click());
els.fileInput.addEventListener("change", (e) => selectFile(e.target.files[0]));
els.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropzone.classList.add("dragover");
});
els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
els.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropzone.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
    selectFile(e.dataTransfer.files[0]);
  }
});

// Progress pill helper
const STAGE_ORDER = ["extracting", "transcribing", "translating", "writing"];

function updateProgressUI(stage, pct, message, detail = {}) {
  els.progressPct.textContent = `${Math.round(pct)}%`;
  els.progressBar.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  els.progressMsg.textContent = message;

  const stagePct = typeof detail?.stage_progress === "number" ? Math.max(0, Math.min(100, detail.stage_progress)) : null;
  if (stagePct !== null && (stage === "transcribing" || stage === "translating")) {
    els.subProgressWrap.classList.remove("hidden");
    els.subProgressLabel.textContent = stage === "transcribing" ? "Whisper 阶段进度" : "LLM 翻译阶段进度";
    els.subProgressPct.textContent = `${Math.round(stagePct)}%`;
    els.subProgressBar.style.width = `${stagePct}%`;
  } else {
    els.subProgressWrap.classList.add("hidden");
  }

  const idx = STAGE_ORDER.indexOf(stage);
  els.stagePills.forEach((pill) => {
    const pIdx = STAGE_ORDER.indexOf(pill.dataset.stage);
    const baseLabel = pill.dataset.label || pill.textContent;
    pill.classList.remove("active", "done");
    if (stage === "completed") {
      pill.classList.add("done");
      pill.textContent = `${baseLabel} ✓`;
    } else if (idx !== -1) {
      if (pIdx < idx) {
        pill.classList.add("done");
        pill.textContent = `${baseLabel} ✓`;
      } else if (pIdx === idx) {
        pill.classList.add("active");
        pill.textContent = stagePct !== null ? `${baseLabel} · ${Math.round(stagePct)}%` : baseLabel;
      } else {
        pill.textContent = baseLabel;
      }
    } else {
      pill.textContent = baseLabel;
    }
  });
}

// Form submission
els.form.addEventListener("submit", async (e) => {
  e.preventDefault();
  els.formError.textContent = "";

  const formData = new FormData();
  if (state.inputMode === "upload") {
    if (!state.selectedFile) {
      els.formError.textContent = "请先拖拽或选择一个视频/音频/SRT 文件。";
      return;
    }
    formData.append("file", state.selectedFile);
  } else {
    const lp = els.localPath.value.trim();
    if (!lp) {
      els.formError.textContent = "请先点击「打开系统文件选择器」或「在网页中浏览文件夹」选取本地文件。";
      return;
    }
    formData.append("local_path", lp);
  }

  formData.append("source_lang", els.sourceLang.value);
  formData.append("asr_backend", els.asrBackend.value);
  formData.append("whisper_model", els.whisperModel.value);
  formData.append("translator", els.translator.value);
  formData.append("translation_model", els.translationModel.value.trim());
  formData.append("api_key", els.apiKey.value.trim());
  formData.append("api_base_url", els.apiBaseUrl.value.trim());
  formData.append("batch_size", els.batchSize.value || "30");
  formData.append("context_prompt", els.contextPrompt.value.trim());
  formData.append("bilingual", els.bilingual.checked ? "true" : "false");
  formData.append("save_source_srt", els.saveSource.checked ? "true" : "false");

  els.startBtn.disabled = true;
  els.workspaceCard.classList.add("hidden");
  els.progressCard.classList.remove("hidden");
  els.jobTitle.textContent = "正在提交任务…";
  updateProgressUI("preparing", 2, "正在准备文件…");

  stopJobTracking();
  state.activeJobRunning = true;

  try {
    const res = await fetch("/api/jobs", { method: "POST", body: formData });
    const rawText = await res.text();
    let data = {};
    try {
      data = rawText ? JSON.parse(rawText) : {};
    } catch {
      data = { detail: rawText || `服务器错误 (HTTP ${res.status})` };
    }
    if (!res.ok) {
      throw new Error(data.detail || `任务创建失败 (HTTP ${res.status})`);
    }

    state.currentJobId = data.job_id;
    state.reconnectAttempt = 0;
    try {
      localStorage.setItem(ACTIVE_JOB_STORAGE_KEY, data.job_id);
    } catch {}
    els.jobTitle.textContent = `正在处理：${data.filename}`;
    subscribeToJob(data.job_id, { latestOnly: false });
  } catch (err) {
    state.activeJobRunning = false;
    els.startBtn.disabled = false;
    els.formError.textContent = err.message;
    els.progressCard.classList.add("hidden");
  }
});

function stopJobTracking() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
  if (state.reconnectTimer) {
    clearTimeout(state.reconnectTimer);
    state.reconnectTimer = null;
  }
  if (state.fallbackPollTimer) {
    clearInterval(state.fallbackPollTimer);
    state.fallbackPollTimer = null;
  }
}

function startFallbackPoll(jobId) {
  if (state.fallbackPollTimer) return;
  state.fallbackPollTimer = setInterval(() => {
    if (!state.activeJobRunning || state.currentJobId !== jobId) {
      clearInterval(state.fallbackPollTimer);
      state.fallbackPollTimer = null;
      return;
    }
    syncJobState(jobId, { autoAttachStream: false });
  }, 5000);
}

function scheduleReconnect(jobId) {
  if (!state.activeJobRunning || state.currentJobId !== jobId) return;
  if (state.reconnectTimer) return;
  const delayMs = Math.min(5000, 1000 * Math.pow(2, state.reconnectAttempt));
  state.reconnectAttempt = Math.min(state.reconnectAttempt + 1, 4);
  state.reconnectTimer = setTimeout(() => {
    state.reconnectTimer = null;
    if (state.activeJobRunning && state.currentJobId === jobId) {
      subscribeToJob(jobId, { latestOnly: true });
    }
  }, delayMs);
}

async function syncJobState(jobId, { autoAttachStream = true } = {}) {
  if (!jobId || state.syncInFlight) return;
  state.syncInFlight = true;
  try {
    const res = await fetch(`/api/jobs/${jobId}`, { cache: "no-store" });
    if (res.status === 404) {
      if (state.currentJobId === jobId) {
        state.activeJobRunning = false;
        stopJobTracking();
        els.startBtn.disabled = false;
      }
      try {
        if (localStorage.getItem(ACTIVE_JOB_STORAGE_KEY) === jobId) {
          localStorage.removeItem(ACTIVE_JOB_STORAGE_KEY);
        }
      } catch {}
      return;
    }
    if (!res.ok) return;

    const job = await res.json();
    if (state.currentJobId && state.currentJobId !== jobId) return;

    state.currentJobId = job.job_id;
    els.progressCard.classList.remove("hidden");
    els.jobTitle.textContent =
      job.status === "completed" ? `已完成：${job.filename}` : `正在处理：${job.filename}`;
    updateProgressUI(job.stage, job.progress, job.message, job.detail || {});

    if (job.status === "completed") {
      state.activeJobRunning = false;
      stopJobTracking();
      els.startBtn.disabled = false;
      renderWorkspace(job);
    } else if (job.status === "error") {
      state.activeJobRunning = false;
      stopJobTracking();
      els.startBtn.disabled = false;
      els.formError.textContent = job.error || "生成失败，请检查配置或 API Key。";
      try {
        localStorage.removeItem(ACTIVE_JOB_STORAGE_KEY);
      } catch {}
    } else {
      state.activeJobRunning = true;
      els.startBtn.disabled = true;
      if (
        autoAttachStream &&
        (!state.eventSource || state.eventSource.readyState === EventSource.CLOSED)
      ) {
        subscribeToJob(jobId, { latestOnly: true });
      }
    }
  } catch {
    // Transient network error right after OS wake; fallback poll & reconnect timer will retry.
  } finally {
    state.syncInFlight = false;
  }
}

function subscribeToJob(jobId, { latestOnly = false } = {}) {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
  if (state.reconnectTimer) {
    clearTimeout(state.reconnectTimer);
    state.reconnectTimer = null;
  }

  const query = latestOnly ? "?latest_only=true" : "";
  const es = new EventSource(`/api/jobs/${jobId}/events${query}`);
  state.eventSource = es;

  es.onopen = () => {
    state.reconnectAttempt = 0;
    if (state.fallbackPollTimer) {
      clearInterval(state.fallbackPollTimer);
      state.fallbackPollTimer = null;
    }
  };

  es.onmessage = (evt) => {
    try {
      const payload = JSON.parse(evt.data);
      updateProgressUI(payload.stage, payload.progress, payload.message, payload.detail || {});
    } catch {}
  };

  es.addEventListener("done", () => {
    stopJobTracking();
    syncJobState(jobId, { autoAttachStream: false });
  });

  es.onerror = () => {
    // Browser / OS sleep dropped the SSE socket: resync immediately and reconnect automatically.
    es.close();
    if (state.eventSource === es) {
      state.eventSource = null;
    }
    if (!state.activeJobRunning || state.currentJobId !== jobId) return;
    syncJobState(jobId, { autoAttachStream: false });
    startFallbackPoll(jobId);
    scheduleReconnect(jobId);
  };
}

function handleWakeSync() {
  if (!state.currentJobId) return;
  if (state.activeJobRunning || els.workspaceCard.classList.contains("hidden")) {
    syncJobState(state.currentJobId, { autoAttachStream: true });
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") {
    handleWakeSync();
  }
});
window.addEventListener("focus", handleWakeSync);
window.addEventListener("online", handleWakeSync);

async function restoreExistingJob() {
  let targetJobId = null;
  try {
    targetJobId = localStorage.getItem(ACTIVE_JOB_STORAGE_KEY);
  } catch {}

  try {
    const res = await fetch("/api/jobs", { cache: "no-store" });
    if (res.ok) {
      const data = await res.json();
      const jobsList = data.jobs || [];
      const running = jobsList.find((j) => j.status === "running" || j.status === "queued");
      if (running) {
        targetJobId = running.job_id;
      } else if (targetJobId && !jobsList.some((j) => j.job_id === targetJobId)) {
        targetJobId = null;
        try {
          localStorage.removeItem(ACTIVE_JOB_STORAGE_KEY);
        } catch {}
      }
    }
  } catch {}

  if (targetJobId) {
    state.currentJobId = targetJobId;
    await syncJobState(targetJobId, { autoAttachStream: true });
  }
}

function reloadVideoTrack() {
  if (!state.mediaAvailable || !state.currentJobId) return;
  const video = els.videoPlayer;
  const mode = els.trackMode.value;

  // Remove existing tracks
  video.querySelectorAll("track").forEach((t) => t.remove());
  if (mode === "off") return;

  const track = document.createElement("track");
  track.kind = "subtitles";
  track.label = "SubGen";
  track.srclang = "zh";
  track.default = true;
  track.src = `/api/jobs/${state.currentJobId}/subtitles.vtt?mode=${mode}&t=${Date.now()}`;
  video.appendChild(track);
  if (video.textTracks && video.textTracks[0]) {
    video.textTracks[0].mode = "showing";
  }
}

function renderWorkspace(job) {
  state.segments = job.segments || [];
  state.mediaAvailable = Boolean(job.media_available);

  els.workspaceCard.classList.remove("hidden");
  els.workspaceMeta.textContent = `检测语言：${job.detected_language || "auto"} · 共 ${state.segments.length} 条字幕 · 输出路径：${job.output_srt_path || ""}`;

  if (state.mediaAvailable) {
    els.playerPane.classList.remove("hidden");
    els.workspaceGrid.classList.remove("no-media");
    els.videoPlayer.src = `/api/jobs/${job.job_id}/media`;
    reloadVideoTrack();
  } else {
    els.playerPane.classList.add("hidden");
    els.workspaceGrid.classList.add("no-media");
  }

  renderCueList();
}

function renderCueList(filter = "") {
  const q = filter.trim().toLowerCase();
  const filtered = q
    ? state.segments.filter(
        (s) =>
          s.source_text.toLowerCase().includes(q) ||
          s.translated_text.toLowerCase().includes(q)
      )
    : state.segments;

  els.cueCount.textContent = `${filtered.length} / ${state.segments.length} 条字幕`;
  els.cueList.innerHTML = "";

  const frag = document.createDocumentFragment();
  for (const seg of filtered) {
    const card = document.createElement("div");
    card.className = "cue-item";
    card.dataset.index = String(seg.index);

    const meta = document.createElement("div");
    meta.className = "cue-meta";

    const idxSpan = document.createElement("span");
    idxSpan.className = "muted";
    idxSpan.textContent = `#${seg.index}`;

    const timeSpan = document.createElement("span");
    timeSpan.className = "cue-time";
    timeSpan.textContent = `${fmtTime(seg.start)} → ${fmtTime(seg.end)}`;
    timeSpan.title = "点击跳转到视频该时间点";
    timeSpan.addEventListener("click", () => {
      if (state.mediaAvailable) {
        els.videoPlayer.currentTime = seg.start;
        els.videoPlayer.play().catch(() => {});
      }
    });

    meta.append(idxSpan, timeSpan);

    const srcDiv = document.createElement("div");
    srcDiv.className = "cue-source";
    srcDiv.textContent = seg.source_text;

    const textarea = document.createElement("textarea");
    textarea.className = "cue-input";
    textarea.rows = 1;
    textarea.value = seg.translated_text;
    textarea.addEventListener("input", () => {
      seg.translated_text = textarea.value;
      scheduleSave(seg.index, textarea.value);
    });

    card.append(meta, srcDiv, textarea);
    frag.appendChild(card);
  }
  els.cueList.appendChild(frag);
}

function scheduleSave(index, text) {
  state.pendingEdits.set(index, text);
  els.saveIndicator.textContent = "保存中…";
  els.saveIndicator.classList.remove("saved");

  clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(async () => {
    if (!state.currentJobId || state.pendingEdits.size === 0) return;
    const payload = {
      segments: Array.from(state.pendingEdits.entries()).map(([idx, translated_text]) => ({
        index: idx,
        translated_text,
      })),
    };
    state.pendingEdits.clear();

    try {
      const res = await fetch(`/api/jobs/${state.currentJobId}/segments`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        els.saveIndicator.textContent = "✓ 已同步到字幕预览与 .srt";
        els.saveIndicator.classList.add("saved");
        reloadVideoTrack();
      }
    } catch {
      els.saveIndicator.textContent = "保存失败";
    }
  }, 450);
}

// Highlight active cue while video plays
els.videoPlayer.addEventListener("timeupdate", () => {
  const t = els.videoPlayer.currentTime;
  const active = state.segments.find((s) => t >= s.start && t <= s.end);
  const activeIdx = active ? String(active.index) : null;
  els.cueList.querySelectorAll(".cue-item").forEach((el) => {
    const isPlaying = el.dataset.index === activeIdx;
    el.classList.toggle("playing", isPlaying);
  });
});

els.trackMode.addEventListener("change", reloadVideoTrack);
els.cueSearch.addEventListener("input", (e) => renderCueList(e.target.value));

function triggerDownload(mode) {
  if (!state.currentJobId) return;
  window.location.href = `/api/jobs/${state.currentJobId}/download?mode=${mode}`;
}

els.btnDlZh.addEventListener("click", () => triggerDownload("translated"));
els.btnDlBilingual.addEventListener("click", () => triggerDownload("bilingual"));
els.btnDlSource.addEventListener("click", () => triggerDownload("source"));

loadStatus();
restoreExistingJob();
