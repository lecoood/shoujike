const state = {
  profiles: [],
  providers: [],
  template: null,
  artworks: [],
  generationJobs: [],
  activeProfile: "",
  selectedArtwork: null,
  selectedScreen: "design",
  openSceneIndex: 0,
  jobTimer: null,
  pollingJobs: false,
  draftTimer: null,
  transformTimer: null,
};
const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { ...(options.body ? { "Content-Type": "application/json" } : {}), ...options.headers },
  });
  const type = response.headers.get("content-type") || "";
  const payload = type.includes("application/json") ? await response.json() : null;
  if (!response.ok) {
    const message = payload?.detail || payload?.message || `HTTP ${response.status}`;
    throw new Error(typeof message === "string" ? message : JSON.stringify(message));
  }
  return payload;
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[character]);
}

function showToast(message) {
  const toast = $("toast");
  toast.textContent = message;
  toast.classList.add("show");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => toast.classList.remove("show"), 3000);
}

function setMessage(id, message, kind = "") {
  const element = $(id);
  element.textContent = message;
  element.className = `form-message ${kind}`.trim();
}

function setScreen(name) {
  state.selectedScreen = name;
  document.querySelectorAll(".screen").forEach((screen) => screen.classList.toggle("active", screen.id === `screen-${name}`));
  document.querySelectorAll(".nav-item").forEach((button) => button.classList.toggle("active", button.dataset.screen === name));
  const labels = { design: "设计工作台", artworks: "作品列表", models: "模型配置", delivery: "交付导出", "export-settings": "导出设置" };
  $("page-crumb").textContent = labels[name] || "设计工作台";
  if (name === "artworks") renderArtworks();
  if (name === "delivery") fillDeliverySelect();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

async function effectivePrompt() {
  const selectedModel = state.profiles.find((profile) => profile.profile_id === $("profile").value);
  const result = await api("/api/prompt-preview", {
    method: "POST",
    body: JSON.stringify({
      prompt: $("prompt").value.trim(),
      style: $("style").value,
      placement: $("placement").value,
      model: selectedModel?.model || "",
    }),
  });
  return result.prompt;
}

async function previewPrompt() {
  try {
    $("prompt-full").textContent = await effectivePrompt();
    $("prompt-dialog").showModal();
  } catch (error) {
    setMessage("design-message", error.message, "error");
  }
}

async function saveDraft() {
  window.clearTimeout(state.draftTimer);
  state.draftTimer = window.setTimeout(async () => {
    try {
      await api("/api/draft", {
        method: "PUT",
        body: JSON.stringify({
          prompt: $("prompt").value,
          style: $("style").value,
          placement: $("placement").value,
          artwork_id: state.selectedArtwork?.artwork_id || "",
        }),
      });
    } catch (error) {
      setMessage("design-message", `草稿保存失败：${error.message}`, "error");
    }
  }, 450);
}

function fillModelPicker() {
  const picker = $("profile");
  const current = state.activeProfile;
  picker.innerHTML = '<option value="">请选择模型配置</option>' + state.profiles.map((profile) => (
    `<option value="${escapeHtml(profile.profile_id)}">${escapeHtml(profile.name)} · ${escapeHtml(profile.model)}</option>`
  )).join("");
  picker.value = state.profiles.some((profile) => profile.profile_id === current) ? current : "";
  const active = state.profiles.find((profile) => profile.profile_id === picker.value);
  $("stat-model").textContent = active?.model || "尚未配置";
  $("stat-provider").textContent = active ? providerLabel(active.provider_type) : "配置模型后开始生成";
}

function providerLabel(providerType) {
  return state.providers.find((provider) => provider.id === providerType)?.label || providerType;
}

function fillProviderTypes() {
  $("provider-type").innerHTML = state.providers.map((provider) => (
    `<option value="${escapeHtml(provider.id)}">${escapeHtml(provider.label)}</option>`
  )).join("");
}

function renderProfiles(selectedId = $("profile-id").value) {
  const list = $("profile-list");
  if (!state.profiles.length) {
    list.innerHTML = '<div class="profile-empty">尚未保存模型配置。添加一套 API 地址、模型 ID 和 Key 后即可测试。</div>';
  } else {
    list.innerHTML = state.profiles.map((profile) => `
      <button class="profile-item ${profile.profile_id === selectedId ? "active" : ""}" data-profile-id="${escapeHtml(profile.profile_id)}" type="button">
        <strong>${escapeHtml(profile.name)}${profile.profile_id === state.activeProfile ? " · 当前使用" : ""}</strong>
        <span>${escapeHtml(providerLabel(profile.provider_type))} · ${escapeHtml(profile.model)}</span>
      </button>`).join("");
  }
  list.querySelectorAll("[data-profile-id]").forEach((button) => {
    button.addEventListener("click", () => loadProfileIntoForm(button.dataset.profileId));
  });
  fillModelPicker();
  updateArtworkStats();
}

function clearProfileForm() {
  $("profile-id").value = "";
  $("profile-name").value = "";
  const active = state.profiles.find((profile) => profile.profile_id === state.activeProfile);
  $("provider-type").value = active?.provider_type || state.providers[0]?.id || "";
  $("base-url").value = "";
  $("model-id").value = "";
  $("api-key").value = "";
  $("profile-form-title").textContent = "新建模型配置";
  $("key-state").className = "key-state";
  $("key-state").innerHTML = "<i></i><span>未保存 API Key</span>";
  $("delete-profile").disabled = true;
  setMessage("model-message", "");
}

function loadProfileIntoForm(profileId) {
  const profile = state.profiles.find((item) => item.profile_id === profileId);
  if (!profile) return;
  $("profile-id").value = profile.profile_id;
  $("profile-name").value = profile.name;
  $("provider-type").value = profile.provider_type;
  $("base-url").value = profile.base_url;
  $("model-id").value = profile.model;
  $("api-key").value = "";
  $("api-key").placeholder = profile.has_api_key ? "已保存。留空可保留当前 Key" : "填写后保存到 Windows 凭据管理器";
  $("profile-form-title").textContent = profile.name;
  $("key-state").className = `key-state ${profile.has_api_key ? "saved" : ""}`;
  $("key-state").innerHTML = `<i></i><span>${profile.has_api_key ? "API Key 已保存在 Windows 凭据管理器" : "未保存 API Key"}</span>`;
  $("delete-profile").disabled = false;
  setMessage("model-message", "");
  renderProfiles(profileId);
}

function onProviderTypeChanged() {
  const provider = state.providers.find((item) => item.id === $("provider-type").value);
  if (!provider) return;
  const defaults = new Set(state.providers.map((item) => item.base_url));
  if (!$("base-url").value || defaults.has($("base-url").value.replace(/\/$/, ""))) {
    $("base-url").value = provider.base_url;
  }
  $("model-id").value = provider.model;
}

function createProfileId() {
  const cryptoApi = window.crypto;
  if (typeof cryptoApi?.randomUUID === "function") {
    return cryptoApi.randomUUID().replaceAll("-", "");
  }
  return `${Date.now().toString(16)}${Math.random().toString(16).slice(2)}`;
}

async function saveProfile(event) {
  event.preventDefault();
  const existingId = $("profile-id").value;
  const profileId = existingId || createProfileId();
  const profile = {
    profile_id: profileId,
    name: $("profile-name").value.trim(),
    provider_type: $("provider-type").value,
    base_url: $("base-url").value.trim(),
    model: $("model-id").value.trim(),
    api_key: $("api-key").value.trim(),
  };
  const profiles = state.profiles.filter((item) => item.profile_id !== profileId).map((item) => ({
    profile_id: item.profile_id,
    name: item.name,
    provider_type: item.provider_type,
    base_url: item.base_url,
    model: item.model,
  }));
  profiles.push(profile);
  try {
    const saved = await api("/api/models", {
      method: "PUT",
      body: JSON.stringify({ profiles, active_profile: existingId ? (state.activeProfile || profileId) : profileId }),
    });
    state.profiles = saved.profiles;
    state.activeProfile = saved.active_profile;
    $("api-key").value = "";
    $("api-key").placeholder = "已保存。留空可保留当前 Key";
    setMessage("model-message", "配置已保存，Key 留存在 Windows 凭据管理器。", "success");
    loadProfileIntoForm(profileId);
    renderProfiles(profileId);
    showToast("模型配置已保存");
  } catch (error) {
    setMessage("model-message", error.message, "error");
  }
}

async function deleteProfile() {
  const profileId = $("profile-id").value;
  if (!profileId) return;
  const profile = state.profiles.find((item) => item.profile_id === profileId);
  if (!window.confirm(`删除模型配置“${profile?.name || ""}”及其本机 Key？`)) return;
  const profiles = state.profiles.filter((item) => item.profile_id !== profileId).map((item) => ({
    profile_id: item.profile_id,
    name: item.name,
    provider_type: item.provider_type,
    base_url: item.base_url,
    model: item.model,
  }));
  try {
    const saved = await api("/api/models", { method: "PUT", body: JSON.stringify({ profiles, active_profile: state.activeProfile }) });
    state.profiles = saved.profiles;
    state.activeProfile = saved.active_profile;
    clearProfileForm();
    renderProfiles();
    showToast("配置已删除");
  } catch (error) {
    setMessage("model-message", error.message, "error");
  }
}

async function testConnection() {
  const profileId = $("profile-id").value;
  if (!profileId) {
    setMessage("model-message", "请先保存配置，再测试连通性。", "error");
    return;
  }
  const button = $("test-connection");
  button.disabled = true;
  setMessage("model-message", "正在检查模型目录…");
  try {
    const result = await api("/api/models/test", { method: "POST", body: JSON.stringify({ profile_id: profileId }) });
    setMessage("model-message", result.message, result.ok ? "success" : "error");
  } catch (error) {
    setMessage("model-message", error.message, "error");
  } finally {
    button.disabled = false;
  }
}

async function activateSelectedProfile() {
  const profileId = $("profile").value;
  if (!profileId) return;
  state.activeProfile = profileId;
  const active = state.profiles.find((profile) => profile.profile_id === profileId);
  $("stat-model").textContent = active?.model || "尚未配置";
  $("stat-provider").textContent = active ? providerLabel(active.provider_type) : "配置模型后开始生成";
  renderProfiles($("profile-id").value);
  try {
    await api("/api/models/active", { method: "PUT", body: JSON.stringify({ profile_id: profileId }) });
  } catch (error) {
    setMessage("design-message", `保存当前模型失败：${error.message}`, "error");
  }
}

function updateArtworkStats() {
  const count = state.artworks.length;
  $("artwork-count").textContent = String(count);
  $("stat-artworks").innerHTML = `${count} <small>幅</small>`;
  $("artwork-list-count").textContent = `${count} 幅作品`;
}

function getSceneUrl(artwork, index) {
  const scene = artwork?.previews?.find((item) => item.index === index);
  return scene?.ready ? scene.url : `/api/scenes/${index}.png`;
}

function renderSceneGrid() {
  const grid = $("scene-grid");
  grid.innerHTML = Array.from({ length: 8 }, (_, offset) => {
    const index = offset + 1;
    const scene = state.template?.scenes?.[offset];
    const ready = state.selectedArtwork?.previews?.find((item) => item.index === index)?.ready;
    const url = getSceneUrl(state.selectedArtwork, index);
    return `<article class="scene-card ${scene?.available ? "" : "empty"}" data-scene="${index}" title="点击放大${ready ? "成品预览" : "原始场景"}">
      <img src="${url}" alt="${escapeHtml(scene?.name || `场景 ${index}`)}" loading="lazy">
      <div class="scene-empty">${ready ? "" : "＋"}</div>
      <div class="scene-name">${String(index).padStart(2, "0")} · ${escapeHtml(scene?.name || "未配置")}${state.selectedArtwork && !ready ? " · 待渲染" : ""}</div>
    </article>`;
  }).join("");
  grid.querySelectorAll(".scene-card").forEach((card) => {
    card.addEventListener("click", () => openScene(Number(card.dataset.scene)));
  });
  $("render-all").disabled = !state.selectedArtwork;
}

function openScene(index) {
  state.openSceneIndex = index;
  const url = getSceneUrl(state.selectedArtwork, index);
  $("scene-large").src = url;
  $("scene-large-overlay").classList.add("hidden");
  const name = state.template?.scenes?.[index - 1]?.name || `场景 ${index}`;
  const ready = state.selectedArtwork?.previews?.find((item) => item.index === index)?.ready;
  $("scene-caption").textContent = `${String(index).padStart(2, "0")} · ${name}${ready ? " · 成品预览" : " · 原始场景"}`;
  $("rerender-scene").classList.toggle("hidden", !state.selectedArtwork);
  $("scene-dialog").showModal();
}

function openPrintArtwork() {
  if (!state.selectedArtwork) return;
  state.openSceneIndex = 0;
  const version = encodeURIComponent(state.selectedArtwork.print_preview_version || "");
  $("scene-large").src = `/api/artworks/${state.selectedArtwork.artwork_id}/print-preview.png?v=${version}`;
  const overlay = $("scene-large-overlay");
  overlay.classList.toggle("hidden", !$("show-template").checked);
  if (!overlay.classList.contains("hidden")) overlay.src = "/api/template/overlay.png";
  $("scene-caption").textContent = `印刷画布预览 · ${state.template.width_px} × ${state.template.height_px} px · ${state.template.dpi} DPI`;
  $("rerender-scene").classList.add("hidden");
  $("scene-dialog").showModal();
}

function renderSelectedArtwork() {
  const artwork = state.selectedArtwork;
  const hasArtwork = Boolean(artwork);
  $("canvas-placeholder").classList.toggle("hidden", hasArtwork);
  $("print-art").classList.toggle("hidden", !hasArtwork);
  if (hasArtwork) {
    $("print-art").src = `/api/artworks/${artwork.artwork_id}/print-preview.png?v=${encodeURIComponent(artwork.print_preview_version || "")}`;
    $("selected-title").textContent = artwork.title || "未命名作品";
    $("selected-date").textContent = new Date(artwork.created_at).toLocaleString("zh-CN", { dateStyle: "short", timeStyle: "short" });
    $("selected-thumb").innerHTML = `<img src="${artwork.image_url}" alt="">`;
    $("scale").value = artwork.scale;
    $("scale-output").value = `${artwork.scale}%`;
    $("opacity").value = artwork.opacity;
    $("opacity-output").value = `${artwork.opacity}%`;
    $("rotation").value = artwork.rotation;
    $("x-offset").value = artwork.x_offset;
    $("y-offset").value = artwork.y_offset;
    $("visible").checked = artwork.visible;
  } else {
    $("selected-title").textContent = "尚未选择作品";
    $("selected-date").textContent = "图案图层";
    $("selected-thumb").innerHTML = "<span>✦</span>";
    $("print-art").removeAttribute("src");
  }
  ["visible", "scale", "opacity", "rotation", "x-offset", "y-offset"].forEach((id) => { $(id).disabled = !hasArtwork; });
  $("reuse-work").disabled = !hasArtwork;
  $("open-delivery").disabled = !hasArtwork;
  $("render-all").disabled = !hasArtwork;
  renderSceneGrid();
}

async function selectArtwork(artworkId, { restorePrompt = true } = {}) {
  if (!artworkId) return;
  try {
    let artwork = state.artworks.find((item) => item.artwork_id === artworkId)
      || await api(`/api/artworks/${encodeURIComponent(artworkId)}`);
    if (artwork.preview_renderer_version !== state.template?.renderer_version) {
      setMessage("design-message", "正在用新的主体安全规则更新这张作品的画布和 8 张预览，不会重新调用模型…");
      artwork = await api(`/api/artworks/${encodeURIComponent(artworkId)}/previews`, { method: "POST", body: "{}" });
      state.artworks = state.artworks.map((item) => item.artwork_id === artwork.artwork_id ? artwork : item);
    }
    state.selectedArtwork = artwork;
    renderSelectedArtwork();
    if (restorePrompt) {
      $("prompt").value = state.selectedArtwork.prompt;
      $("style").value = state.selectedArtwork.style;
      $("placement").value = state.selectedArtwork.placement;
      $("profile").value = state.selectedArtwork.profile_id;
      saveDraft();
    }
  } catch (error) {
    showToast(error.message);
  }
}

function scheduleTransformSave() {
  if (!state.selectedArtwork) return;
  $("scale-output").value = `${$("scale").value}%`;
  $("opacity-output").value = `${$("opacity").value}%`;
  window.clearTimeout(state.transformTimer);
  state.transformTimer = window.setTimeout(async () => {
    const body = {
      visible: $("visible").checked,
      scale: Number($("scale").value),
      opacity: Number($("opacity").value),
      rotation: Number($("rotation").value),
      x_offset: Number($("x-offset").value),
      y_offset: Number($("y-offset").value),
    };
    try {
      state.selectedArtwork = await api(`/api/artworks/${state.selectedArtwork.artwork_id}`, { method: "PUT", body: JSON.stringify(body) });
      state.artworks = state.artworks.map((artwork) => artwork.artwork_id === state.selectedArtwork.artwork_id ? state.selectedArtwork : artwork);
      renderSelectedArtwork();
    } catch (error) {
      setMessage("design-message", error.message, "error");
    }
  }, 250);
}

async function renderPreviews() {
  if (!state.selectedArtwork) return;
  const button = $("render-all");
  button.disabled = true;
  button.textContent = "正在合成…";
  try {
    state.selectedArtwork = await api(`/api/artworks/${state.selectedArtwork.artwork_id}/previews`, { method: "POST", body: "{}" });
    state.artworks = state.artworks.map((artwork) => artwork.artwork_id === state.selectedArtwork.artwork_id ? state.selectedArtwork : artwork);
    renderSelectedArtwork();
    showToast("8 张场景预览已更新");
  } catch (error) {
    setMessage("design-message", error.message, "error");
  } finally {
    button.textContent = "重新渲染 8 张";
    button.disabled = !state.selectedArtwork;
  }
}

async function renderOneScene(index) {
  if (!state.selectedArtwork) return;
  const card = document.querySelector(`.scene-card[data-scene="${index}"]`);
  if (card) card.classList.add("rendering");
  try {
    state.selectedArtwork = await api(`/api/artworks/${state.selectedArtwork.artwork_id}/previews/${index}`, { method: "POST", body: "{}" });
    state.artworks = state.artworks.map((artwork) => artwork.artwork_id === state.selectedArtwork.artwork_id ? state.selectedArtwork : artwork);
    renderSelectedArtwork();
    if ($("scene-dialog").open && state.openSceneIndex === index) {
      const url = getSceneUrl(state.selectedArtwork, index);
      $("scene-large").src = url;
      $("scene-caption").textContent = `${String(index).padStart(2, "0")} · ${state.template.scenes[index - 1].name} · 成品预览`;
    }
    showToast(`场景 ${String(index).padStart(2, "0")} 已重新渲染`);
  } catch (error) {
    setMessage("design-message", error.message, "error");
  }
}

function generationStatusLabel(job) {
  if (job.status === "queued") return "排队中";
  if (job.status === "succeeded") return "已完成";
  if (job.status === "failed") return "失败";
  if (job.stage === "rendering_previews") return "合成场景";
  return "正在生图";
}

function renderGenerationJobs() {
  const container = $("generation-jobs");
  const jobs = [...state.generationJobs].sort((left, right) => right.created_at.localeCompare(left.created_at));
  container.classList.toggle("hidden", jobs.length === 0);
  container.innerHTML = jobs.map((job) => {
    const progress = Math.max(0, Math.min(100, Number(job.progress) || 0));
    const terminal = job.status === "succeeded" || job.status === "failed";
    const message = job.status === "failed" ? (job.message || "任务失败。") : (job.message || "等待处理…");
    const openArtwork = job.status === "succeeded" && job.artwork_id
      ? `<button class="button-secondary small-button" data-open-generated-artwork="${escapeHtml(job.artwork_id)}">打开作品</button>`
      : "";
    return `<article class="job-box generation-job ${job.status === "failed" ? "job-failed" : ""}">
      <div class="job-top"><strong class="job-title">${escapeHtml(job.title || "印花生成任务")}</strong><span class="job-status">${generationStatusLabel(job)}${!terminal ? ` · ${progress}%` : ""}</span></div>
      <div class="job-detail">${escapeHtml(message)}</div>
      <div class="progress-track"><i style="width:${progress}%"></i></div>
      ${openArtwork}
    </article>`;
  }).join("");
  container.querySelectorAll("[data-open-generated-artwork]").forEach((button) => {
    button.addEventListener("click", async () => {
      await selectArtwork(button.dataset.openGeneratedArtwork);
      setScreen("design");
    });
  });
}

function upsertGenerationJob(job) {
  const index = state.generationJobs.findIndex((item) => item.job_id === job.job_id);
  const previous = index >= 0 ? state.generationJobs[index] : null;
  if (index >= 0) state.generationJobs[index] = { ...previous, ...job };
  else state.generationJobs.push(job);
  renderGenerationJobs();
  return previous;
}

async function applyGenerationUpdate(job) {
  const previous = upsertGenerationJob(job);
  if ((!previous || previous.status !== "succeeded") && job.status === "succeeded") {
    await loadArtworks();
    showToast("图案已生成并保存到作品列表");
  }
}

async function pollGenerationJobs() {
  if (state.pollingJobs) return;
  state.pollingJobs = true;
  try {
    const activeJobs = await api("/api/generations");
    activeJobs.forEach(upsertGenerationJob);
    const trackedJobs = state.generationJobs.filter((job) => job.status === "queued" || job.status === "running");
    const results = await Promise.allSettled(trackedJobs.map((job) => api(`/api/generations/${job.job_id}`)));
    for (const result of results) {
      if (result.status === "fulfilled") await applyGenerationUpdate(result.value);
    }
  } catch (error) {
    setMessage("design-message", `任务状态读取失败：${error.message}`, "error");
  } finally {
    state.pollingJobs = false;
  }
}

function startGenerationPolling() {
  if (state.jobTimer) return;
  state.jobTimer = window.setInterval(pollGenerationJobs, 1200);
}

async function createGeneration() {
  const body = {
    prompt: $("prompt").value.trim(),
    profile_id: $("profile").value,
    style: $("style").value,
    placement: $("placement").value,
  };
  if (!body.prompt) {
    setMessage("design-message", "先填写图案描述。", "error");
    $("prompt").focus();
    return;
  }
  if (!body.profile_id) {
    setMessage("design-message", "请先选择模型配置。", "error");
    setScreen("models");
    return;
  }
  const button = $("generate");
  button.disabled = true;
  setMessage("design-message", "图片生成可能需要一段时间，作品会保存在本机。" );
  saveDraft();
  try {
    const result = await api("/api/generations", { method: "POST", body: JSON.stringify(body) });
    upsertGenerationJob({
      job_id: result.job_id,
      title: body.prompt.slice(0, 36),
      status: result.status,
      stage: "queued",
      progress: 0,
      message: "已进入生成队列。",
      artwork_id: "",
      preview_errors: [],
      created_at: new Date().toISOString(),
    });
    startGenerationPolling();
  } catch (error) {
    setMessage("design-message", error.message, "error");
  } finally {
    button.disabled = false;
  }
}

async function loadArtworks() {
  state.artworks = await api("/api/artworks");
  updateArtworkStats();
  renderArtworks();
  fillDeliverySelect();
}

function renderArtworks() {
  const query = $("artwork-search").value.trim().toLowerCase();
  const visible = state.artworks.filter((artwork) => !query || artwork.title.toLowerCase().includes(query) || artwork.prompt.toLowerCase().includes(query));
  const grid = $("artwork-grid");
  grid.innerHTML = visible.map((artwork) => `
    <article class="artwork-card">
      <img class="art-thumb" src="${artwork.image_url}" alt="${escapeHtml(artwork.title)}" data-open-artwork="${escapeHtml(artwork.artwork_id)}">
      <div class="art-body"><h3>${escapeHtml(artwork.title || "未命名作品")}</h3>
        <p>${escapeHtml(artwork.prompt)}</p>
        <div class="art-meta"><span>${escapeHtml(artwork.model)}</span><span>${escapeHtml(new Date(artwork.created_at).toLocaleDateString("zh-CN"))}</span></div>
        <div class="art-actions"><button class="button-secondary" data-open-artwork="${escapeHtml(artwork.artwork_id)}">打开作品</button><button class="button-primary" data-reuse-artwork="${escapeHtml(artwork.artwork_id)}">复用并渲染</button></div>
      </div>
    </article>`).join("");
  $("artwork-empty").classList.toggle("hidden", visible.length > 0);
  grid.classList.toggle("hidden", visible.length === 0);
  grid.querySelectorAll("[data-open-artwork]").forEach((element) => element.addEventListener("click", async () => {
    await selectArtwork(element.dataset.openArtwork);
    setScreen("design");
  }));
  grid.querySelectorAll("[data-reuse-artwork]").forEach((element) => element.addEventListener("click", async () => {
    await selectArtwork(element.dataset.reuseArtwork);
    setScreen("design");
    renderPreviews();
  }));
}

function fillDeliverySelect() {
  const select = $("delivery-artwork");
  const current = state.selectedArtwork?.artwork_id || select.value;
  select.innerHTML = '<option value="">选择已保存作品</option>' + state.artworks.map((artwork) => `<option value="${escapeHtml(artwork.artwork_id)}">${escapeHtml(artwork.title)} · ${escapeHtml(artwork.model)}</option>`).join("");
  if (state.artworks.some((artwork) => artwork.artwork_id === current)) select.value = current;
}

async function exportArtwork() {
  const artworkId = $("delivery-artwork").value;
  const productId = $("product-id").value.trim();
  if (!artworkId || !productId) {
    setMessage("delivery-message", "请选择作品并填写商品 ID。", "error");
    return;
  }
  const button = $("export-button");
  button.disabled = true;
  button.textContent = "正在准备交付文件…";
  setMessage("delivery-message", "正在检查场景预览并打包文件…");
  try {
    const result = await api(`/api/artworks/${artworkId}/export`, { method: "POST", body: JSON.stringify({ product_id: productId }) });
    window.location.assign(result.download_url);
    setMessage("delivery-message", `交付包 ${result.product_id}.zip 已生成，浏览器开始下载。`, "success");
  } catch (error) {
    setMessage("delivery-message", error.message, "error");
  } finally {
    button.disabled = false;
    button.textContent = "打包并下载";
  }
}

function showTemplateOverlay() {
  $("print-overlay").classList.toggle("hidden", !$("show-template").checked || !state.selectedArtwork);
  if ($("show-template").checked && state.selectedArtwork) {
    $("print-overlay").src = "/api/template/overlay.png";
  }
  if ($("scene-dialog").open && state.openSceneIndex === 0) {
    const zoomOverlay = $("scene-large-overlay");
    zoomOverlay.classList.toggle("hidden", !$("show-template").checked);
    if (!zoomOverlay.classList.contains("hidden")) zoomOverlay.src = "/api/template/overlay.png";
  }
}

async function initialize() {
  try {
    const [models, providers, template, artworks, draft, generationJobs] = await Promise.all([
      api("/api/models"), api("/api/providers"), api("/api/templates"), api("/api/artworks"), api("/api/draft"), api("/api/generations"),
    ]);
    state.profiles = models.profiles;
    state.activeProfile = models.active_profile;
    state.providers = providers;
    state.template = template;
    state.artworks = artworks;
    state.generationJobs = generationJobs;
    fillProviderTypes();
    fillModelPicker();
    $("style").innerHTML = template.styles.map((style) => `<option>${escapeHtml(style)}</option>`).join("");
    $("placement").innerHTML = template.placements.map((placement) => `<option>${escapeHtml(placement)}</option>`).join("");
    renderProfiles();
    renderArtworks();
    fillDeliverySelect();
    renderSceneGrid();
    renderGenerationJobs();
    if (generationJobs.length) startGenerationPolling();
    const currentProfile = state.profiles.find((profile) => profile.profile_id === state.activeProfile) || state.profiles[0];
    if (currentProfile) loadProfileIntoForm(currentProfile.profile_id);
    if (draft) {
      $("prompt").value = draft.prompt || "";
      $("style").value = draft.style || template.styles[0];
      $("placement").value = draft.placement || template.placements[0];
      if (draft.artwork_id && state.artworks.some((artwork) => artwork.artwork_id === draft.artwork_id)) {
        await selectArtwork(draft.artwork_id, { restorePrompt: false });
      }
    }
    if (!state.profiles.length) {
      setMessage("design-message", "先在模型配置中保存 API 地址、模型 ID 和 Key，再开始生成。");
    }
  } catch (error) {
    document.body.innerHTML = `<main style="max-width:680px;margin:12vh auto;padding:24px;font-family:Arial,sans-serif;color:#34443d"><h1>工作台暂时无法启动</h1><p>${escapeHtml(error.message)}</p><p>请关闭本机服务窗口后重新启动网页工作台。</p></main>`;
  }
}

document.querySelectorAll(".nav-item").forEach((button) => button.addEventListener("click", () => setScreen(button.dataset.screen)));
$("new-work").addEventListener("click", () => { state.selectedArtwork = null; renderSelectedArtwork(); $("prompt").value = ""; setScreen("design"); saveDraft(); });
$("new-work-from-list").addEventListener("click", () => $("new-work").click());
$("empty-create").addEventListener("click", () => $("new-work").click());
$("add-profile").addEventListener("click", () => { clearProfileForm(); onProviderTypeChanged(); $("profile-name").focus(); });
$("provider-type").addEventListener("change", onProviderTypeChanged);
$("profile-form").addEventListener("submit", saveProfile);
$("delete-profile").addEventListener("click", deleteProfile);
$("test-connection").addEventListener("click", testConnection);
$("generate").addEventListener("click", createGeneration);
$("render-all").addEventListener("click", renderPreviews);
$("reuse-work").addEventListener("click", renderPreviews);
$("open-delivery").addEventListener("click", () => { fillDeliverySelect(); $("delivery-artwork").value = state.selectedArtwork?.artwork_id || ""; setScreen("delivery"); });
$("export-button").addEventListener("click", exportArtwork);
$("artwork-search").addEventListener("input", renderArtworks);
$("delivery-artwork").addEventListener("change", () => {
  const id = $("delivery-artwork").value;
  if (id) selectArtwork(id, { restorePrompt: false });
});
$("show-template").addEventListener("change", showTemplateOverlay);
$("print-art").addEventListener("click", openPrintArtwork);
$("print-art").addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    openPrintArtwork();
  }
});
$("preview-prompt").addEventListener("click", previewPrompt);
$("close-scene").addEventListener("click", () => $("scene-dialog").close());
$("rerender-scene").addEventListener("click", () => renderOneScene(state.openSceneIndex));
$("close-prompt").addEventListener("click", () => $("prompt-dialog").close());
$("scene-dialog").addEventListener("click", (event) => { if (event.target === $("scene-dialog")) $("scene-dialog").close(); });
$("prompt-dialog").addEventListener("click", (event) => { if (event.target === $("prompt-dialog")) $("prompt-dialog").close(); });
["prompt", "style", "placement", "profile"].forEach((id) => $(id).addEventListener("input", saveDraft));
["prompt", "style", "placement"].forEach((id) => $(id).addEventListener("change", saveDraft));
$("profile").addEventListener("change", () => { saveDraft(); activateSelectedProfile(); });
["visible", "scale", "opacity", "rotation", "x-offset", "y-offset"].forEach((id) => $(id).addEventListener("input", scheduleTransformSave));
["rotation", "x-offset", "y-offset", "visible"].forEach((id) => $(id).addEventListener("change", scheduleTransformSave));
initialize();
