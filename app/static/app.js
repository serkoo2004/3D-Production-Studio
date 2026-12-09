import * as THREE from "./vendor/three.module.min.js";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { GLTFLoader } from "./vendor/GLTFLoader.js";

const state = {
  engines: [],
  models: [],
  history: [],
  selectedEngine: "smart_auto",
  multiViewOpen: false,
  templateOpen: false,
  templateId: "",
  templateFile: null,
  templateInfo: null,
  designMeshFile: null,
  files: { front: null, left: null, back: null, right: null },
  busy: false,
  materialMode: "ams",
  autoRotate: false,
  currentMeshGroup: null,
};

const el = (id) => document.getElementById(id);

// ---------------- Three.js Viewport ----------------
const canvas = el("threeCanvas");
const viewportBox = el("viewportBox");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, 1, 0.5, 2000);
camera.position.set(130, 120, 145);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 28, 0);

// Studio 3-point lighting
scene.add(new THREE.AmbientLight(0xffffff, 0.72));
const keyLight = new THREE.DirectionalLight(0xfff5e4, 1.85);
keyLight.position.set(120, 180, 140);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.75);
fillLight.position.set(-140, 90, -80);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0xfbbf24, 0.65);
rimLight.position.set(0, 110, -160);
scene.add(rimLight);

// Bambu 256x256mm build plate grid at Z=0 (Three.js Y=0)
const plateGrid = new THREE.GridHelper(256, 32, 0x3b4459, 0x202636);
scene.add(plateGrid);

const plateOutline = new THREE.LineLoop(
  new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(-128, 0.05, -128),
    new THREE.Vector3(128, 0.05, -128),
    new THREE.Vector3(128, 0.05, 128),
    new THREE.Vector3(-128, 0.05, 128),
  ]),
  new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.45 })
);
scene.add(plateOutline);

const gltfLoader = new GLTFLoader();

function resizeViewport() {
  const w = Math.max(100, viewportBox.clientWidth);
  const h = Math.max(100, viewportBox.clientHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}
window.addEventListener("resize", resizeViewport);
new ResizeObserver(resizeViewport).observe(viewportBox);
resizeViewport();

function animate() {
  requestAnimationFrame(animate);
  if (state.autoRotate && state.currentMeshGroup) {
    state.currentMeshGroup.rotation.y += 0.008;
  }
  controls.update();
  renderer.render(scene, camera);
}
animate();

function applyMaterialMode() {
  if (!state.currentMeshGroup) return;
  const meshes = [];
  state.currentMeshGroup.traverse((obj) => {
    if (obj.isMesh) meshes.push(obj);
  });
  const isMultipart = meshes.length > 1;

  const baseMat =
    state.materialMode === "wire"
      ? new THREE.MeshStandardMaterial({ color: 0xf59e0b, wireframe: true })
      : state.materialMode === "clay"
      ? new THREE.MeshStandardMaterial({ color: 0xd6cfc2, roughness: 0.72, metalness: 0.04 })
      : isMultipart
      ? new THREE.MeshStandardMaterial({ color: 0x2d3444, roughness: 0.56, metalness: 0.08 })
      : new THREE.MeshStandardMaterial({ color: 0xe8c088, roughness: 0.48, metalness: 0.06 });

  const accentMat =
    state.materialMode === "wire"
      ? new THREE.MeshStandardMaterial({ color: 0x34d399, wireframe: true })
      : state.materialMode === "clay"
      ? new THREE.MeshStandardMaterial({ color: 0xc97b52, roughness: 0.68, metalness: 0.04 })
      : new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.42, metalness: 0.08 });

  for (const obj of meshes) {
    if (state.materialMode === "ams" && obj.userData.origMaterial && (isMultipart || obj.userData.hasCustomColor)) {
      obj.material = obj.userData.origMaterial;
    } else {
      const label = ((obj.name || "") + " " + (obj.parent?.name || "")).toLowerCase();
      obj.material = isMultipart && label.includes("tasarim") ? accentMat : baseMat;
    }
    obj.castShadow = true;
    obj.receiveShadow = true;
  }
}

function resetCameraToModel() {
  if (!state.currentMeshGroup) {
    camera.position.set(130, 120, 145);
    controls.target.set(0, 28, 0);
    controls.update();
    return;
  }
  const box = new THREE.Box3().setFromObject(state.currentMeshGroup);
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z, 40);
  controls.target.copy(center);
  camera.position.set(center.x + maxDim * 1.45, center.y + maxDim * 1.1, center.z + maxDim * 1.55);
  controls.update();
}

function loadGlbIntoViewer(glbUrl) {
  if (!glbUrl) return;
  el("viewportEmpty").classList.add("hidden");
  gltfLoader.load(glbUrl + "?t=" + Date.now(), (gltf) => {
    if (state.currentMeshGroup) {
      scene.remove(state.currentMeshGroup);
    }
    const root = gltf.scene;
    root.traverse((obj) => {
      if (obj.isMesh) {
        const mat = obj.material;
        const hasVtxColor = Boolean(obj.geometry?.attributes?.color);
        let hasCustomColor = hasVtxColor;
        if (mat) {
          if (typeof mat.roughness === "number") mat.roughness = 0.56;
          if (typeof mat.metalness === "number") mat.metalness = 0.04;
          if (hasVtxColor) mat.vertexColors = true;
          if (mat.color) {
            const hex = mat.color.getHex();
            if (hex !== 0xffffff && hex !== 0xcccccc) hasCustomColor = true;
          }
          mat.needsUpdate = true;
        }
        obj.userData.origMaterial = mat;
        obj.userData.hasCustomColor = hasCustomColor;
      }
    });
    // Rotate Z-up exported GLB into Three.js Y-up plate orientation and seat minY at 0
    root.rotation.x = -Math.PI / 2;
    root.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(root);
    root.position.y -= box.min.y;
    root.position.x -= (box.min.x + box.max.x) / 2;
    root.position.z -= (box.min.z + box.max.z) / 2;

    state.currentMeshGroup = root;
    applyMaterialMode();
    scene.add(root);
    resetCameraToModel();
  });
}

// ---------------- UI Rendering ----------------
function renderEngines() {
  const list = el("engineList");
  list.innerHTML = "";
  for (const eng of state.engines) {
    const card = document.createElement("div");
    card.className = "engine-card" + (eng.id === state.selectedEngine ? " active" : "");
    card.innerHTML = `
      <div class="engine-top">
        <span class="engine-name">${eng.name}</span>
        <span class="engine-badge">${eng.badge}</span>
      </div>
      <div class="engine-desc">${eng.desc}</div>
    `;
    card.onclick = () => selectEngine(eng.id);
    list.appendChild(card);
  }
  const active = state.engines.find((e) => e.id === state.selectedEngine);
  if (active) el("activeEngineBadge").textContent = active.name;
}

function selectEngine(engineId) {
  state.selectedEngine = engineId;
  if (engineId === "hunyuan2_mv" && !state.multiViewOpen) {
    toggleMultiView(true);
  }
  renderEngines();
}

function renderHistory() {
  const list = el("historyList");
  if (!state.history.length) {
    list.innerHTML = '<div class="history-empty">Henüz proje üretilmedi.</div>';
    return;
  }
  list.innerHTML = "";
  for (const item of state.history) {
    const row = document.createElement("div");
    row.className = "history-item";
    row.innerHTML = `
      <div style="min-width:0;flex:1;">
        <div class="history-title">${escapeHtml(item.title || "3D Model")}</div>
        <div class="history-sub">${escapeHtml(item.engine_used || "")} · ${item.created_at || ""}</div>
      </div>
      <button class="history-del" title="Sil">×</button>
    `;
    row.onclick = (ev) => {
      if (ev.target.classList.contains("history-del")) return;
      showRecordInStudio(item);
    };
    row.querySelector(".history-del").onclick = async (ev) => {
      ev.stopPropagation();
      const resp = await fetch(`/api/history/${encodeURIComponent(item.id)}`, { method: "DELETE" });
      if (resp.ok) {
        const data = await resp.json();
        state.history = data.history || [];
        renderHistory();
      }
    };
    list.appendChild(row);
  }
}

function renderModelsModal() {
  const grid = el("modelsGrid");
  grid.innerHTML = "";
  for (const m of state.models) {
    const row = document.createElement("div");
    row.className = "model-row";
    row.innerHTML = `
      <div>
        <div class="model-row-title">${m.name} <span style="color:var(--text-dim);font-weight:400;">(${m.size_gb})</span></div>
        <div class="model-row-sub">${m.desc}</div>
      </div>
      <div>
        ${
          m.cached
            ? '<span class="badge-ready">✓ İndirildi &amp; Hazır</span>'
            : `<button class="btn-dl-model" data-model="${m.id}">⬇️ İndir</button>`
        }
      </div>
    `;
    const btn = row.querySelector(".btn-dl-model");
    if (btn) {
      btn.onclick = () => startModelDownload(m.id, btn);
    }
    grid.appendChild(row);
  }
}

async function startModelDownload(modelId, btn) {
  btn.disabled = true;
  btn.textContent = "Başlatılıyor...";
  const resp = await fetch("/api/models/download", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_id: modelId }),
  });
  const { job_id } = await resp.json();
  const poll = setInterval(async () => {
    const jr = await fetch(`/api/jobs/${job_id}`);
    const j = await jr.json();
    btn.textContent = `${j.percent || 5}%`;
    el("settingsMsg").textContent = j.message || "";
    if (j.done) {
      clearInterval(poll);
      if (j.error) {
        btn.disabled = false;
        btn.textContent = "Tekrar Dene";
        el("settingsMsg").textContent = "Hata: " + j.error;
      } else {
        await fetchStatus();
      }
    }
  }, 900);
}

function setExportLink(anchor, url) {
  if (url) {
    anchor.href = url;
    anchor.classList.remove("disabled");
  } else {
    anchor.removeAttribute("href");
    anchor.classList.add("disabled");
  }
}

function showRecordInStudio(rec) {
  el("welcomeState").classList.add("hidden");
  el("artifactTitle").textContent = rec.title || "3D Model";

  const dims = rec.dimensions_mm || [0, 0, 0];
  el("telDims").textContent = `${dims[0]}×${dims[1]}×${dims[2]} mm`;
  el("telFaces").textContent = (rec.face_count || 0).toLocaleString("tr-TR");
  el("telWatertight").textContent = rec.is_watertight ? "✓ Watertight" : "Onarılmış";
  el("telPla").textContent = `~${rec.pla_grams || 0} g`;

  setExportLink(el("dl3mf"), rec.threemf_url);
  setExportLink(el("dlStl"), rec.stl_url);
  setExportLink(el("dlObj"), rec.obj_url);

  loadGlbIntoViewer(rec.glb_url);

  // Append summary card if feed is empty
  if (!el("messages").children.length) {
    appendResultCard(rec);
  }
}

function appendResultCard(rec, targetCard = null) {
  const card = targetCard || document.createElement("div");
  card.className = "msg-card msg-ai";
  const t = rec.telemetry || {};
  const dims = rec.dimensions_mm || [0, 0, 0];
  const vp = rec.vision_plan || t.vision_plan || null;
  const palette = rec.ams_palette || t.ams_palette || vp?.ams_palette || [];
  const roleMap = {
    base_body: "Ana Gövde",
    mid_surface: "Orta Yüzey",
    raised_detail: "Kabartma",
    recessed_cavity: "İçe Oyuk",
  };
  const swatchHtml = palette.length
    ? `<div class="ams-swatch-row">${palette
        .map(
          (p) =>
            `<span class="ams-swatch-pill" title="${escapeHtml(p.hex || "")}"><span class="ams-dot" style="background:${escapeHtml(p.hex || "#E8C088")};"></span><span>AMS ${p.slot} · ${escapeHtml(p.name_tr || "")}</span><span class="ams-role">${escapeHtml(roleMap[p.role] || "")}</span></span>`
        )
        .join("")}</div>`
    : "";
  const visionHtml = vp
    ? `<div class="vision-plan-box"><div class="vision-plan-head"><span>🧠 ${escapeHtml(vp.object_name_tr || "AI Tasarım Planı")}</span><span class="vision-provider">${escapeHtml(vp.provider || "")}</span></div><div class="vision-plan-text">${escapeHtml(vp.thinking_summary_tr || "")}</div>${swatchHtml}</div>`
    : swatchHtml;

  card.innerHTML = `
    <div class="msg-head">
      <span>✅ ${escapeHtml(rec.engine_used)}</span>
      <span>${t.elapsed_sec ? t.elapsed_sec + " sn · " : ""}${t.peak_vram_gb ? t.peak_vram_gb + " GB VRAM" : ""}</span>
    </div>
    <div class="result-grid">
      ${
        rec.cutout_url
          ? `<div class="cutout-box"><img src="${rec.cutout_url}?t=${Date.now()}" alt="Siluet"/><div class="cutout-cap">AI Temiz Siluet</div></div>`
          : '<div></div>'
      }
      <div class="result-details">
        <div><strong>${escapeHtml(rec.title)}</strong> başarıyla üretildi ve Z=0 tabanına oturtuldu. Sağ panelden 360° inceleyip doğrudan <strong>.3MF (Bambu Studio)</strong> indirebilirsiniz.</div>
        <div class="result-kv">
          <span class="kv-badge">📏 ${dims[0]} × ${dims[1]} × ${dims[2]} mm</span>
          <span class="kv-badge">🔺 ${(rec.face_count || 0).toLocaleString("tr-TR")} üçgen</span>
          ${t.part_count > 1 ? `<span class="kv-badge">🎨 ${t.part_count} Renkli AMS .3MF</span>` : ""}
          ${t.auto_rescued_view ? `<span class="kv-badge">🛡️ Çelişen Açı Koruması: En Net Açı Kullanıldı</span>` : ""}
          <span class="kv-badge">${rec.is_watertight ? "🟢 Su Sızdırmaz" : "🟡 Onarılmış"}</span>
          <span class="kv-badge">🧵 ~${rec.pla_grams || 0} g PLA</span>
        </div>
        ${visionHtml}
      </div>
    </div>
  `;
  if (!targetCard) el("messages").appendChild(card);
  el("feed").scrollTop = el("feed").scrollHeight;
}

// ---------------- File Slots & Drag/Paste ----------------
function setAngleFile(angle, file) {
  state.files[angle] = file || null;
  const prev = el("prev" + angle.charAt(0).toUpperCase() + angle.slice(1));
  const clearBtn = document.querySelector(`[data-clear="${angle}"]`);
  if (file) {
    const url = URL.createObjectURL(file);
    prev.innerHTML = `<img src="${url}" alt="${angle}" />`;
    clearBtn.classList.remove("hidden");
  } else {
    const labels = { front: "Ön / Ana Foto", left: "Sol Açı", back: "Arka Açı", right: "Sağ Açı" };
    prev.innerHTML = `<span class="slot-plus">+</span><span class="slot-label">${labels[angle]}</span>`;
    clearBtn.classList.add("hidden");
  }
  const count = Object.values(state.files).filter(Boolean).length;
  if (count >= 2 && state.selectedEngine !== "hunyuan2_mv") {
    selectEngine("hunyuan2_mv");
  }
  updatePromptModeHint();
}

function updatePromptModeHint() {
  const hint = el("promptModeHint");
  if (!hint) return;
  const provider = el("conceptProvider")?.value || "local_upload";
  const hasImage = Object.values(state.files).some(Boolean);
  const hasPrompt = (el("promptInput")?.value || "").trim().length > 0;
  hint.classList.toggle("hidden", !(provider === "local_upload" && hasImage && hasPrompt));
}

if (el("promptInput")) {
  el("promptInput").addEventListener("input", updatePromptModeHint);
}
if (el("conceptProvider")) {
  el("conceptProvider").addEventListener("change", updatePromptModeHint);
}

for (const angle of ["front", "left", "back", "right"]) {
  const inp = el("file" + angle.charAt(0).toUpperCase() + angle.slice(1));
  inp.onchange = () => {
    if (inp.files && inp.files[0]) setAngleFile(angle, inp.files[0]);
  };
  document.querySelector(`[data-clear="${angle}"]`).onclick = (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    inp.value = "";
    setAngleFile(angle, null);
  };
}

function toggleMultiView(forceState) {
  state.multiViewOpen = typeof forceState === "boolean" ? forceState : !state.multiViewOpen;
  el("btnToggleMultiView").classList.toggle("active", state.multiViewOpen);
  document.querySelectorAll(".mv-only").forEach((n) => {
    n.classList.toggle("hidden", !state.multiViewOpen);
  });
}
el("btnToggleMultiView").onclick = () => toggleMultiView();

// ---------------- 3D Template & Design Mesh Handlers ----------------
function isMeshFile(file) {
  if (!file || !file.name) return false;
  return /\.(stl|3mf|obj|glb|gltf)$/i.test(file.name);
}

function toggleTemplatePanel(forceState) {
  state.templateOpen = typeof forceState === "boolean" ? forceState : !state.templateOpen;
  el("btnToggleTemplate").classList.toggle("active", state.templateOpen);
  el("templatePanel").classList.toggle("hidden", !state.templateOpen);
}
el("btnToggleTemplate").onclick = () => toggleTemplatePanel();

function updateTemplateLockUI() {
  const hasTpl = Boolean(state.templateFile || state.templateId);
  el("sizeParamsWrap").classList.toggle("hidden", hasTpl);
  el("templateLockPill").classList.toggle("hidden", !hasTpl);
}

async function handleTemplateUpload(file) {
  if (!file) {
    state.templateFile = null;
    state.templateId = "";
    state.templateInfo = null;
    el("fileTemplate").value = "";
    el("tplFileCard").classList.remove("has-file");
    el("tplClearBtn").classList.add("hidden");
    el("tplMetaBar").classList.add("hidden");
    el("tplBoxLabel").textContent = "Kılıf, plaka veya kalıbı seçin ya da sürükleyin (1:1 mm korunur)";
    updateTemplateLockUI();
    return;
  }

  toggleTemplatePanel(true);
  state.templateFile = file;
  state.templateId = "";
  el("tplFileCard").classList.add("has-file");
  el("tplClearBtn").classList.remove("hidden");
  el("tplBoxLabel").textContent = `${file.name} analiz ediliyor...`;
  updateTemplateLockUI();

  const fd = new FormData();
  fd.append("template_file", file);
  try {
    const resp = await fetch("/api/template/inspect", { method: "POST", body: fd });
    const info = await resp.json();
    if (!resp.ok) throw new Error(info.detail || "Kalıp analiz edilemedi.");

    state.templateId = info.template_id;
    state.templateInfo = info;
    const d = info.dimensions_mm || [0, 0, 0];
    el("tplBoxLabel").textContent = info.template_filename || file.name;
    el("tplDimsBadge").textContent = `📏 ${d[0]} × ${d[1]} × ${d[2]} mm (1:1 Korundu)`;
    el("tplSideBadge").textContent = `🎯 ${info.detected_side_label || info.detected_side}`;
    el("tplMetaBar").classList.remove("hidden");

    el("artifactTitle").textContent = `${file.name} (Kalıp Önizleme)`;
    el("telDims").textContent = `${d[0]}×${d[1]}×${d[2]} mm`;
    el("telFaces").textContent = (info.face_count || 0).toLocaleString("tr-TR");
    el("telWatertight").textContent = info.is_watertight ? "✓ Watertight" : "Onarıldı";
    el("telPla").textContent = "Kalıp";
    if (info.preview_glb_url) loadGlbIntoViewer(info.preview_glb_url);
  } catch (err) {
    el("tplBoxLabel").textContent = "Hata: " + err.message;
    state.templateFile = null;
    state.templateId = "";
    el("tplFileCard").classList.remove("has-file");
    el("tplClearBtn").classList.add("hidden");
    updateTemplateLockUI();
  }
}

function handleDesignMeshFile(file) {
  state.designMeshFile = file || null;
  if (file) {
    el("dmFileCard").classList.add("has-file");
    el("dmClearBtn").classList.remove("hidden");
    el("dmBoxLabel").textContent = file.name;
  } else {
    el("fileDesignMesh").value = "";
    el("dmFileCard").classList.remove("has-file");
    el("dmClearBtn").classList.add("hidden");
    el("dmBoxLabel").textContent = "Boş bırakırsanız Ön Foto veya Prompt tasarıma dönüşür";
  }
}

el("fileTemplate").onchange = () => {
  const f = el("fileTemplate").files?.[0];
  if (f) handleTemplateUpload(f);
};
el("tplClearBtn").onclick = (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  handleTemplateUpload(null);
};

el("fileDesignMesh").onchange = () => {
  const f = el("fileDesignMesh").files?.[0];
  if (f) handleDesignMeshFile(f);
};
el("dmClearBtn").onclick = (ev) => {
  ev.preventDefault();
  ev.stopPropagation();
  handleDesignMeshFile(null);
};

el("templateApplyMode").onchange = () => {
  const m = el("templateApplyMode").value;
  const depthMap = { inlay: "0.8", engrave: "0.8", emboss: "1.6", sculpture_3d: "8.0" };
  el("templateDepthMm").value = depthMap[m] || "1.0";
};

// Drag & Drop + Clipboard Paste
const composer = el("composer");
for (const target of [el("feed"), composer]) {
  target.addEventListener("dragover", (e) => {
    e.preventDefault();
    composer.classList.add("dragover");
  });
  target.addEventListener("dragleave", () => composer.classList.remove("dragover"));
  target.addEventListener("drop", (e) => {
    e.preventDefault();
    composer.classList.remove("dragover");
    const allFiles = [...(e.dataTransfer?.files || [])];
    const meshFiles = allFiles.filter(isMeshFile);
    const imgFiles = allFiles.filter((f) => f.type.startsWith("image/"));

    if (meshFiles.length) {
      if (!state.templateId && !state.templateFile) {
        handleTemplateUpload(meshFiles[0]);
        if (meshFiles[1]) handleDesignMeshFile(meshFiles[1]);
      } else {
        handleDesignMeshFile(meshFiles[0]);
      }
    }

    if (imgFiles.length) {
      const order = ["front", "left", "back", "right"];
      if (imgFiles.length > 1) toggleMultiView(true);
      imgFiles.slice(0, 4).forEach((f, idx) => {
        const slot = order.find((k) => !state.files[k]) || order[idx];
        setAngleFile(slot, f);
      });
    }
  });
}

window.addEventListener("paste", (e) => {
  const items = [...(e.clipboardData?.items || [])];
  const imgItem = items.find((it) => it.type.startsWith("image/"));
  if (imgItem) {
    const file = imgItem.getAsFile();
    if (file) setAngleFile("front", file);
  }
});

// ---------------- Generate Pipeline ----------------
el("btnGenerate").onclick = async () => {
  if (state.busy) return;
  const provider = el("conceptProvider").value;
  const promptTr = el("promptInput").value.trim();
  const hasTemplate = Boolean(state.templateId || state.templateFile);
  const hasImage = Object.values(state.files).some(Boolean);
  const hasDesignMesh = Boolean(state.designMeshFile);

  if (hasTemplate) {
    if (!hasImage && !hasDesignMesh && (provider === "local_upload" || !promptTr)) {
      alert("3D kalıba uygulanacak tasarım için fotoğraf/logo yükleyin, 3D tasarım dosyası seçin veya Gemini/OpenAI ile prompt yazın.");
      return;
    }
  } else {
    if (provider === "local_upload" && !hasImage) {
      alert("Lütfen bir fotoğraf yükleyin (veya sürükleyip bırakın / Ctrl+V ile yapıştırın).");
      return;
    }
    if (provider !== "local_upload" && !promptTr && !state.files.front) {
      alert("Lütfen Türkçe bir 3D model fikri yazın.");
      return;
    }
  }

  state.busy = true;
  el("btnGenerate").disabled = true;
  el("welcomeState").classList.add("hidden");

  // User message card
  const userCard = document.createElement("div");
  userCard.className = "msg-card msg-user";
  const angleLabels = { front: "Ön", left: "Sol", back: "Arka", right: "Sağ" };
  const thumbs = Object.entries(state.files)
    .filter(([, f]) => Boolean(f))
    .map(([k, f]) => `<img src="${URL.createObjectURL(f)}" title="${angleLabels[k]}" />`)
    .join("");
  const tplLine = hasTemplate
    ? `<div style="font-size:11.5px;color:#fbbf24;margin-top:4px;">🧩 Kalıp: ${escapeHtml(state.templateInfo?.template_filename || state.templateFile?.name || "3D Kalıp")} (${escapeHtml(el("templateApplyMode").selectedOptions[0]?.textContent || "")})</div>`
    : "";
  userCard.innerHTML = `
    <div class="msg-head"><span>Siz</span><span>${hasTemplate ? "3D Kalıp + Tasarım" : el("activeEngineBadge").textContent}</span></div>
    <div>${escapeHtml(promptTr || (hasTemplate ? "Yüklenen kalıp üzerine özel tasarım uygulaması" : "Yüklenen fotoğraftan yüksek kaliteli 3D üretim"))}</div>
    ${tplLine}
    ${thumbs ? `<div class="msg-thumbs">${thumbs}</div>` : ""}
  `;
  el("messages").appendChild(userCard);

  // Live AI progress card
  const aiCard = document.createElement("div");
  aiCard.className = "msg-card msg-ai";
  aiCard.innerHTML = `
    <div class="msg-head"><span>3D Üretim Başmühendisi</span><span id="livePct">2%</span></div>
    <div class="progress-wrap">
      <div class="progress-track"><div class="progress-fill" id="liveBar"></div></div>
      <div class="progress-label" id="liveMsg">İşlem başlatılıyor...</div>
    </div>
  `;
  el("messages").appendChild(aiCard);
  el("feed").scrollTop = el("feed").scrollHeight;

  const form = new FormData();
  if (state.files.front) form.append("front_image", state.files.front);
  if (state.files.left) form.append("left_image", state.files.left);
  if (state.files.back) form.append("back_image", state.files.back);
  if (state.files.right) form.append("right_image", state.files.right);
  if (state.templateId) {
    form.append("template_id", state.templateId);
  } else if (state.templateFile) {
    form.append("template_file", state.templateFile);
  }
  if (state.designMeshFile) form.append("design_mesh_file", state.designMeshFile);
  form.append("prompt_tr", promptTr);
  form.append("concept_provider", provider);
  form.append("engine", state.selectedEngine);
  form.append("quality_mode", el("qualityMode").value);
  const widthMm = (el("widthMmInput").value || "").trim();
  const heightMm = (el("heightMmInput").value || "").trim();
  form.append("target_size_mm", heightMm || widthMm || "80");
  form.append("target_width_mm", widthMm);
  form.append("target_height_mm", heightMm);
  form.append("base_cut_mm", "0.8");
  form.append("multicolor_ams", el("multicolorAmsCheck")?.checked ? "true" : "false");
  form.append("use_ai_vision", el("aiVisionCheck")?.checked ? "true" : "false");
  if (hasTemplate) {
    form.append("template_apply_mode", el("templateApplyMode").value);
    form.append("template_surface_side", el("templateSurfaceSide").value);
    form.append("template_fit_mode", el("templateFitMode").value);
    form.append("template_extract_mode", el("templateExtractMode")?.value || "auto");
    form.append("template_scale_pct", el("templateScalePct").value || "68");
    form.append("template_depth_mm", el("templateDepthMm").value || "0.8");
    form.append("template_offset_x_mm", el("templateOffsetX").value || "0");
    form.append("template_offset_y_mm", el("templateOffsetY").value || "0");
    form.append("template_rotation_deg", el("templateRotation").value || "0");
    form.append("template_invert", el("templateInvert").checked ? "true" : "false");
    form.append("template_multipart_3mf", el("templateMultipart3mf").checked ? "true" : "false");
  }

  try {
    const resp = await fetch("/api/generate", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "İstek başlatılamadı.");

    const jobId = data.job_id;
    const poll = setInterval(async () => {
      try {
        const jr = await fetch(`/api/jobs/${jobId}`);
        const job = await jr.json();
        const bar = aiCard.querySelector("#liveBar");
        const pct = aiCard.querySelector("#livePct");
        const msg = aiCard.querySelector("#liveMsg");
        if (bar) bar.style.width = `${job.percent || 5}%`;
        if (pct) pct.textContent = `${job.percent || 5}%`;
        if (msg) msg.textContent = job.message || "";

        if (job.done) {
          clearInterval(poll);
          state.busy = false;
          el("btnGenerate").disabled = false;
          if (job.error) {
            aiCard.innerHTML = `<div class="msg-head"><span>Hata</span></div><div style="color:#fca5a5;">❌ ${escapeHtml(job.error)}</div>`;
          } else if (job.result) {
            appendResultCard(job.result, aiCard);
            showRecordInStudio(job.result);
            await fetchStatus();
          }
        }
      } catch (err) {
        clearInterval(poll);
        state.busy = false;
        el("btnGenerate").disabled = false;
      }
    }, 600);
  } catch (err) {
    state.busy = false;
    el("btnGenerate").disabled = false;
    aiCard.innerHTML = `<div class="msg-head"><span>Hata</span></div><div style="color:#fca5a5;">❌ ${escapeHtml(err.message)}</div>`;
  }
};

// ---------------- Controls & Modals ----------------
el("btnNewProject").onclick = () => {
  el("messages").innerHTML = "";
  el("welcomeState").classList.remove("hidden");
  el("promptInput").value = "";
  for (const a of ["front", "left", "back", "right"]) {
    el("file" + a.charAt(0).toUpperCase() + a.slice(1)).value = "";
    setAngleFile(a, null);
  }
  handleTemplateUpload(null);
  handleDesignMeshFile(null);
  updatePromptModeHint();
};

el("btnToggleSidebar").onclick = () => {
  document.querySelector(".app-shell").classList.toggle("sidebar-collapsed");
};
el("btnToggleViewer").onclick = () => {
  document.querySelector(".app-shell").classList.toggle("viewer-collapsed");
};

document.querySelectorAll("[data-mat]").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll("[data-mat]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.materialMode = btn.dataset.mat;
    applyMaterialMode();
  };
});

el("btnAutoRotate").onclick = () => {
  state.autoRotate = !state.autoRotate;
  el("btnAutoRotate").classList.toggle("active", state.autoRotate);
};
el("btnResetCam").onclick = resetCameraToModel;

el("btnOpenFolder").onclick = () => fetch("/api/open-folder", { method: "POST" });

el("btnOpenSettings").onclick = () => {
  renderModelsModal();
  el("settingsModal").classList.remove("hidden");
};
el("btnCloseSettings").onclick = () => el("settingsModal").classList.add("hidden");
el("settingsModal").onclick = (e) => {
  if (e.target === el("settingsModal")) el("settingsModal").classList.add("hidden");
};

el("btnSaveSettings").onclick = async () => {
  el("settingsMsg").textContent = "Kaydediliyor ve test ediliyor...";
  const resp = await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      openai_key: el("inpOpenAI").value,
      gemini_key: el("inpGemini").value,
    }),
  });
  const d = await resp.json();
  el("settingsMsg").textContent = `OpenAI: ${d.openai_msg} | Gemini: ${d.gemini_msg}`;
};

function escapeHtml(s) {
  return String(s || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function fetchStatus() {
  const resp = await fetch("/api/status");
  const data = await resp.json();
  state.engines = data.engines || [];
  state.models = data.models || [];
  state.history = data.history || [];

  const gpu = data.gpu || {};
  const dot = el("gpuPill").querySelector(".dot");
  dot.className = "dot " + (gpu.cuda ? "dot-green" : "dot-amber");
  el("gpuText").textContent = gpu.badge || "Hazır";

  renderEngines();
  renderHistory();
  renderModelsModal();

  if (state.history.length && !state.currentMeshGroup) {
    showRecordInStudio(state.history[0]);
  }
}

fetchStatus();
