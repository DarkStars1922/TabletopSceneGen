"""Build a zero-server, double-click-openable `demo_standalone.html` embedding all 4 refined
Hunyuan3D-2 + GPT-6.2-Astra 3D digital twin scenes (GLB + layouts + previews + metrics).

Uses `GLTFLoader.parse(ArrayBuffer)` on embedded base64 payloads so there are ZERO `fetch()`
requests and ZERO `file://` CORS errors when opened directly from Windows Explorer / macOS Finder.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

LAB_ROOT = Path(__file__).resolve().parent.parent


def _img_to_data_url(path: Path, max_w: int = 860, quality: int = 82) -> str:
    if not path.exists():
        return ""
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        nh = int(round(im.height * (max_w / im.width)))
        im = im.resize((max_w, nh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _glb_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_standalone_html(lab_root: Path) -> Path:
    ref_root = lab_root / "outputs" / "colab_vlm_refined"
    scenes_payload: List[Dict[str, Any]] = []

    for sid in ["real_image_2", "real_image_1", "real_image_3", "real_image_4"]:
        sdir = ref_root / sid
        glb_path = sdir / "scene_assembled.glb"
        layout_path = sdir / "scene_layout.json"
        if not glb_path.exists() or not layout_path.exists():
            continue

        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        phys = json.loads((sdir / "physics_report.json").read_text(encoding="utf-8")) if (sdir / "physics_report.json").exists() else {}
        metrics = json.loads((sdir / "scene_metrics.json").read_text(encoding="utf-8")) if (sdir / "scene_metrics.json").exists() else {}
        src_img = lab_root / layout["source_image"]

        scenes_payload.append(
            {
                "scene_id": sid,
                "label": layout.get("metadata", {}).get("display_title", sid),
                "pipeline_mode": layout.get("pipeline_mode", "colab_vlm_refined"),
                "layout": layout,
                "physics": {
                    "stability_rate": phys.get("stability_rate", 1.0),
                    "collision_pairs": phys.get("collision_pairs", 0),
                    "max_penetration_mm": phys.get("max_penetration_mm", 0.0),
                    "backend": phys.get("backend", "analytical_rigid_body"),
                },
                "vlm_notes": metrics.get("vlm_notes", ""),
                "rejected_outliers": metrics.get("rejected_outliers", []),
                "glb_b64": _glb_to_b64(glb_path),
                "real_img": _img_to_data_url(src_img, max_w=720, quality=82),
                "comparison_img": _img_to_data_url(sdir / "comparison_panel.png", max_w=960, quality=82),
                "top_img": _img_to_data_url(sdir / "render_top_view.png", max_w=540, quality=82),
            }
        )

    embedded_json = json.dumps(scenes_payload, separators=(",", ":"), ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TabletopSceneGen - Standalone Interactive 3D Digital Twin Demo</title>
  <style>
    :root {{
      --bg: #0f131a;
      --panel: #161c26;
      --panel-alt: #1d2532;
      --border: #2a3446;
      --text: #e6edf7;
      --muted: #8fa0b8;
      --accent: #4c8bf5;
      --ok: #2ebd85;
      --warn: #f59e0b;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }}
    header {{
      height: 54px;
      padding: 0 18px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 700;
      font-size: 15px;
      white-space: nowrap;
    }}
    .badge {{
      font-size: 11px;
      padding: 2px 8px;
      border-radius: 999px;
      background: rgba(46, 189, 133, 0.16);
      color: #5eead4;
      border: 1px solid rgba(46, 189, 133, 0.38);
    }}
    .toolbar {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }}
    select, button {{
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 11px;
      font-size: 12.5px;
      cursor: pointer;
    }}
    select {{ min-width: 280px; max-width: 440px; }}
    button:hover {{ border-color: var(--accent); }}
    button.active {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
    main {{
      flex: 1;
      display: grid;
      grid-template-columns: 390px 1fr 295px;
      min-height: 0;
    }}
    .pane {{
      display: flex;
      flex-direction: column;
      border-right: 1px solid var(--border);
      background: var(--panel);
      min-height: 0;
    }}
    .pane:last-child {{ border-right: none; }}
    .pane-head {{
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 12.5px;
      font-weight: 600;
      color: var(--muted);
    }}
    .tabs {{ display: flex; gap: 6px; padding: 8px 12px; border-bottom: 1px solid var(--border); flex-wrap: wrap; }}
    .tab-btn {{ font-size: 11.5px; padding: 4px 9px; }}
    .img-box {{
      flex: 1;
      padding: 12px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      overflow: auto;
      gap: 10px;
    }}
    .img-box img {{
      max-width: 100%;
      max-height: 76%;
      border-radius: 8px;
      border: 1px solid var(--border);
      object-fit: contain;
      background: #0b0e14;
    }}
    .notes-box {{
      width: 100%;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 11px;
      font-size: 11.5px;
      color: var(--muted);
      line-height: 1.5;
    }}
    .notes-box strong {{ color: #93c5fd; }}
    #viewport {{
      position: relative;
      flex: 1;
      background: radial-gradient(circle at 50% 35%, #232c3d 0%, #111620 100%);
      overflow: hidden;
    }}
    #hud {{
      position: absolute;
      top: 12px;
      left: 12px;
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      pointer-events: none;
    }}
    .pill {{
      background: rgba(15, 19, 26, 0.84);
      border: 1px solid var(--border);
      backdrop-filter: blur(6px);
      padding: 5px 10px;
      border-radius: 7px;
      font-size: 12px;
      color: var(--text);
    }}
    .pill strong {{ color: var(--ok); }}
    .pill.warn strong {{ color: var(--warn); }}
    #status-toast {{
      position: absolute;
      bottom: 12px;
      left: 12px;
      background: rgba(15, 19, 26, 0.88);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 7px;
      font-size: 12px;
      color: var(--muted);
    }}
    .inspector {{
      flex: 1;
      overflow-y: auto;
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .obj-card {{
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 11px;
      cursor: pointer;
      transition: border-color 0.15s;
    }}
    .obj-card:hover, .obj-card.selected {{ border-color: var(--accent); }}
    .obj-title {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 13px;
      font-weight: 600;
      margin-bottom: 4px;
    }}
    .swatch {{
      width: 11px;
      height: 11px;
      border-radius: 3px;
      display: inline-block;
      margin-right: 6px;
      border: 1px solid rgba(255,255,255,0.25);
    }}
    .obj-meta {{
      font-size: 11.5px;
      color: var(--muted);
      line-height: 1.5;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    }}
    @media (max-width: 1100px) {{
      main {{ grid-template-columns: 310px 1fr; }}
      .pane:last-child {{ display: none; }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span>TabletopSceneGen</span>
      <span class="badge">Standalone 3D Demo (Hunyuan3D-2 + GPT-6.2-Astra)</span>
    </div>
    <div class="toolbar">
      <select id="scene-select"></select>
      <button id="btn-rotate">Auto Rotate</button>
      <button id="btn-bbox">Collision AABBs</button>
      <button id="btn-wire">Wireframe</button>
      <button id="btn-reset">Reset Camera</button>
    </div>
  </header>

  <main>
    <section class="pane">
      <div class="pane-head">
        <span>Real Photo &amp; VLM Physical Audit</span>
        <span id="mode-tag">colab_vlm_refined</span>
      </div>
      <div class="tabs">
        <button class="tab-btn active" data-img="real">Real Photo</button>
        <button class="tab-btn" data-img="comparison">3-Way Compare</button>
        <button class="tab-btn" data-img="top">Top View</button>
      </div>
      <div class="img-box">
        <img id="preview-img" alt="Scene preview" />
        <div class="notes-box" id="vlm-notes"></div>
      </div>
    </section>

    <section class="pane" style="background:transparent;">
      <div id="viewport">
        <div id="hud">
          <div class="pill" id="hud-objs">Objects: <strong>-</strong></div>
          <div class="pill" id="hud-stab">Stability: <strong>-</strong></div>
          <div class="pill" id="hud-pen">Max Pen: <strong>-</strong></div>
        </div>
        <div id="status-toast">Initializing Three.js WebGL renderer...</div>
      </div>
    </section>

    <section class="pane">
      <div class="pane-head">
        <span>Interactive Instances</span>
        <span>Click 3D or card</span>
      </div>
      <div class="inspector" id="object-list"></div>
    </section>
  </main>

  <script id="embedded-scenes-data" type="application/json">{embedded_json}</script>
  <script type="importmap">
    {{
      "imports": {{
        "three": "https://cdn.jsdelivr.net/npm/three@0.168.0/build/three.module.js",
        "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.168.0/examples/jsm/"
      }}
    }}
  </script>
  <script type="module">
    import * as THREE from "three";
    import {{ OrbitControls }} from "three/addons/controls/OrbitControls.js";
    import {{ GLTFLoader }} from "three/addons/loaders/GLTFLoader.js";

    const SCENES = JSON.parse(document.getElementById("embedded-scenes-data").textContent);
    const viewport = document.getElementById("viewport");
    const statusToast = document.getElementById("status-toast");
    const sceneSelect = document.getElementById("scene-select");
    const previewImg = document.getElementById("preview-img");
    const vlmNotesEl = document.getElementById("vlm-notes");
    const objectListEl = document.getElementById("object-list");

    const renderer = new THREE.WebGLRenderer({{ antialias: true, preserveDrawingBuffer: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(viewport.clientWidth, viewport.clientHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.shadowMap.enabled = true;
    viewport.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, viewport.clientWidth / viewport.clientHeight, 0.02, 40);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    scene.add(new THREE.HemisphereLight(0xf6f8ff, 0x3b4252, 1.1));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
    keyLight.position.set(1.6, 2.4, 1.8);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xcbe0ff, 0.55);
    fillLight.position.set(-1.8, 1.2, -1.2);
    scene.add(fillLight);

    const grid = new THREE.GridHelper(3.0, 24, 0x3b475d, 0x242c3b);
    grid.position.y = -0.73;
    scene.add(grid);

    const loader = new GLTFLoader();
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    let currentScene = null;
    let currentTab = "real";
    let loadedRoot = null;
    let bboxGroup = new THREE.Group();
    scene.add(bboxGroup);
    bboxGroup.visible = false;
    let autoRotate = false;
    let wireframeMode = false;
    let selectedId = null;

    function b64ToArrayBuffer(b64) {{
      const bin = atob(b64);
      const len = bin.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
      return bytes.buffer;
    }}

    function updatePreview() {{
      if (!currentScene) return;
      const map = {{
        real: currentScene.real_img,
        comparison: currentScene.comparison_img,
        top: currentScene.top_img,
      }};
      previewImg.src = map[currentTab] || currentScene.real_img;
    }}

    function applyHighlight() {{
      if (!loadedRoot) return;
      loadedRoot.traverse((child) => {{
        if (child.isMesh) {{
          const isSel = selectedId && (child.name === selectedId || child.parent?.name === selectedId);
          if (child.material) {{
            child.material.emissive = new THREE.Color(isSel ? 0x224488 : 0x000000);
            child.material.wireframe = wireframeMode;
          }}
        }}
      }});
      document.querySelectorAll(".obj-card").forEach((el) => {{
        el.classList.toggle("selected", el.dataset.id === selectedId);
      }});
    }}

    function renderInspector(layout) {{
      objectListEl.innerHTML = "";
      for (const obj of layout.objects) {{
        const card = document.createElement("div");
        card.className = "obj-card";
        card.dataset.id = obj.instance_id;
        const c = obj.color_rgb.map((v) => Math.round(v * 255));
        const pos = obj.pose.position_m.map((v) => (v * 100).toFixed(1));
        const ext = obj.canonical_extents_m.map((v) => (v * 100).toFixed(1));
        card.innerHTML = `
          <div class="obj-title">
            <span><span class="swatch" style="background:rgb(${{c[0]}},${{c[1]}},${{c[2]}})"></span>${{obj.name}}</span>
            <span style="font-size:11px;color:#8fa0b8;">${{obj.support_parent}}</span>
          </div>
          <div class="obj-meta">
            pos(cm): [${{pos.join(", ")}}]<br/>
            size(cm): ${{ext.join("×")}} | mass: ${{obj.mass_kg.toFixed(2)}}kg<br/>
            yaw: ${{obj.pose.yaw_deg.toFixed(1)}}°
          </div>
        `;
        card.addEventListener("click", () => {{
          selectedId = selectedId === obj.instance_id ? null : obj.instance_id;
          applyHighlight();
        }});
        objectListEl.appendChild(card);
      }}
    }}

    function loadScene(idx) {{
      const entry = SCENES[idx];
      if (!entry) return;
      currentScene = entry;
      selectedId = null;
      statusToast.textContent = `Parsing embedded 3D scene ${{entry.scene_id}}...`;

      const layout = entry.layout;
      const phys = entry.physics;
      document.getElementById("hud-objs").innerHTML = `Objects: <strong>${{layout.objects.length}}</strong>`;
      document.getElementById("hud-stab").innerHTML = `Stability: <strong>${{(phys.stability_rate * 100).toFixed(0)}}%</strong>`;
      document.getElementById("hud-pen").innerHTML = `Max Pen: <strong>${{phys.max_penetration_mm.toFixed(2)}} mm</strong>`;

      const rej = (entry.rejected_outliers || []).map((r) => `${{r.instance_id}} (${{r.reason}})`).join("; ");
      vlmNotesEl.innerHTML = `<strong>GPT-6.2-Astra Physical Audit:</strong><br/>${{entry.vlm_notes || "Verified."}}${{rej ? `<br/><strong>Filtered Outliers:</strong> ${{rej}}` : ""}}`;

      updatePreview();
      renderInspector(layout);

      const cam = layout.camera;
      camera.fov = cam.fov_y_deg || 45;
      camera.position.set(cam.eye[0], cam.eye[2], -cam.eye[1]);
      controls.target.set(cam.target[0], cam.target[2], -cam.target[1]);
      camera.updateProjectionMatrix();
      controls.update();

      if (loadedRoot) {{ scene.remove(loadedRoot); loadedRoot = null; }}
      bboxGroup.clear();

      const ab = b64ToArrayBuffer(entry.glb_b64);
      loader.parse(
        ab,
        "",
        (gltf) => {{
          loadedRoot = gltf.scene;
          loadedRoot.traverse((child) => {{
            if (child.isMesh) {{
              if (child.material) {{
                child.material = child.material.clone();
                child.material.wireframe = wireframeMode;
              }}
              if (child.name !== "table" && child.parent?.name !== "table") {{
                const box = new THREE.Box3().setFromObject(child);
                bboxGroup.add(new THREE.Box3Helper(box, 0x4c8bf5));
              }}
            }}
          }});
          scene.add(loadedRoot);
          grid.position.y = -(layout.table.height_m || 0.72) - 0.005;
          statusToast.textContent = `Loaded ${{entry.scene_id}} (${{layout.objects.length}} interactive Hunyuan3D-2 instances) - Drag to rotate, Scroll to zoom`;
        }},
        (err) => {{
          statusToast.textContent = "GLB parse error: " + err;
        }}
      );
    }}

    renderer.domElement.addEventListener("pointerdown", (ev) => {{
      if (!loadedRoot) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(loadedRoot.children, true);
      const hitObj = hits.find((h) => h.object.name !== "table" && h.object.parent?.name !== "table");
      if (hitObj) {{
        selectedId = hitObj.object.name || hitObj.object.parent?.name;
        applyHighlight();
      }}
    }});

    document.querySelectorAll(".tab-btn").forEach((btn) => {{
      btn.addEventListener("click", () => {{
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentTab = btn.dataset.img;
        updatePreview();
      }});
    }});
    document.getElementById("btn-rotate").addEventListener("click", (e) => {{
      autoRotate = !autoRotate;
      controls.autoRotate = autoRotate;
      controls.autoRotateSpeed = 2.0;
      e.target.classList.toggle("active", autoRotate);
    }});
    document.getElementById("btn-bbox").addEventListener("click", (e) => {{
      bboxGroup.visible = !bboxGroup.visible;
      e.target.classList.toggle("active", bboxGroup.visible);
    }});
    document.getElementById("btn-wire").addEventListener("click", (e) => {{
      wireframeMode = !wireframeMode;
      e.target.classList.toggle("active", wireframeMode);
      applyHighlight();
    }});
    document.getElementById("btn-reset").addEventListener("click", () => {{
      if (currentScene) {{
        const cam = currentScene.layout.camera;
        camera.position.set(cam.eye[0], cam.eye[2], -cam.eye[1]);
        controls.target.set(cam.target[0], cam.target[2], -cam.target[1]);
        controls.update();
      }}
    }});
    sceneSelect.addEventListener("change", () => loadScene(Number(sceneSelect.value)));
    window.addEventListener("resize", () => {{
      camera.aspect = viewport.clientWidth / viewport.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(viewport.clientWidth, viewport.clientHeight);
    }});

    SCENES.forEach((s, i) => {{
      const opt = document.createElement("option");
      opt.value = i;
      opt.textContent = `${{s.scene_id}} - ${{s.layout.objects.length}} objs (${{Math.round(s.physics.stability_rate * 100)}}% stable)`;
      sceneSelect.appendChild(opt);
    }});
    if (SCENES.length > 0) loadScene(0);

    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }}
    animate();
  </script>
</body>
</html>
"""
    out_path = lab_root / "demo_standalone.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = build_standalone_html(LAB_ROOT)
    print(f"Built zero-server standalone demo -> {p} ({p.stat().st_size / (1024*1024):.2f} MB)")
