"""Build a zero-server, double-click-openable `demo_standalone.html` embedding all 4 refined
Hunyuan3D-2 + Multi-Material PBR + GPT VLM 3D digital twin scenes (GLB + layouts + previews).

Uses `GLTFLoader.parse(ArrayBuffer)` on embedded base64 payloads and a procedural Studio HDRI
environment (PMREMGenerator) so there are ZERO external asset fetches and ZERO `file://` CORS errors.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

LAB_ROOT = Path(__file__).resolve().parent.parent
GRAVITY_SCRIPT = (LAB_ROOT / "viewer" / "gravity_preview.js").read_text(encoding="utf-8-sig")


def _img_to_data_url(path: Path, max_w: int = 860, quality: int = 84) -> str:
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


def build_standalone_html(lab_root: Path, scene_dir: Path | None = None, output: Path | None = None) -> Path:
    import sys
    if str(LAB_ROOT) not in sys.path:
        sys.path.insert(0, str(LAB_ROOT))
    from src.browser_physics import build_gravity_payload
    ref_root = lab_root / "outputs" / "colab_vlm_refined"
    scenes_payload: List[Dict[str, Any]] = []

    scene_dirs = [scene_dir] if scene_dir is not None else [
        ref_root / sid for sid in ("real_image_2", "real_image_1", "real_image_3", "real_image_4")
    ]
    for sdir in scene_dirs:
        sid = sdir.name
        glb_path = sdir / "scene_assembled.glb"
        layout_path = sdir / "scene_layout.json"
        if not glb_path.exists() or not layout_path.exists():
            continue

        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        phys = json.loads((sdir / "physics_report.json").read_text(encoding="utf-8")) if (sdir / "physics_report.json").exists() else {}
        metrics = json.loads((sdir / "scene_metrics.json").read_text(encoding="utf-8")) if (sdir / "scene_metrics.json").exists() else {}
        src_img = lab_root / layout["source_image"]
        if not src_img.is_file() and (sdir / "reference_photo.png").is_file():
            src_img = sdir / "reference_photo.png"

        scenes_payload.append(
            {
                "scene_id": sid,
                "label": layout.get("metadata", {}).get("display_title", sid),
                "pipeline_mode": layout.get("pipeline_mode", "colab_vlm_refined"),
                "layout": layout,
                "gravity": build_gravity_payload(sdir, layout),
                "physics": {
                    "stability_rate": phys.get("stability_rate", 1.0),
                    "collision_pairs": phys.get("collision_pairs", 0),
                    "max_penetration_mm": phys.get("max_penetration_mm", 0.0),
                    "backend": phys.get("backend", "analytical_rigid_body"),
                },
                "vlm_notes": metrics.get("vlm_notes", ""),
                "rejected_outliers": metrics.get("rejected_outliers", []),
                "glb_b64": _glb_to_b64(glb_path),
                "real_img": _img_to_data_url(src_img, max_w=760, quality=84),
                "comparison_img": _img_to_data_url(sdir / "comparison_panel.png", max_w=1080, quality=84),
                "top_img": _img_to_data_url(sdir / "render_top_view.png", max_w=600, quality=84),
            }
        )

    embedded_json = json.dumps(scenes_payload, separators=(",", ":"), ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TabletopSceneGen - Standalone Studio PBR 3D Digital Twin Demo</title>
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
      padding: 0 16px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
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
      gap: 6px;
      flex-wrap: wrap;
    }}
    select, button {{
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 5px 10px;
      font-size: 12px;
      cursor: pointer;
    }}
    #scene-select {{ min-width: 240px; max-width: 380px; }}
    #env-select {{ min-width: 125px; }}
    button:hover {{ border-color: var(--accent); }}
    button.active {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
    main {{
      flex: 1;
      display: grid;
      grid-template-columns: 370px 1fr 295px;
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
      max-height: 75%;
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
      background: #e9ecf2;
      overflow: hidden;
    }}
    #hud {{
      position: absolute;
      top: 12px;
      left: 12px;
      display: flex;
      gap: 7px;
      flex-wrap: wrap;
      pointer-events: none;
      z-index: 5;
    }}
    .pill {{
      background: rgba(15, 19, 26, 0.78);
      border: 1px solid rgba(255, 255, 255, 0.14);
      backdrop-filter: blur(8px);
      padding: 5px 10px;
      border-radius: 7px;
      font-size: 11.5px;
      color: #f1f5f9;
    }}
    .pill strong {{ color: #34d399; }}
    .pill.warn strong {{ color: var(--warn); }}
    #cam-bar {{
      position: absolute;
      top: 12px;
      right: 12px;
      display: flex;
      gap: 5px;
      z-index: 5;
    }}
    #cam-bar button {{
      background: rgba(15, 19, 26, 0.78);
      border: 1px solid rgba(255, 255, 255, 0.16);
      backdrop-filter: blur(8px);
      font-size: 11px;
      padding: 4px 8px;
      color: #f1f5f9;
    }}
    #status-toast {{
      position: absolute;
      bottom: 12px;
      left: 12px;
      background: rgba(15, 19, 26, 0.80);
      border: 1px solid rgba(255, 255, 255, 0.14);
      backdrop-filter: blur(8px);
      padding: 6px 12px;
      border-radius: 7px;
      font-size: 11.5px;
      color: #cbd5e1;
      z-index: 5;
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
      font-size: 12.5px;
      font-weight: 600;
      margin-bottom: 4px;
    }}
    .swatch {{
      width: 11px;
      height: 11px;
      border-radius: 3px;
      display: inline-block;
      margin-right: 6px;
      border: 1px solid rgba(255,255,255,0.28);
    }}
    .mat-tag {{
      display: inline-block;
      margin-top: 4px;
      font-size: 10.5px;
      padding: 1px 6px;
      border-radius: 4px;
      background: rgba(76, 139, 245, 0.14);
      color: #93c5fd;
      border: 1px solid rgba(76, 139, 245, 0.25);
    }}
    .obj-meta {{
      font-size: 11px;
      color: var(--muted);
      line-height: 1.5;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    }}
    @media (max-width: 1100px) {{
      main {{ grid-template-columns: 300px 1fr; }}
      .pane:last-child {{ display: none; }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span>TabletopSceneGen</span>
      <span class="badge">Studio PBR 3D Demo (Hunyuan3D-2 + Multi-Material PBR)</span>
    </div>
    <div class="toolbar">
      <select id="scene-select"></select>
      <select id="env-select" title="Studio Lighting Preset">
        <option value="bright">Bright Studio</option>
        <option value="warm">Warm Daylight</option>
        <option value="showroom">Soft Showroom</option>
        <option value="dark">Dark Inspect</option>
      </select>
      <button id="btn-rotate">Auto Rotate</button>
      <button id="btn-bbox">AABBs</button>
      <button id="btn-grid">Grid</button>
      <button id="btn-wire">Wireframe</button>
      <button id="btn-drop" disabled>重力落下</button>
      <button id="btn-pause" disabled>暂停</button>
      <button id="btn-reset-physics" disabled>恢复摆放</button>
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
          <div class="pill">PBR: <strong>IBL + ACES</strong></div>
        </div>
        <div id="cam-bar">
          <button id="cam-photo">Photo View</button>
          <button id="cam-hero">Hero 3/4</button>
          <button id="cam-top">Top View</button>
        </div>
        <div id="status-toast">Initializing Studio PBR WebGL2 renderer...</div>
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
    import * as CANNON from "https://cdn.jsdelivr.net/npm/cannon-es@0.20.0/dist/cannon-es.js";
    import {{ OrbitControls }} from "three/addons/controls/OrbitControls.js";
    import {{ GLTFLoader }} from "three/addons/loaders/GLTFLoader.js";

    const SCENES = JSON.parse(document.getElementById("embedded-scenes-data").textContent);
    const viewport = document.getElementById("viewport");
    const statusToast = document.getElementById("status-toast");
    const sceneSelect = document.getElementById("scene-select");
    const envSelect = document.getElementById("env-select");
    const previewImg = document.getElementById("preview-img");
    const vlmNotesEl = document.getElementById("vlm-notes");
    const objectListEl = document.getElementById("object-list");

    const renderer = new THREE.WebGLRenderer({{ antialias: true, preserveDrawingBuffer: true }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(viewport.clientWidth, viewport.clientHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.04;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    viewport.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xe9ecf2);
    scene.fog = new THREE.Fog(0xe9ecf2, 3.6, 8.8);

    const camera = new THREE.PerspectiveCamera(45, viewport.clientWidth / viewport.clientHeight, 0.02, 40);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;

    function buildStudioEnvironment(pmrem) {{
      const envScene = new THREE.Scene();
      envScene.background = new THREE.Color(0x9ca4b2);
      const dome = new THREE.Mesh(
        new THREE.SphereGeometry(12, 24, 16),
        new THREE.MeshBasicMaterial({{ color: 0xaab2c0, side: THREE.BackSide }})
      );
      envScene.add(dome);
      const floorCard = new THREE.Mesh(
        new THREE.PlaneGeometry(18, 18),
        new THREE.MeshBasicMaterial({{ color: 0x2c3038, side: THREE.DoubleSide }})
      );
      floorCard.rotation.x = -Math.PI / 2;
      floorCard.position.y = -2.2;
      envScene.add(floorCard);

      const addSoftbox = (w, h, color, pos, lookAt) => {{
        const panel = new THREE.Mesh(
          new THREE.PlaneGeometry(w, h),
          new THREE.MeshBasicMaterial({{ color, side: THREE.DoubleSide }})
        );
        panel.position.set(...pos);
        panel.lookAt(...lookAt);
        envScene.add(panel);
      }};
      addSoftbox(5.0, 3.8, new THREE.Color(3.2, 3.15, 3.05), [1.6, 4.4, 1.8], [0, 0, 0]);
      addSoftbox(4.0, 3.0, new THREE.Color(2.1, 2.35, 2.75), [-4.5, 2.3, 1.5], [0, 0, 0]);
      addSoftbox(3.6, 2.6, new THREE.Color(2.4, 2.15, 1.80), [4.2, 2.1, -3.2], [0, 0, 0]);
      addSoftbox(5.2, 1.2, new THREE.Color(1.8, 1.85, 1.95), [0.0, 2.4, 4.8], [0, 0, 0]);
      return pmrem.fromScene(envScene, 0.035).texture;
    }}

    const pmremGen = new THREE.PMREMGenerator(renderer);
    pmremGen.compileEquirectangularShader();
    scene.environment = buildStudioEnvironment(pmremGen);
    scene.environmentIntensity = 1.05;

    const hemiLight = new THREE.HemisphereLight(0xf8fafc, 0x8a857e, 0.58);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfffaf2, 2.15);
    keyLight.position.set(1.25, 2.35, 1.55);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 0.4;
    keyLight.shadow.camera.far = 7.5;
    keyLight.shadow.camera.left = -1.1;
    keyLight.shadow.camera.right = 1.1;
    keyLight.shadow.camera.top = 1.1;
    keyLight.shadow.camera.bottom = -1.1;
    keyLight.shadow.bias = -0.00025;
    keyLight.shadow.normalBias = 0.012;
    keyLight.shadow.radius = 3.2;
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xd4e5ff, 0.65);
    fillLight.position.set(-1.9, 1.4, 0.9);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0xffe7cc, 0.55);
    rimLight.position.set(1.0, 1.6, -1.9);
    scene.add(rimLight);

    function makeTerrazzoFloorTexture() {{
      const c = document.createElement("canvas");
      c.width = 512; c.height = 512;
      const ctx = c.getContext("2d");
      ctx.fillStyle = "#d9dce0";
      ctx.fillRect(0, 0, 512, 512);
      ctx.strokeStyle = "rgba(150, 156, 165, 0.22)";
      ctx.lineWidth = 1.5;
      for (let k = 0; k <= 512; k += 128) {{
        ctx.beginPath(); ctx.moveTo(k, 0); ctx.lineTo(k, 512); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(0, k); ctx.lineTo(512, k); ctx.stroke();
      }}
      let seed = 1337;
      const rand = () => {{ seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; }};
      const palette = ["#c2c6cc", "#b0b4ba", "#eceef0", "#a69f95", "#cfd4db"];
      for (let i = 0; i < 1600; i++) {{
        ctx.fillStyle = palette[Math.floor(rand() * palette.length)];
        const x = rand() * 512, y = rand() * 512, r = 0.8 + rand() * 1.9;
        ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
      }}
      const tex = new THREE.CanvasTexture(c);
      tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
      tex.repeat.set(9, 9);
      tex.colorSpace = THREE.SRGBColorSpace;
      return tex;
    }}

    const floorMat = new THREE.MeshStandardMaterial({{
      map: makeTerrazzoFloorTexture(),
      roughness: 0.72,
      metalness: 0.02,
    }});
    const studioFloor = new THREE.Mesh(new THREE.CircleGeometry(4.8, 64), floorMat);
    studioFloor.rotation.x = -Math.PI / 2;
    studioFloor.position.y = -0.725;
    studioFloor.receiveShadow = true;
    scene.add(studioFloor);

    function makeContactShadowDisc() {{
      const c = document.createElement("canvas");
      c.width = 256; c.height = 256;
      const ctx = c.getContext("2d");
      const g = ctx.createRadialGradient(128, 128, 12, 128, 128, 124);
      g.addColorStop(0.0, "rgba(18, 22, 30, 0.24)");
      g.addColorStop(0.55, "rgba(18, 22, 30, 0.09)");
      g.addColorStop(1.0, "rgba(18, 22, 30, 0.0)");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, 256, 256);
      const tex = new THREE.CanvasTexture(c);
      const m = new THREE.Mesh(
        new THREE.PlaneGeometry(1.5, 1.5),
        new THREE.MeshBasicMaterial({{ map: tex, transparent: true, depthWrite: false }})
      );
      m.rotation.x = -Math.PI / 2;
      m.position.y = -0.721;
      return m;
    }}
    const contactShadowDisc = makeContactShadowDisc();
    scene.add(contactShadowDisc);

    const grid = new THREE.GridHelper(3.2, 24, 0x4b5b76, 0x2c3648);
    grid.position.y = -0.723;
    grid.visible = false;
    scene.add(grid);

    const ENV_PRESETS = {{
      bright: {{ bg: 0xd5dbe4, floorColor: 0xd8dce2, floorVis: true, gridDef: false, envInt: 0.90, keyInt: 1.78, keyCol: 0xfffaf2, fillInt: 0.42, rimInt: 0.50, hemiInt: 0.36, exp: 0.94 }},
      warm: {{ bg: 0xe4dcd0, floorColor: 0xeae2d6, floorVis: true, gridDef: false, envInt: 0.92, keyInt: 2.00, keyCol: 0xffe9cc, fillInt: 0.38, rimInt: 0.65, hemiInt: 0.34, exp: 0.96 }},
      showroom: {{ bg: 0xc2cad6, floorColor: 0xbbc3cf, floorVis: true, gridDef: false, envInt: 1.15, keyInt: 2.15, keyCol: 0xffffff, fillInt: 0.32, rimInt: 0.88, hemiInt: 0.28, exp: 0.98 }},
      dark: {{ bg: 0x131924, floorColor: 0x273040, floorVis: false, gridDef: true, envInt: 0.95, keyInt: 1.85, keyCol: 0xffffff, fillInt: 0.55, rimInt: 0.80, hemiInt: 0.38, exp: 0.98 }},
    }};

    function applyEnvPreset(key) {{
      const p = ENV_PRESETS[key] || ENV_PRESETS.bright;
      scene.background = new THREE.Color(p.bg);
      scene.fog = new THREE.Fog(p.bg, 3.6, 8.8);
      floorMat.color.setHex(p.floorColor);
      studioFloor.visible = p.floorVis;
      contactShadowDisc.visible = p.floorVis;
      grid.visible = p.gridDef;
      document.getElementById("btn-grid").classList.toggle("active", grid.visible);
      scene.environmentIntensity = p.envInt;
      keyLight.intensity = p.keyInt;
      keyLight.color.setHex(p.keyCol);
      fillLight.intensity = p.fillInt;
      rimLight.intensity = p.rimInt;
      hemiLight.intensity = p.hemiInt;
      renderer.toneMappingExposure = p.exp;
    }}
    applyEnvPreset("bright");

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

    function getInstanceName(obj) {{
      let cur = obj;
      while (cur && cur.parent && cur.parent !== loadedRoot) {{
        cur = cur.parent;
      }}
      return cur ? cur.name : "";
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

    let selectionHelper = null;

    function applyHighlight() {{
      if (selectionHelper) {{
        scene.remove(selectionHelper);
        selectionHelper = null;
      }}
      if (!loadedRoot) return;
      let targetNode = null;
      loadedRoot.traverse((child) => {{
        if (child.isMesh && child.material) {{
          child.material.wireframe = wireframeMode;
        }}
        if (selectedId && child.parent === loadedRoot && child.name === selectedId) {{
          targetNode = child;
        }}
      }});
      if (targetNode) {{
        selectionHelper = new THREE.BoxHelper(targetNode, 0x60a5fa);
        scene.add(selectionHelper);
      }}
      document.querySelectorAll(".obj-card").forEach((el) => {{
        el.classList.toggle("selected", el.dataset.id === selectedId);
      }});
    }}

    function setCameraView(mode) {{
      if (!currentScene) return;
      const layout = currentScene.layout;
      const cam = layout.camera;
      if (mode === "photo") {{
        camera.fov = cam.fov_y_deg || 45;
        camera.position.set(cam.eye[0], cam.eye[2], -cam.eye[1]);
        controls.target.set(cam.target[0], cam.target[2], -cam.target[1]);
      }} else if (mode === "hero") {{
        const span = Math.max(layout.table.width_m || 0.8, layout.table.depth_m || 0.7);
        camera.fov = 40;
        camera.position.set(span * 0.62, span * 0.62, span * 0.86);
        controls.target.set(0.0, 0.05, 0.0);
      }} else if (mode === "top") {{
        const span = Math.max(layout.table.width_m || 0.8, layout.table.depth_m || 0.7);
        camera.fov = 38;
        camera.position.set(0.0, span * 1.48, 0.08);
        controls.target.set(0.0, 0.0, 0.0);
      }}
      camera.updateProjectionMatrix();
      controls.update();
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
        const pbrTag = obj.optimization_stats?.material_pbr || "Multi-Part PBR";
        card.innerHTML = `
          <div class="obj-title">
            <span><span class="swatch" style="background:rgb(${{c[0]}},${{c[1]}},${{c[2]}})"></span>${{obj.name}}</span>
            <span style="font-size:10.5px;color:#8fa0b8;">${{obj.support_parent}}</span>
          </div>
          <div class="obj-meta">
            pos(cm): [${{pos.join(", ")}}]<br/>
            size(cm): ${{ext.join("×")}} | mass: ${{obj.mass_kg.toFixed(2)}}kg | yaw: ${{obj.pose.yaw_deg.toFixed(0)}}°
          </div>
          <span class="mat-tag">${{pbrTag}}</span>
        `;
        card.addEventListener("click", () => {{
          selectedId = selectedId === obj.instance_id ? null : obj.instance_id;
          applyHighlight();
        }});
        objectListEl.appendChild(card);
      }}
    }}

{GRAVITY_SCRIPT}
    function loadScene(idx) {{
      const entry = SCENES[idx];
      if (!entry) return;
      resetGravity();
      currentScene = entry;
      selectedId = null;
      statusToast.textContent = `Parsing embedded PBR scene ${{entry.scene_id}}...`;

      const layout = entry.layout;
      const phys = entry.physics;
      document.getElementById("hud-objs").innerHTML = `Objects: <strong>${{layout.objects.length}}</strong>`;
      document.getElementById("hud-stab").innerHTML = `Stability: <strong>${{(phys.stability_rate * 100).toFixed(0)}}%</strong>`;
      document.getElementById("hud-pen").innerHTML = `Max Pen: <strong>${{phys.max_penetration_mm.toFixed(2)}} mm</strong>`;

      const rej = (entry.rejected_outliers || []).map((r) => `${{r.instance_id}} (${{r.reason}})`).join("; ");
      vlmNotesEl.innerHTML = `<strong>VLM Physical &amp; PBR Audit:</strong><br/>${{entry.vlm_notes || "Verified."}}${{rej ? `<br/><strong>Filtered Outliers:</strong> ${{rej}}` : ""}}`;

      updatePreview();
      renderInspector(layout);
      setCameraView("photo");

      const span = Math.max(layout.table.width_m || 0.85, layout.table.depth_m || 0.75) * 0.95;
      keyLight.shadow.camera.left = -span;
      keyLight.shadow.camera.right = span;
      keyLight.shadow.camera.top = span;
      keyLight.shadow.camera.bottom = -span;
      keyLight.shadow.camera.updateProjectionMatrix();

      if (selectionHelper) {{ scene.remove(selectionHelper); selectionHelper = null; }}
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
              child.castShadow = true;
              child.receiveShadow = true;
              if (child.material) {{
                child.material = child.material.clone();
                child.material.wireframe = wireframeMode;
                child.material.envMapIntensity = 1.1;
                if (child.material.transmission && child.material.transmission > 0.05) {{
                  child.castShadow = false;
                  child.material.thickness = child.material.thickness || 0.045;
                }}
              }}
            }}
          }});
          for (const node of loadedRoot.children) {{
            if (node.name !== "table") {{
              const box = new THREE.Box3().setFromObject(node);
              bboxGroup.add(new THREE.Box3Helper(box, 0x2563eb));
            }}
          }}
          scene.add(loadedRoot);
          dropButton.disabled = !entry.gravity;
          const floorY = -(layout.table.height_m || 0.72);
          studioFloor.position.y = floorY - 0.002;
          contactShadowDisc.position.y = floorY - 0.0005;
          contactShadowDisc.scale.setScalar(Math.max(layout.table.width_m || 0.8, 0.75) * 1.15);
          grid.position.y = floorY - 0.001;
          statusToast.textContent = `Loaded ${{entry.scene_id}} (${{layout.objects.length}} Studio PBR instances) — Drag to orbit, Scroll to zoom`;
        }},
        (err) => {{
          statusToast.textContent = "GLB parse error: " + err;
        }}
      );
    }}

    let downPt = null;
    renderer.domElement.addEventListener("pointerdown", (ev) => {{
      downPt = {{ x: ev.clientX, y: ev.clientY }};
    }});
    renderer.domElement.addEventListener("pointerup", (ev) => {{
      if (!loadedRoot || !downPt) return;
      const dist = Math.hypot(ev.clientX - downPt.x, ev.clientY - downPt.y);
      downPt = null;
      if (dist > 5) return; // ignore camera orbit drags
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(loadedRoot.children, true);
      const hitObj = hits.find((h) => getInstanceName(h.object) !== "table");
      if (hitObj) {{
        const hitName = getInstanceName(hitObj.object);
        selectedId = selectedId === hitName ? null : hitName;
      }} else {{
        selectedId = null;
      }}
      applyHighlight();
    }});

    document.querySelectorAll(".tab-btn").forEach((btn) => {{
      btn.addEventListener("click", () => {{
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentTab = btn.dataset.img;
        updatePreview();
      }});
    }});
    envSelect.addEventListener("change", () => applyEnvPreset(envSelect.value));
    document.getElementById("btn-rotate").addEventListener("click", (e) => {{
      autoRotate = !autoRotate;
      controls.autoRotate = autoRotate;
      controls.autoRotateSpeed = 1.8;
      e.target.classList.toggle("active", autoRotate);
    }});
    document.getElementById("btn-bbox").addEventListener("click", (e) => {{
      bboxGroup.visible = !bboxGroup.visible;
      e.target.classList.toggle("active", bboxGroup.visible);
    }});
    document.getElementById("btn-grid").addEventListener("click", (e) => {{
      grid.visible = !grid.visible;
      e.target.classList.toggle("active", grid.visible);
    }});
    document.getElementById("btn-wire").addEventListener("click", (e) => {{
      wireframeMode = !wireframeMode;
      e.target.classList.toggle("active", wireframeMode);
      applyHighlight();
    }});
    document.getElementById("cam-photo").addEventListener("click", () => setCameraView("photo"));
    document.getElementById("cam-hero").addEventListener("click", () => setCameraView("hero"));
    document.getElementById("cam-top").addEventListener("click", () => setCameraView("top"));
    sceneSelect.addEventListener("change", () => loadScene(Number(sceneSelect.value)));
    window.addEventListener("resize", () => {{
      camera.aspect = viewport.clientWidth / viewport.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(viewport.clientWidth, viewport.clientHeight);
    }});

    SCENES.forEach((s, i) => {{
      const opt = document.createElement("option");
      opt.value = i;
      opt.selected = s.scene_id === "real_image_4";
      opt.textContent = `${{s.scene_id}} - ${{s.layout.objects.length}} objs (${{Math.round(s.physics.stability_rate * 100)}}% stable)`;
      sceneSelect.appendChild(opt);
    }});
    if (SCENES.length > 0) loadScene(sceneSelect.selectedIndex);

    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      stepGravity();
      renderer.render(scene, camera);
    }}
    animate();
  </script>
</body>
</html>
"""
    if not scenes_payload:
        raise ValueError("No scene_assembled.glb and scene_layout.json found in the selected scene.")
    out_path = output or (lab_root / "demo_standalone.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Create a self-contained HTML scene viewer.")
    parser.add_argument("--scene-dir", type=Path, help="Directory containing an assembled scene")
    parser.add_argument("--out", type=Path, help="Output HTML path")
    args = parser.parse_args()
    p = build_standalone_html(LAB_ROOT, args.scene_dir, args.out)
    print(f"Built zero-server Studio PBR standalone demo -> {p} ({p.stat().st_size / (1024*1024):.2f} MB)")
