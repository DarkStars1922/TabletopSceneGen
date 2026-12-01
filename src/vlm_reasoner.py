"""OpenAI Vision-Language Model (VLM) semantic & physical prior reasoner.

Inspired by TabletopGen (ECCV 2026)'s VLM layout/size/rotation analyzers, this module
sends a tabletop photo plus the list of reconstructed 3D object candidates to an
OpenAI-compatible multimodal endpoint and obtains structured physical priors:
  - Background/off-table outlier rejection (e.g. distant refrigerator / cabinet)
  - Support-hierarchy identification (e.g. fruits resting inside a plate)
  - Realistic metric extents (width, depth, height in meters) to prevent monocular
    depth explosions on transparent/reflective objects (e.g. dark water jugs) or
    depth-axis elongation on tiny objects
  - Relative tabletop XY placement & mass priors for MuJoCo/PyBullet simulation

Zero extra SDK required — uses pure `requests` and reads credentials securely from
environment variables or `lab/.env` (which is gitignored).
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from PIL import Image


def load_dotenv_file(env_path: Path) -> Dict[str, str]:
    """Minimal zero-dependency .env loader (does not overwrite existing env vars)."""
    loaded: Dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v
        loaded[k] = v
    return loaded


def get_openai_config(lab_root: Path) -> Dict[str, str]:
    """Load OpenAI API settings from environment or `lab/.env`."""
    load_dotenv_file(lab_root / ".env")
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o").strip()
    return {"api_key": api_key, "base_url": base_url, "model": model}


def _encode_image_data_url(image_path: Path, max_side: int = 1024) -> str:
    im = Image.open(image_path).convert("RGB")
    if max(im.size) > max_side:
        scale = max_side / max(im.size)
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def test_openai_connection(lab_root: Path) -> Dict[str, Any]:
    """Quick connectivity & model check without spending noticeable tokens."""
    cfg = get_openai_config(lab_root)
    if not cfg["api_key"] or "REPLACE_WITH" in cfg["api_key"]:
        return {"ok": False, "error": "OPENAI_API_KEY not configured in lab/.env or environment."}

    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg["model"],
        "messages": [{"role": "user", "content": "Reply with ONLY the JSON: {\"status\": \"ok\"}"}],
        "max_completion_tokens": 25,
    }
    try:
        r = requests.post(f"{cfg['base_url']}/chat/completions", headers=headers, json=payload, timeout=30)
        if r.status_code == 400 and "max_completion_tokens" in r.text:
            payload.pop("max_completion_tokens")
            payload["max_tokens"] = 25
            r = requests.post(f"{cfg['base_url']}/chat/completions", headers=headers, json=payload, timeout=30)
        if r.status_code != 200:
            return {"ok": False, "status_code": r.status_code, "error": r.text[:400]}
        data = r.json()
        reply = data["choices"][0]["message"]["content"]
        return {"ok": True, "model": data.get("model", cfg["model"]), "reply": reply}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def analyze_tabletop_scene_with_vlm(
    image_path: Path,
    detected_objects: List[Dict[str, Any]],
    table_hint: Dict[str, Any],
    lab_root: Path,
    timeout: int = 90,
) -> Dict[str, Any]:
    """Ask an OpenAI multimodal model to audit detected tabletop instances and provide physical priors."""
    cfg = get_openai_config(lab_root)
    if not cfg["api_key"] or "REPLACE_WITH" in cfg["api_key"]:
        raise RuntimeError(
            "OPENAI_API_KEY missing. Copy lab/.env.example -> lab/.env and set your API key."
        )

    data_url = _encode_image_data_url(image_path, max_side=1024)
    compact_objs = [
        {
            "instance_id": o["instance_id"],
            "name": o.get("name", o["instance_id"]),
            "category": o.get("category", "object"),
            "bbox_2d_norm": [round(float(x), 3) for x in o.get("bbox_2d_norm", [0.4, 0.4, 0.6, 0.6])],
            "current_extents_m": [round(float(x), 3) for x in o.get("canonical_extents_m", [0.1, 0.1, 0.1])],
        }
        for o in detected_objects
    ]

    system_prompt = (
        "You are an expert 3D Computer Vision & Embodied AI physical scene auditor. "
        "Given a real-world tabletop photograph and a list of detected 3D candidate objects "
        "(with normalized 2D image bounding boxes [x0, y0, x1, y1] where (0,0) is top-left and (1,1) is bottom-right), "
        "return ONLY a valid JSON object auditing which candidates truly sit ON the tabletop, "
        "their realistic real-world physical dimensions in meters, support hierarchy, relative tabletop coordinates, "
        "and mass for physics simulation."
    )

    user_text = f"""Table hint: {json.dumps(table_hint)}

Detected candidate objects from Stage 1 (GroundingDINO + SAM + Hunyuan3D-2):
{json.dumps(compact_objs, indent=2)}

Return STRICT JSON matching this exact schema:
{{
  "table": {{
    "shape": "round" | "rect" | "oval",
    "width_m": float,
    "depth_m": float,
    "height_m": float
  }},
  "objects": [
    {{
      "instance_id": "exact id from input list",
      "keep": true or false,
      "reject_reason": "empty string if keep=true, else brief reason e.g. background refrigerator off the table or duplicate tabletop",
      "refined_name": "concise human-readable name",
      "is_container": true or false,
      "support_parent": "table" or exact instance_id of containing plate/bowl/tray,
      "target_extents_m": [width_x_m, depth_y_m, height_z_m],
      "fix_elongation": true or false,
      "table_xy_norm": [ux, uy],
      "mass_kg": float
    }}
  ],
  "audit_notes": "1-2 sentence engineering summary of anomalies caught (e.g. background outlier removed, transparent bottle scale corrected, container hierarchy detected)."
}}

Coordinate rules for `table_xy_norm = [ux, uy]`:
- ux in [-0.45, +0.45]: -0.45 is far left edge of table, 0.0 is horizontal center, +0.45 is far right edge.
- uy in [-0.45, +0.45]: -0.45 is front edge closest to camera, 0.0 is table center, +0.45 is back edge farthest from camera.
- Be physically realistic for `target_extents_m` (e.g. mug ~[0.09,0.09,0.11], apple/persimmon ~[0.08,0.08,0.075], plate ~[0.23,0.23,0.03], tissue box ~[0.13,0.15,0.17], water jug ~[0.14,0.14,0.23], small cube ~[0.04,0.04,0.04], closed folding fan ~[0.21,0.03,0.025], monitor ~[0.50,0.18,0.40], keyboard ~[0.32,0.12,0.02], mouse ~[0.065,0.105,0.038]).
- Set `fix_elongation: true` ONLY if the real object in the photo is compact/cubic (e.g. a small cube or sphere) whose current_extents_m became badly stretched along one axis; otherwise false.
- Set `keep: false` for ANY detection that is background furniture off the table (refrigerator, floor, trash bin, wall) OR a duplicate detection of the entire tabletop OR duplicate overlapping detection of the exact same object (e.g. multiple detections on the same bunch of bananas or same plant).
"""

    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": cfg["model"],
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
                ],
            },
        ],
    }

    r = requests.post(
        f"{cfg['base_url']}/chat/completions", headers=headers, json=payload, timeout=timeout
    )
    if r.status_code != 200:
        raise RuntimeError(f"OpenAI API error {r.status_code}: {r.text[:600]}")
    resp = r.json()
    content = resp["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    parsed["_meta"] = {
        "model_used": resp.get("model", cfg["model"]),
        "usage": resp.get("usage", {}),
    }
    return parsed
