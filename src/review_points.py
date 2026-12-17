"""Prepare a local browser review of automatically matched support-plane points."""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path


def propose_points(images: list[Image.Image], masks: list[np.ndarray | None]) -> list[list]:
    """Match reference features with robust planar verification in each companion image."""
    import cv2
    import numpy as np

    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.016)
    features = [
        sift.detectAndCompute(np.asarray(image.convert("L")), mask)
        for image, mask in zip(images, masks)
    ]
    reference, descriptors = features[0]
    matcher = cv2.BFMatcher()
    tracks = {}
    if descriptors is not None:
        for index, (keys, other) in enumerate(features[1:], 1):
            if other is None or len(other) < 2:
                continue
            pairs = [matches[0] for matches in matcher.knnMatch(descriptors, other, k=2)
                     if len(matches) == 2 and matches[0].distance < 0.74 * matches[1].distance]
            pairs.sort(key=lambda match: match.distance)
            unique = {}
            for match in pairs:
                unique.setdefault(match.trainIdx, match)
            pairs = list(unique.values())
            if len(pairs) < 6:
                continue
            first = np.float32([reference[m.queryIdx].pt for m in pairs])
            second = np.float32([keys[m.trainIdx].pt for m in pairs])
            _, inliers = cv2.findHomography(first, second, cv2.USAC_MAGSAC, 3.5)
            if inliers is None or int(inliers.sum()) < 6:
                continue
            for match, valid in zip(pairs, inliers.ravel()):
                if valid:
                    track = tracks.setdefault(match.queryIdx, {0: reference[match.queryIdx].pt})
                    track[index] = keys[match.trainIdx].pt

    selected = []
    for track in sorted(tracks.values(), key=len, reverse=True):
        anchor = np.array(track[0])
        if any(np.linalg.norm(anchor - old[0]) < 0.045 * min(images[0].size) for old in selected):
            continue
        selected.append(track)
        if len(selected) == 10:
            break
    rows = [
        [[round(v / d, 6) for v, d in zip(track[i], image.size)] if i in track else None
         for i, image in enumerate(images)]
        for track in selected
    ]
    rows.extend([[None] * len(images) for _ in range(max(0, 4 - len(rows)))])
    return rows


def load_approval(directory: Path, config: dict) -> dict | None:
    """Read an approved review and bind its measurements to the configured photo names."""
    path = directory / "approved_points.json"
    if not path.is_file():
        if any("table_corners" not in view for view in config["views"]):
            raise ValueError("Review the points and place approved_points.json beside views.json.")
        return None
    approval = json.loads(path.read_text(encoding="utf-8-sig"))
    if approval.get("schema") != 1 or approval.get("status") != "approved":
        raise ValueError("The points must be approved in the review page before registration.")
    names = [view["file"] for view in config["views"]]
    records = approval.get("views", {})
    positions = approval.get("positions_m", [])
    if not isinstance(positions, list) or len(positions) < 4:
        raise ValueError("The review must contain at least four measured points.")
    if not isinstance(records, dict) or set(records) != set(names):
        raise ValueError("The approved photos do not match the photos listed in views.json.")
    return approval


def wait_for_approval(page: str, photos: list[dict], directory: Path) -> None:
    """Serve one review locally, then write points and camera poses after validation."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from secrets import token_urlsafe
    from .multiview import register_support_camera

    token = "/" + token_urlsafe(24)
    done = False
    def validate(review):
        if review.get("schema") != 1 or review.get("status") != "approved":
            raise ValueError("请先审核通过。")
        views = review["views"]
        positions = review["positions_m"]
        point_ids = review.get("point_ids")
        if point_ids is not None and (
            not isinstance(point_ids, list) or len(point_ids) != len(positions)
            or any(type(number) is not int or number < 1 for number in point_ids)
            or len(set(point_ids)) != len(point_ids)
        ):
            raise ValueError("标点编号无效。")
        if set(views) != {photo["file"] for photo in photos}:
            raise ValueError("审核中的照片与输入照片不一致。")
        report = {}
        for photo in photos:
            name = photo["file"]
            try:
                camera, error = register_support_camera(
                    views[name], positions, *photo["size"], None, point_ids=point_ids
                )
            except ValueError as exc:
                raise ValueError(f"{name} · {exc}") from exc
            report[name] = {"eye_m": camera.eye, "target_m": camera.target, "up": camera.up,
                            "fov_y_deg": camera.fov_y_deg, "reprojection_rmse_px": round(error, 3)}
        return report

    class ReviewHandler(BaseHTTPRequestHandler):
        def respond(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != token:
                self.send_error(404)
                return
            self.respond(page.encode(), "text/html; charset=utf-8")

        def do_POST(self):
            nonlocal done
            if self.path != token:
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("审核数据大小无效。")
                review = json.loads(self.rfile.read(size))
                report = validate(review)
                for name, value in (("camera_alignment.json", report), ("approved_points.json", review)):
                    target = directory / name
                    temp = target.with_name(target.name + ".tmp")
                    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
                    temp.replace(target)
            except (ValueError, KeyError, OSError, TypeError) as exc:
                self.respond(json.dumps({"error": str(exc)}).encode(), "application/json", 422)
                return
            self.respond(b"{}", "application/json")
            done = True

    with HTTPServer(("127.0.0.1", 0), ReviewHandler) as server:
        print(f"Waiting for review: http://127.0.0.1:{server.server_port}{token}", flush=True)
        while not done:
            server.handle_request()
    print(f"Approved points and camera poses saved in {directory}.")


def main():
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--mask", nargs="+", type=Path,
                        help="Optional support-only masks in the same order as the photos")
    parser.add_argument("--out", type=Path, default=Path("point_review.html"))
    parser.add_argument("--wait", action="store_true",
                        help="Wait for approval in the browser and then compute camera alignment")
    args = parser.parse_args()
    if len(args.photos) < 2 or len({path.name for path in args.photos}) != len(args.photos):
        parser.error("Provide at least two photos with distinct names.")
    if args.mask and len(args.mask) != len(args.photos):
        parser.error("Provide one mask per photo.")
    images, masks, previews = [], [], []
    for index, path in enumerate(args.photos):
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1500, 1500), Image.Resampling.LANCZOS)
        mask = None
        if args.mask:
            with Image.open(args.mask[index]) as source:
                mask = np.asarray(source.convert("L").resize(image.size, Image.Resampling.NEAREST))
                mask = cv2.erode((mask > 127).astype(np.uint8) * 255, np.ones((13, 13), np.uint8))
        images.append(image)
        masks.append(mask)
        jpeg = BytesIO()
        image.save(jpeg, format="JPEG", quality=92)
        previews.append({"file": path.name, "size": image.size, "uri": "data:image/jpeg;base64," +
                         base64.b64encode(jpeg.getvalue()).decode("ascii")})
    rows = propose_points(images, masks)
    payload = json.dumps({"photos": previews, "points": rows}, ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("point_review.html").read_text(encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    page = template.replace("<!-- REVIEW_DATA -->", payload)
    args.out.write_text(page, encoding="utf-8")
    print(f"Review page written. Complete candidate tracks: {sum(all(row) for row in rows)}", flush=True)
    if args.wait:
        wait_for_approval(page, previews, args.out.parent)


if __name__ == "__main__":
    main()

