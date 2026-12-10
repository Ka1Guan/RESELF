"""Export a reconstruction to a self-contained local WebGL demo."""

import json
import shutil
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from reself.paths import ROOT


WEB_ASSETS = Path(__file__).parent / "web"


def export_demo(result: dict, *, fps: float | None = None, web_dir: Path | None = None) -> Path:
    """Write one dataset and its offline-capable viewer into an output directory."""
    name = Path(result["seq_name"]).stem
    destination = (web_dir or ROOT / "outputs" / "demo") / name
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(WEB_ASSETS, destination, dirs_exist_ok=True)

    vertices = np.asarray(result["verts_raw"], dtype=np.float32)
    cameras = np.asarray(result["camera_T"], dtype=np.float32)
    points = np.asarray(result["pointcloud"], dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(result["pointcloud_colors"], dtype=np.uint8).reshape(-1, 3)
    if len(points) != len(colors):
        raise ValueError("Scene points and colors must have matching lengths.")
    finite = np.isfinite(points).all(axis=-1)
    points, colors = points[finite], colors[finite]
    if len(vertices) == 0 or len(cameras) != len(vertices):
        raise ValueError("Each predicted body frame needs a matching camera pose.")

    coordinates = np.concatenate((vertices.reshape(-1, 3), points, cameras[:, :3, 3]))
    coordinates = coordinates[np.isfinite(coordinates).all(axis=1)]
    if not len(coordinates):
        raise ValueError("Prediction has no finite coordinates.")
    lower, upper = np.quantile(coordinates, (0.01, 0.99), axis=0)
    origin = (lower + upper) / 2
    vertices = np.ascontiguousarray(vertices - origin, dtype=np.float32)
    points = np.ascontiguousarray(points - origin, dtype=np.float32)
    cameras = cameras.copy()
    cameras[:, :3, 3] -= origin

    faces = np.ascontiguousarray(result["faces"], dtype=np.uint32).reshape(-1, 3)
    vertices.tofile(destination / "vertices.bin")
    faces.tofile(destination / "faces.bin")
    cameras.tofile(destination / "cameras.bin")

    scene_frames = result.get("scene_frames")
    scene_counts = None
    if scene_frames is not None:
        if len(scene_frames) != len(vertices):
            raise ValueError("Each body frame needs a matching scene point cloud.")
        scene_dir = destination / "scene"
        scene_dir.mkdir(exist_ok=True)
        scene_counts = []
        for index, (frame_points, frame_colors) in enumerate(scene_frames):
            frame_points = np.asarray(frame_points, dtype=np.float32).reshape(-1, 3)
            frame_colors = np.asarray(frame_colors, dtype=np.uint8).reshape(-1, 3)
            if len(frame_points) != len(frame_colors):
                raise ValueError(f"Scene points and colors differ for frame {index}.")
            np.ascontiguousarray(frame_points - origin, dtype=np.float32).tofile(
                scene_dir / f"{index:04d}.points.bin"
            )
            frame_colors.tofile(scene_dir / f"{index:04d}.colors.bin")
            scene_counts.append(len(frame_points))
    else:
        points.tofile(destination / "points.bin")
        colors.tofile(destination / "colors.bin")

    frame_dir = destination / "frames"
    frame_dir.mkdir(exist_ok=True)
    frames = result.get("rgb_frames")
    if frames is not None:
        for i, frame in enumerate(frames):
            Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(
                frame_dir / f"{i:04d}.jpg", quality=85
            )

    bounds = np.concatenate((vertices.reshape(-1, 3), points), axis=0)
    lower, upper = np.quantile(bounds[np.isfinite(bounds).all(axis=1)], (0.01, 0.99), axis=0)
    metadata = {
        "title": result["seq_name"],
        "frameCount": len(vertices),
        "vertexCount": vertices.shape[1],
        "faceCount": len(faces),
        "pointCount": max(scene_counts) if scene_counts is not None else len(points),
        "sceneFrameCounts": scene_counts,
        "sceneConfidenceSorted": bool(result.get("scene_confidence_sorted", False)),
        "frameIndices": list(map(int, result.get("frame_indices", range(len(vertices))))),
        "fps": float(fps if fps is not None else result.get("fps", 10.0)),
        "hasImages": frames is not None,
        "bounds": [lower.tolist(), upper.tolist()],
    }
    (destination / "prediction.json").write_text(json.dumps(metadata), encoding="utf-8")
    return destination


def serve_demo(directory: Path, host: str, port: int) -> None:
    handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
    with ThreadingHTTPServer((host, port), handler) as server:
        print(f"WebGL demo: http://{host if host != '0.0.0.0' else 'localhost'}:{port}/", flush=True)
        server.serve_forever()
