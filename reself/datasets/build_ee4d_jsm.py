"""Build the EE4D-JSM training and evaluation inputs from public dataset files."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
from projectaria_tools.core import calibration, mps
from scipy.spatial.transform import Rotation
from tqdm import tqdm


FRAME_STRIDE = 3  # Motion segments use inclusive 30 FPS frame numbers. Export at 10 FPS.
MAX_OBSERVATION_GAP_US = 50_000
EXCLUSION_FILE = Path(__file__).with_name("ee4d_jsm_exclude.txt")
FRAME_FILES = {
    "rgb": "{:06d}.png",
    "cam": "{:06d}.npz",
    "depth": "{:06d}.npy",
    "camera": "info_{:05d}.json",
}


@dataclass(frozen=True)
class Segment:
    name: str
    start: int
    stop: int
    floor_height: float

    @property
    def frames(self):
        return range(self.start, self.stop + 1, FRAME_STRIDE)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_exclusions(path):
    excluded = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        if len(fields) == 1:
            excluded.add((None, fields[0]))
        elif len(fields) == 2 and fields[0] in {"train", "val"}:
            excluded.add(tuple(fields))
        else:
            raise ValueError(f"{path}: expected a sequence name or 'split sequence': {line}")
    return excluded


def nearest_indices(timestamps, queries):
    """Find nearest entries in a nonempty sorted timestamp array."""
    right = np.searchsorted(timestamps, queries).clip(0, len(timestamps) - 1)
    left = (right - 1).clip(0)
    return np.where(queries - timestamps[left] <= timestamps[right] - queries, left, right)


def load_observed_points(trajectory, timestamps):
    """Read only the semidense observations matched to the selected video frames."""
    query = np.asarray(timestamps, dtype=np.float64)
    # Read the large observation and point files in chunks and keep matched rows only.
    best_times = np.full(len(query), np.inf)
    matches = []
    ts_column = "frame_tracking_timestamp_us"
    obs_path = trajectory / "semidense_observations.csv.gz"
    for chunk in pd.read_csv(obs_path, usecols=["uid", ts_column], chunksize=1_000_000):
        obs_times = np.unique(chunk[ts_column].to_numpy())
        if not len(obs_times):
            continue
        nearest = obs_times[nearest_indices(obs_times, query)]
        distance = np.abs(nearest - query)
        better = distance < np.abs(best_times - query)
        best_times[better] = nearest[better]
        candidates = np.unique(nearest[(nearest == best_times) & (distance <= MAX_OBSERVATION_GAP_US)])
        rows = chunk[chunk[ts_column].isin(candidates)]
        if not rows.empty:
            matches.append(rows)

    valid_times = np.unique(best_times[np.abs(best_times - query) <= MAX_OBSERVATION_GAP_US])
    if not len(valid_times):
        return {}, {}
    observations = pd.concat(matches, ignore_index=True)
    observations = observations[observations[ts_column].isin(valid_times)]
    uids = observations["uid"].unique()
    xyz_columns = ["px_world", "py_world", "pz_world"]
    point_matches = []
    points_path = trajectory / "semidense_points.csv.gz"
    for chunk in pd.read_csv(points_path, usecols=["uid", *xyz_columns], chunksize=1_000_000):
        rows = chunk[chunk["uid"].isin(uids)]
        if not rows.empty:
            point_matches.append(rows)
    if not point_matches:
        return {}, {}
    points = observations.merge(pd.concat(point_matches, ignore_index=True), on="uid", sort=False)
    points_by_time = {
        int(timestamp): group[xyz_columns].to_numpy()
        for timestamp, group in points.groupby(ts_column, sort=False)
    }
    observation_times = {
        float(ts): int(match) for ts, match in zip(query, best_times)
        if abs(match - ts) <= MAX_OBSERVATION_GAP_US
    }
    return observation_times, points_by_time


def load_camera_data(trajectory, timestamps):
    columns = ["tracking_timestamp_us", *[f"t{axis}_world_device" for axis in "xyz"],
               *[f"q{axis}_world_device" for axis in "xyzw"]]
    poses = pd.read_csv(trajectory / "closed_loop_trajectory.csv", usecols=columns)
    calibrations = mps.read_online_calibration(str(trajectory / "online_calibration.jsonl"))
    if poses.empty or not calibrations:
        raise ValueError(f"Missing Aria trajectory or online calibration in {trajectory}")
    poses = poses.sort_values("tracking_timestamp_us", kind="stable")
    pose_indices = nearest_indices(poses["tracking_timestamp_us"].to_numpy(), timestamps)
    calibrations.sort(key=lambda item: item.tracking_timestamp)
    calibration_times = [item.tracking_timestamp.total_seconds() * 1e6 for item in calibrations]
    calibration_indices = nearest_indices(np.asarray(calibration_times), timestamps)

    values = poses.iloc[pose_indices][columns[1:]].to_numpy()
    world_from_devices = np.repeat(np.eye(4)[None], len(values), axis=0)
    world_from_devices[:, :3, 3] = values[:, :3]
    world_from_devices[:, :3, :3] = Rotation.from_quat(values[:, 3:]).as_matrix()
    return {
        float(timestamp): (world_from_device, calibrations[calibration_index])
        for timestamp, world_from_device, calibration_index in zip(
            timestamps, world_from_devices, calibration_indices
        )
    }


def build_depth(points_world, destination_calibration, camera_from_world, pose, floor_height, shape):
    depth = np.full(shape, np.inf, dtype=np.float32)
    camera_points = (camera_from_world @ np.column_stack((points_world, np.ones(len(points_world)))).T).T
    height, width = shape
    pixels = []
    selected_points = []
    for point_camera, point_world in zip(camera_points[:, :3], points_world):
        if point_camera[2] <= 0:
            continue
        pixel = destination_calibration.project(point_camera)
        if pixel is not None and 0 <= pixel[0] < width and 0 <= pixel[1] < height:
            pixels.append(pixel)
            selected_points.append(point_world)
    if pixels:
        # The original depth export uses float32 floor-aligned points and pixel coordinates.
        uv = np.asarray(pixels, dtype=np.float32)
        world = (np.asarray(selected_points) - [0, 0, floor_height]).astype(np.float32)
        w2c = np.linalg.inv(pose)
        z = ((w2c[:3, :3] @ world.T).T + w2c[:3, 3])[:, 2]
        u, v = uv.T
        valid = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (z > 0.01) & (z < 200.0)
        np.minimum.at(depth, (v[valid].astype(np.intp), u[valid].astype(np.intp)), z[valid])
    depth[~np.isfinite(depth)] = 0
    return depth


def frame_names(frame_index):
    return {folder: filename.format(frame_index) for folder, filename in FRAME_FILES.items()}


def sequence_complete(path, frame_count):
    if not path.is_dir() or set(p.name for p in path.iterdir()) != FRAME_FILES.keys():
        return False
    expected = {key: set() for key in FRAME_FILES}
    for index in range(frame_count):
        for folder, name in frame_names(index).items():
            expected[folder].add(name)
    return all(
        (path / folder).is_dir()
        and {p.name for p in (path / folder).iterdir()} == names
        and all((path / folder / name).is_file() for name in names)
        for folder, names in expected.items()
    )


def export_segment(segment, timestamps, camera_data, observed_times, points_by_time, video, output, staging):
    # Publish a segment directory only after all four modalities are written.
    with TemporaryDirectory(dir=staging) as directory:
        staged = Path(directory) / segment.name
        for folder in FRAME_FILES:
            (staged / folder).mkdir(parents=True)
        for index, frame_id in enumerate(segment.frames):
            ts = float(timestamps[frame_id])
            cloud = points_by_time.get(observed_times.get(ts))
            if cloud is None:
                raise ValueError(f"No semidense points within 50 ms of frame {frame_id}")
            world_from_device, online_calib = camera_data[ts]
            rgb_calib = next(cam for cam in online_calib.camera_calibs if cam.get_label() == "camera-rgb")
            camera_from_world = (
                np.linalg.inv(rgb_calib.get_transform_device_camera().to_matrix())
                @ np.linalg.inv(world_from_device)
            )
            next_frame = int(video.get(cv2.CAP_PROP_POS_FRAMES))
            gap = frame_id - next_frame
            if 0 <= gap < FRAME_STRIDE:
                for _ in range(gap):
                    if not video.grab():
                        raise ValueError(f"Could not advance to frame {frame_id}")
            elif not video.set(cv2.CAP_PROP_POS_FRAMES, frame_id):
                raise ValueError(f"Could not seek to frame {frame_id}")
            ok, image = video.read()
            if not ok:
                raise ValueError(f"Could not decode frame {frame_id}")
            height, width = image.shape[:2]
            source_calib = rgb_calib.rescale(
                np.array([width, height]), width / rgb_calib.get_image_size()[0]
            )
            target_calib = calibration.get_linear_camera_calibration(
                width, height, source_calib.get_focal_lengths()[0], "linear_rgb_448"
            )
            rectified = calibration.distort_by_calibration(image, target_calib, source_calib)
            rectified = cv2.rotate(rectified, cv2.ROTATE_90_COUNTERCLOCKWISE)
            # Preserve the decoded pixel values of the training PNGs. The old builder
            # converted its rectified JPEGs to PNG. Keep that step in memory.
            ok, jpeg = cv2.imencode(".jpg", rectified)
            if not ok:
                raise ValueError(f"Could not encode frame {frame_id}")
            rgb = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
            fx, fy = target_calib.get_focal_lengths()
            cx, cy = target_calib.get_principal_point()
            intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            pose = np.linalg.inv(camera_from_world)
            pose[2, 3] -= segment.floor_height
            depth = build_depth(cloud, target_calib, camera_from_world, pose, segment.floor_height, rgb.shape[:2])
            files = frame_names(index)
            if not cv2.imwrite(str(staged / "rgb" / files["rgb"]), rgb):
                raise OSError(f"Could not write RGB {segment.name}/{files['rgb']}")
            np.savez(staged / "cam" / files["cam"], pose=pose, intrinsics=intrinsics)
            np.save(staged / "depth" / files["depth"], depth)
            info = {
                "original_frame_id": frame_id,
                "output_frame_id": index,
                "timestamp_us": ts,
                "intrinsic_K": intrinsics.tolist(),
                "extrinsic_T_cw": camera_from_world.tolist(),
            }
            (staged / "camera" / files["camera"]).write_text(json.dumps(info) + "\n", encoding="utf-8")

        target = output / segment.name
        if target.exists():
            raise FileExistsError(f"Output already exists: {target}")
        staged.rename(target)


def build_take(egoexo_root, take, capture_name, segments, output, staging):
    cv2.setNumThreads(1)
    rgb_stream = next(
        (camera_data["rgb"] for camera, camera_data in take["frame_aligned_videos"].items()
         if camera.lower().startswith("aria") and "rgb" in camera_data),
        None,
    )
    if rgb_stream is None:
        return {segment.name: "No Aria RGB stream in takes.json" for segment in segments}
    take_root = egoexo_root / take["root_dir"]
    video_path = take_root / "frame_aligned_videos" / "downscaled" / "448" / Path(rgb_stream["relative_path"]).name
    stream = f"{rgb_stream['cam_id']}_{rgb_stream['stream_id']}"
    column = f"{stream}_capture_timestamp_ns"
    try:
        capture_path = egoexo_root / "captures" / capture_name / "timesync.csv"
        if not capture_path.is_file():
            capture_path = egoexo_root / "capture" / capture_name / "timesync.csv"
        timesync = pd.read_csv(capture_path, usecols=[column])[column].to_numpy()
        frame_ids = sorted({frame for segment in segments for frame in segment.frames})
        offset = int(take["timesync_start_idx"])
        timestamps = {
            index: timesync[offset + index] / 1000
            for index in frame_ids if 0 <= offset + index < len(timesync)
        }
        timestamps = {index: ts for index, ts in timestamps.items() if np.isfinite(ts) and ts > 0}
        selected_times = np.unique(list(timestamps.values()))
        if not len(selected_times):
            raise ValueError("No valid Aria capture timestamps")
        trajectory = take_root / "trajectory"
        camera_data = load_camera_data(trajectory, selected_times)
        observed_times, points_by_time = load_observed_points(trajectory, selected_times)
        if not observed_times:
            raise ValueError("No synchronized semidense observations")
        video = cv2.VideoCapture(str(video_path))
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        return {segment.name: str(error) for segment in segments}

    errors = {}
    try:
        if not video.isOpened():
            return {segment.name: f"Could not open {video_path}" for segment in segments}
        for segment in segments:
            try:
                export_segment(
                    segment, timestamps, camera_data, observed_times, points_by_time, video, output, staging,
                )
            except (OSError, ValueError, KeyError, StopIteration, cv2.error) as error:
                errors[segment.name] = str(error) or type(error).__name__
    finally:
        video.release()
    return errors


def save_motion_index(output, split, motion, completed):
    import torch

    target = output / "ee4d_motion_uniegomotion"
    target.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target) as directory:
        temp = Path(directory) / f"ee_{split}.pt"
        torch.save({name: item for name, item in motion.items() if name in completed}, temp)
        temp.replace(target / temp.name)


def build_split(args, split, motion_path, takes, captures, excluded, staging):
    import torch

    motion = torch.load(motion_path, map_location="cpu", weights_only=False, mmap=True)
    output = args.output / split
    output.mkdir(parents=True, exist_ok=True)
    requested = set(args.sequence) if args.sequence else motion.keys()
    excluded_names = {name for scope, name in excluded if scope is None or scope == split}
    selected = requested & motion.keys()
    pending = defaultdict(list)
    completed = {path.name for path in output.iterdir() if path.is_dir()}
    extra = (completed - motion.keys()) | (completed & excluded_names)
    if extra:
        raise ValueError(
            f"{output} contains excluded or unknown sequences ({', '.join(sorted(extra)[:5])}). "
            "Use a clean output directory."
        )
    errors = {}
    for name in sorted((selected | completed) - excluded_names):
        take_name, start, stop = name.rsplit("___", 2)
        entry = motion[name]
        segment = Segment(name, int(start), int(stop), float(entry["floor_height"]))
        if (
            Path(name).name != name
            or segment.start != entry["start_idx"]
            or segment.stop != entry["end_idx"]
            or (segment.stop - segment.start) % FRAME_STRIDE
            or len(segment.frames) != entry["num_frames"]
            or not len(segment.frames)
        ):
            errors[name] = "Invalid or inconsistent motion segment frame range"
        elif name in completed:
            if not sequence_complete(output / name, len(segment.frames)):
                errors[name] = "Existing sequence is incomplete or contains extra files. Use a clean output directory."
        elif take_name in takes and takes[take_name]["capture_uid"] in captures:
            pending[take_name].append(segment)
        else:
            errors[name] = "Missing EgoExo4D take or capture metadata"

    tasks = [
        (args.egoexo_root, takes[take_name], captures[takes[take_name]["capture_uid"]], segments, output, staging)
        for take_name, segments in pending.items()
    ]
    if tasks:
        if args.workers == 1:
            results = (build_take(*task) for task in tasks)
            for result in tqdm(results, total=len(tasks), desc=f"Build {split} takes"):
                errors.update(result)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as workers:
                futures = [workers.submit(build_take, *task) for task in tasks]
                for future in tqdm(futures, desc=f"Build {split} takes"):
                    errors.update(future.result())

    completed.update(segment.name for segments in pending.values() for segment in segments)
    completed.difference_update(errors)
    save_motion_index(args.output, split, motion, completed)
    skipped = len(selected & excluded_names)
    report = args.output / f"build_{split}.json"
    report.write_text(
        json.dumps({"complete": len(completed), "excluded": skipped, "failed": errors}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"{split}: {len(completed)} complete, {skipped} excluded, {len(errors)} failed. {report}")
    return bool(errors), selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--egoexo-root", type=Path, required=True, help="EgoExo4D download directory")
    parser.add_argument("--motion-root", type=Path, required=True, help="Processed EE4D-Motion download directory")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for EE4D-JSM")
    parser.add_argument("--split", choices=["all", "train", "val"], default="all")
    parser.add_argument("--sequence", action="append", help="Build just this segment. May be repeated.")
    parser.add_argument("--exclude-list", type=Path, help="Additional exclusions, one sequence or split and sequence per line")
    parser.add_argument("--workers", type=int, default=1, help="Number of takes to process concurrently")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output = args.output.resolve()
    if args.output in (args.egoexo_root.resolve(), args.motion_root.resolve()):
        parser.error("--output must be separate from the input roots")
    try:
        takes = {entry["take_name"]: entry for entry in read_json(args.egoexo_root / "takes.json")}
        captures = {entry["capture_uid"]: entry["capture_name"] for entry in read_json(args.egoexo_root / "captures.json")}
        excluded = read_exclusions(EXCLUSION_FILE)
        if args.exclude_list:
            excluded.update(read_exclusions(args.exclude_list))
        splits = ("train", "val") if args.split == "all" else (args.split,)
        motion_paths = {split: args.motion_root / "uniegomotion" / f"ee_{split}.pt" for split in splits}
        for motion_path in motion_paths.values():
            if not motion_path.is_file():
                raise FileNotFoundError(f"Missing processed EE4D-Motion file: {motion_path}")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    args.output.mkdir(parents=True, exist_ok=True)
    failed = False
    found = set()
    try:
        with TemporaryDirectory(prefix=".build-", dir=args.output) as staging:
            # Keep temporary directories out of the train/val directories enumerated by loaders.
            for split, motion_path in motion_paths.items():
                split_failed, matched = build_split(args, split, motion_path, takes, captures, excluded, staging)
                failed |= split_failed
                found.update(matched)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    missing = set(args.sequence or ()) - found
    if missing:
        parser.error(f"Unknown sequences in selected splits: {', '.join(sorted(missing))}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
