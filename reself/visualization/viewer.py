import time
from typing import Optional, Tuple

import numpy as np
import viser
import viser.transforms as viser_tf

MESH_COLOR = (230, 150, 40)
TRAJ_COLOR = (236, 163, 58)
CAM_COLOR = (66, 133, 244)


def _initial_camera_view(
    traj_T: np.ndarray,
    verts: np.ndarray,
    pointcloud: Optional[np.ndarray],
    up_direction: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    arrays = [traj_T[:, :3, 3], verts.reshape(-1, 3)]
    if pointcloud is not None and len(pointcloud) > 0:
        arrays.append(pointcloud.reshape(-1, 3))
    xyz = np.concatenate(arrays, axis=0)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if len(xyz) == 0:
        return np.array([3.0, -3.0, 2.0], dtype=np.float32), np.zeros(3, dtype=np.float32)
    lower, upper = np.quantile(xyz, (0.01, 0.99), axis=0)
    look_at = ((lower + upper) * 0.5).astype(np.float32)
    radius = max(float(np.linalg.norm(upper - lower) * 0.5), 1.0)
    side = np.cross(up_direction, (0.0, 0.0, 1.0))
    if np.linalg.norm(side) < 0.1:
        side = np.cross(up_direction, (0.0, 1.0, 0.0))
    side /= np.linalg.norm(side)
    forward = np.cross(side, up_direction)
    position = look_at + radius * (1.4 * side - 2.4 * forward + 1.2 * up_direction)
    return position.astype(np.float32), look_at


class SceneViewer:
    def __init__(
        self,
        *,
        seq_key: str,
        traj_T_raw: np.ndarray,
        verts_raw: np.ndarray,
        faces: np.ndarray,
        pointcloud: Optional[np.ndarray],
        pointcloud_colors: Optional[np.ndarray] = None,
        raw_camera_T: Optional[np.ndarray],
        rgb_frames: Optional[np.ndarray],
        frame_indices: Optional[list[int]],
        up_direction: Optional[np.ndarray],
        host: str,
        port: int,
        initial_fps: float,
        camera_stride: int,
    ) -> None:
        self.seq_key = seq_key
        self.traj_T_raw = traj_T_raw
        self.verts_raw = verts_raw
        self.faces = faces
        self.pointcloud = pointcloud
        self.pointcloud_colors = pointcloud_colors
        self.raw_camera_T = raw_camera_T
        self.rgb_frames = rgb_frames
        self.frame_indices = frame_indices if frame_indices is not None else range(len(verts_raw))
        self.camera_stride = max(1, camera_stride)
        up_norm = np.linalg.norm(up_direction) if up_direction is not None else 0.0
        self.up_direction = (
            up_direction / up_norm if np.isfinite(up_norm) and up_norm > 1e-6
            else np.array([0.0, 0.0, 1.0], dtype=np.float32)
        )
        self.initial_view = _initial_camera_view(traj_T_raw, verts_raw, pointcloud, self.up_direction)

        self.server = viser.ViserServer(host=host, port=port)
        self.server.scene.set_up_direction(tuple(self.up_direction.tolist()))
        self.server.scene.world_axes.visible = False

        self.mesh_handle = None
        self.traj_handle = None
        self.root_frame_handle = None
        self.pointcloud_handle = None
        self.camera_handles = []

        self._build_gui(initial_fps)
        self._create_scene()
        self._apply_visibility()
        self._update_frame(0)
        self.server.on_client_connect(self._on_client_connect)
        for client in self.server.get_clients().values():
            self._apply_default_view(client)

    def _build_gui(self, initial_fps: float) -> None:
        with self.server.gui.add_folder("Playback"):
            self.gui_frame = self.server.gui.add_slider(
                "Frame", min=0, max=max(len(self.verts_raw) - 1, 1), step=1,
                initial_value=0, disabled=len(self.verts_raw) == 1,
            )
            self.gui_playing = self.server.gui.add_checkbox(
                "Play", initial_value=False, disabled=len(self.verts_raw) == 1
            )
            self.gui_fps = self.server.gui.add_slider(
                "FPS", min=min(1.0, initial_fps), max=max(30.0, initial_fps),
                step=0.1, initial_value=initial_fps,
            )
            self.gui_source_frame = self.server.gui.add_text("Video frame", "", disabled=True)

        self.gui_image = None
        if self.rgb_frames is not None:
            self.gui_image = self.server.gui.add_image(self.rgb_frames[0], label=self.seq_key)

        with self.server.gui.add_folder("Visibility"):
            self.gui_show_mesh = self.server.gui.add_checkbox("Body", initial_value=True)
            self.gui_show_traj = self.server.gui.add_checkbox("Camera Path", initial_value=True)
            self.gui_show_root = self.server.gui.add_checkbox("Current Camera", initial_value=True)
            self.gui_show_pointcloud = self.server.gui.add_checkbox("Point Cloud", initial_value=self.pointcloud is not None)
            self.gui_show_cameras = self.server.gui.add_checkbox("Camera Frames", initial_value=self.raw_camera_T is not None)

        @self.gui_frame.on_update
        def _(_) -> None:
            self._update_frame(int(self.gui_frame.value))

        for gui_handle in [
            self.gui_show_mesh,
            self.gui_show_traj,
            self.gui_show_root,
            self.gui_show_pointcloud,
            self.gui_show_cameras,
        ]:

            @gui_handle.on_update
            def _(_) -> None:
                self._apply_visibility()

    def _create_scene(self) -> None:
        self.mesh_handle = self.server.scene.add_mesh_simple(
            "/pred/body",
            vertices=self.verts_raw[0].astype(np.float32),
            faces=self.faces,
            color=MESH_COLOR,
            opacity=0.85,
            material="standard",
            side="double",
        )
        camera_poses = self.raw_camera_T if self.raw_camera_T is not None else self.traj_T_raw
        if len(camera_poses) > 1:
            positions = camera_poses[:, :3, 3]
            self.traj_handle = self.server.scene.add_line_segments(
                "/pred/traj",
                points=np.stack((positions[:-1], positions[1:]), axis=1),
                line_width=3.0,
                colors=TRAJ_COLOR,
            )
        self.root_frame_handle = self.server.scene.add_frame(
            "/pred/current_camera",
            axes_length=0.2,
            axes_radius=0.008,
            origin_radius=0.012,
        )
        if self.pointcloud is not None and len(self.pointcloud) > 0:
            colors = self.pointcloud_colors
            if colors is None:
                colors = np.full((len(self.pointcloud), 3), 180, dtype=np.uint8)
            self.pointcloud_handle = self.server.scene.add_point_cloud(
                "/scene/points",
                points=self.pointcloud.astype(np.float32),
                colors=colors,
                point_size=0.006,
                point_shape="circle",
            )
        if self.raw_camera_T is not None and len(self.raw_camera_T) > 0:
            for frame_idx in range(0, len(self.raw_camera_T), self.camera_stride):
                pose_T = self.raw_camera_T[frame_idx]
                handle = self.server.scene.add_frame(
                    f"/camera/{frame_idx}",
                    wxyz=viser_tf.SO3.from_matrix(pose_T[:3, :3]).wxyz,
                    position=pose_T[:3, 3],
                    axes_length=0.12,
                    axes_radius=0.004,
                    origin_radius=0.008,
                )
                self.camera_handles.append(handle)

    def _apply_visibility(self) -> None:
        if self.mesh_handle is not None:
            self.mesh_handle.visible = self.gui_show_mesh.value
        if self.traj_handle is not None:
            self.traj_handle.visible = self.gui_show_traj.value
        if self.root_frame_handle is not None:
            self.root_frame_handle.visible = self.gui_show_root.value
        if self.pointcloud_handle is not None:
            self.pointcloud_handle.visible = self.gui_show_pointcloud.value
        for handle in self.camera_handles:
            handle.visible = self.gui_show_cameras.value

    def _update_frame(self, frame_idx: int) -> None:
        frame_idx = int(np.clip(frame_idx, 0, len(self.verts_raw) - 1))
        camera_poses = self.raw_camera_T if self.raw_camera_T is not None else self.traj_T_raw
        pose_T = camera_poses[frame_idx]
        self.mesh_handle.vertices = self.verts_raw[frame_idx].astype(np.float32)
        self.root_frame_handle.position = pose_T[:3, 3].astype(np.float32)
        self.root_frame_handle.wxyz = viser_tf.SO3.from_matrix(pose_T[:3, :3]).wxyz
        self.gui_source_frame.value = str(self.frame_indices[frame_idx])
        if self.gui_image is not None:
            self.gui_image.image = self.rgb_frames[frame_idx]

    def _apply_default_view(self, client) -> None:
        position, look_at = self.initial_view
        client.camera.up_direction = tuple(self.up_direction.tolist())
        client.camera.position = tuple(position.tolist())
        client.camera.look_at = tuple(look_at.tolist())

    def _on_client_connect(self, client) -> None:
        self._apply_default_view(client)

    def run(self) -> None:
        while True:
            if self.gui_playing.value:
                started = time.monotonic()
                self.gui_frame.value = (self.gui_frame.value + 1) % len(self.verts_raw)
                time.sleep(max(0.0, 1.0 / float(self.gui_fps.value) - (time.monotonic() - started)))
            else:
                time.sleep(0.05)
