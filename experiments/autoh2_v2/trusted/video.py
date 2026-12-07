#!/usr/bin/env python3
"""Headless H.264 video recording with fixed simulation-time cadence."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import pybullet as p


class VideoWriter:
    def __init__(self, path: Path, width: int, height: int, fps: int):
        self.path = path
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.frames = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg not found; cannot record H.264 video")
        self.proc = subprocess.Popen(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{self.width}x{self.height}", "-r", str(self.fps), "-i", "-",
                "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-preset", "veryfast", str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def add(self, rgb: np.ndarray) -> None:
        frame = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
        self.proc.stdin.write(frame.tobytes())
        self.frames += 1

    def close(self) -> dict:
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait(timeout=180)
            self.proc = None
        return verify_video(self.path, self.frames, self.fps)


def verify_video(path: Path, expected_frames: int, fps: int) -> dict:
    out = {"path": str(path), "expected_frames": int(expected_frames), "fps": int(fps)}
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None or not path.exists():
        out["verified"] = False
        out["note"] = "ffprobe unavailable or file missing"
        return out
    try:
        raw = subprocess.check_output(
            [
                ffprobe, "-v", "error", "-select_streams", "v:0",
                "-count_frames", "-show_entries",
                "stream=nb_read_frames,duration,codec_name,width,height,pix_fmt",
                "-of", "json", str(path),
            ],
            timeout=120,
        )
        data = json.loads(raw.decode("utf-8"))
        stream = data.get("streams", [{}])[0]
        out.update(
            {
                "codec": stream.get("codec_name"),
                "width": stream.get("width"),
                "height": stream.get("height"),
                "pix_fmt": stream.get("pix_fmt"),
                "frames": int(stream.get("nb_read_frames", 0)),
                "duration_s": float(stream.get("duration", 0.0)),
            }
        )
        out["verified"] = int(out["frames"]) == int(expected_frames)
        out["expected_duration_s"] = float(expected_frames) / float(fps)
        out["duration_ok"] = abs(float(out["duration_s"]) - out["expected_duration_s"]) < 0.25
    except Exception as exc:
        out["verified"] = False
        out["error"] = repr(exc)
    return out


class Camera:
    def __init__(
        self,
        name: str,
        distance: float = 4.2,
        target_height: float = 0.95,
        fov: float = 50.0,
        width: int = 640,
        height: int = 480,
    ):
        self.name = name
        self.distance = float(distance)
        self.target_height = float(target_height)
        self.fov = float(fov)
        self.width = int(width)
        self.height = int(height)
        if name == "front":
            self.offset = np.array([self.distance, 0.0, 0.35])
        elif name == "side":
            self.offset = np.array([0.0, self.distance, 0.35])
        else:
            self.offset = np.array([self.distance * 0.7, self.distance * 0.7, 0.45])
        self.proj = p.computeProjectionMatrixFOV(
            fov=self.fov, aspect=self.width / self.height, nearVal=0.1, farVal=50.0
        )

    def view(self, target_xy: np.ndarray) -> list:
        target = [float(target_xy[0]), float(target_xy[1]), self.target_height]
        eye = [
            target[0] + float(self.offset[0]),
            target[1] + float(self.offset[1]),
            target[2] + float(self.offset[2]),
        ]
        return p.computeViewMatrix(cameraEyePosition=eye, cameraTargetPosition=target, cameraUpVector=[0, 0, 1])

    def render(self, target_xy: np.ndarray, renderer: int = p.ER_TINY_RENDERER) -> np.ndarray:
        view = self.view(target_xy)
        _, _, rgba, _, _ = p.getCameraImage(
            self.width, self.height,
            viewMatrix=view, projectionMatrix=self.proj,
            renderer=renderer, shadow=True,
        )
        return np.reshape(rgba, (self.height, self.width, 4))[:, :, :3]
