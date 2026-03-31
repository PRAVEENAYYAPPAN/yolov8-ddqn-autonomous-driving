"""
Integrated Perception–Decision Pipeline
========================================
Connects YOLOv8Detector → StateEncoder → DDQNAgent in a single
closed-loop system ready for real-time camera or video inference.

Usage
-----
    pipeline = Pipeline.from_config(cfg)
    pipeline.run_camera(camera_index=0)     # live webcam
    pipeline.run_video("road_clip.mp4")     # video file
    pipeline.run_single(frame)              # single frame
"""

from __future__ import annotations
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src.perception.yolov8_detector import YOLOv8Detector, DetectionResult
from src.perception.state_encoder import StateEncoder
from src.decision.ddqn_agent import DDQNAgent
from src.decision.reward_function import ACTION_NAMES


class Pipeline:
    """
    End-to-end YOLOv8 + DDQN pipeline.

    Perception:  Camera frame → YOLOv8Detector → DetectionResult
    Encoding:    DetectionResult → StateEncoder → state vector (20-dim)
    Decision:    state vector → DDQNAgent → action
    """

    def __init__(
        self,
        detector: YOLOv8Detector,
        encoder: StateEncoder,
        agent: DDQNAgent,
        display: bool = True,
        record_path: Optional[str] = None,
        fps_target: int = 30,
    ):
        self.detector     = detector
        self.encoder      = encoder
        self.agent        = agent
        self.display      = display
        self.record_path  = record_path
        self.fps_target   = fps_target

        self._writer: Optional[cv2.VideoWriter] = None
        self._prev_action: int = 0
        self._frame_count: int = 0

        # Simple simulated ego state (updated after each action)
        self._ego_speed: float = 0.5
        self._ego_lane:  float = 0.0

    # ── Main entry points ─────────────────────────────────────────────────────

    def run_camera(self, camera_index: int = 0) -> None:
        """Run the pipeline on a live webcam feed. Press 'q' to quit."""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_index}")
        print(f"[Pipeline] Running on camera {camera_index}. Press 'q' to quit.")
        self._run_capture(cap)

    def run_video(self, video_path: str) -> None:
        """Run the pipeline on a pre-recorded video file."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        print(f"[Pipeline] Running on video: {video_path}")
        self._run_capture(cap)

    def run_single(self, frame: np.ndarray) -> Tuple[int, DetectionResult]:
        """
        Process a single BGR frame.
        Returns (action_id, detection_result).
        """
        result = self.detector.detect(frame)
        self.encoder.update_ego_state(self._ego_speed, self._ego_lane)
        state = self.encoder.encode(result)
        action = self.agent.select_action(state, eval_mode=True)
        self._apply_simulated_ego(action)
        return action, result

    # ── Internals ─────────────────────────────────────────────────────────────

    def _run_capture(self, cap: cv2.VideoCapture) -> None:
        """Core loop shared by camera + video sources."""
        frame_delay = 1.0 / self.fps_target

        # Get video properties
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"[Pipeline] Video: {fw}x{fh}, {total} frames total")

        # Calculate display size that fits screen (max 1280x720 display window)
        # but PROCESS and SAVE at original resolution
        display_w = min(fw, 1280)
        display_h = int(fh * (display_w / fw))

        if self.record_path:
            self._init_writer((fh, fw))

        # Create resizable window and set it to fit screen
        if self.display:
            cv2.namedWindow("YOLOv8 + DDQN Autonomous Driving", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("YOLOv8 + DDQN Autonomous Driving", display_w, display_h + 60)

        try:
            while True:
                t0 = time.perf_counter()
                ret, frame = cap.read()
                if not ret or frame is None:
                    print("[Pipeline] End of stream.")
                    break

                # Validate frame
                if frame.size == 0 or frame.shape[0] == 0:
                    continue

                # Fix color format
                if len(frame.shape) == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                elif frame.shape[2] == 4:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

                # Process at ORIGINAL resolution
                action, result = self.run_single(frame)
                self._frame_count += 1

                # Annotate at original resolution
                annotated = self._annotate_action(result, action)

                # Save at original resolution
                if self._writer is not None:
                    self._writer.write(annotated)

                # Display fitted to screen (window is resizable)
                if self.display:
                    cv2.imshow("YOLOv8 + DDQN Autonomous Driving", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:
                        print("[Pipeline] User quit.")
                        break

                # Print progress every 30 frames
                if self._frame_count % 30 == 0:
                    fps = 1000 / max(result.inference_time_ms, 1)
                    action_name = self.agent.ACTION_NAMES.get(action, str(action))
                    print(f"  Frame {self._frame_count}/{total} | FPS: {fps:.1f} | "
                          f"Objects: {len(result.detections)} | Action: {action_name}")

                # Target FPS throttle
                elapsed = time.perf_counter() - t0
                sleep = frame_delay - elapsed
                if sleep > 0:
                    time.sleep(sleep)
        finally:
            cap.release()
            if self._writer:
                self._writer.release()
            cv2.destroyAllWindows()

    def _apply_simulated_ego(self, action: int) -> None:
        """Keep a simple simulated ego state for state encoding continuity."""
        if action == 0:   # Accelerate
            self._ego_speed = min(1.0, self._ego_speed + 0.05)
        elif action == 1: # Decelerate
            self._ego_speed = max(0.0, self._ego_speed - 0.05)
        elif action == 2: # Lane left
            self._ego_lane = max(-1.0, self._ego_lane - 1.0)
        elif action == 3: # Lane right
            self._ego_lane = min(1.0, self._ego_lane + 1.0)
        elif action == 4: # Stop
            self._ego_speed = 0.0

    def _annotate_action(self, result: DetectionResult, action: int) -> np.ndarray:
        """Draw detections + current action decision on the frame."""
        img = result.annotated_frame()
        action_name = ACTION_NAMES.get(action, str(action))

        # Action panel
        panel_h = 60
        panel = np.zeros((panel_h, img.shape[1], 3), dtype=np.uint8)
        panel[:] = (30, 30, 30)

        ACTION_COLORS = {
            0: (0, 200, 0),    # Accelerate  → green
            1: (0, 120, 255),  # Decelerate  → orange
            2: (255, 200, 0),  # Lane Left   → cyan-ish
            3: (255, 200, 0),  # Lane Right  → cyan-ish
            4: (0, 0, 255),    # Stop        → red
        }
        color = ACTION_COLORS.get(action, (200, 200, 200))

        cv2.putText(panel, f"DECISION: {action_name}",
                    (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)
        cv2.putText(panel, f"Speed: {self._ego_speed:.2f}  Lane: {self._ego_lane:+.0f}  Frame: {self._frame_count}",
                    (img.shape[1] - 380, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        return np.vstack([img, panel])

    def _init_writer(self, frame_size: Tuple[int, int]) -> None:
        if self.record_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(
                self.record_path, fourcc, self.fps_target,
                (frame_size[1], frame_size[0] + 60)  # +60 for action panel
            )

    # ── Factory ───────────────────────────────────────────────────────────────

    @staticmethod
    def from_config(cfg: dict) -> "Pipeline":
        """Build a complete Pipeline from a config dict."""
        detector = YOLOv8Detector.from_config(cfg)
        encoder  = StateEncoder.from_config(cfg)

        agent = DDQNAgent.from_config(cfg)
        ddqn_path = cfg["paths"].get("best_ddqn_model", "")
        if ddqn_path and Path(ddqn_path).exists():
            agent.load(ddqn_path)
        else:
            print("[Pipeline] Warning: no DDQN checkpoint found; agent will act randomly.")

        pc = cfg.get("pipeline", {})
        return Pipeline(
            detector=detector,
            encoder=encoder,
            agent=agent,
            display=pc.get("display", True),
            record_path=pc.get("record_path") if pc.get("record") else None,
            fps_target=pc.get("fps_target", 30),
        )