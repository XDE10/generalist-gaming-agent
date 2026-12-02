"""Zero-shot Neural Virtual Mod & Jarvis HUD prototype (game-agnostic).

Consumes GGA's native 20 FPS `obs.frames` (4 frames per 200ms grid point) +
exact `obs.held` / `obs.program` action history to reconstruct:
1. Camera ego-motion estimate (background pan rejection).
2. Independent moving foreground entities with Kalman-smoothed velocity.
3. Self-supervised Granger-style causal Hero Lock (action <-> entity velocity).
4. Extrapolated 0.5s trajectory vectors + Time-To-Collision (TTC) alerts.
5. Jarvis HUD composite canvas (HUD overlay + log-time filmstrip) for VLM input.

Designed to stay well under 25ms per 200ms grid point (130ms next-grid budget).
"""
from __future__ import annotations

import io
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass
class TrackedEntity:
    eid: int
    x: float          # normalized [0, 1]
    y: float          # normalized [0, 1]
    vx: float         # normalized units / sec
    vy: float         # normalized units / sec
    w: float          # normalized width
    h: float          # normalized height
    area: float       # normalized area
    bgr: tuple[int, int, int]
    age: int = 1
    missed: int = 0
    causal_score: float = 0.0
    is_hero: bool = False


@dataclass
class VirtualModState:
    frame_idx: int
    elapsed_s: float
    width: int
    height: int
    bg_vx: float
    bg_vy: float
    entities: list[TrackedEntity]
    hero_id: int | None
    ttc_alerts: list[tuple[int, float, float, float]]  # (eid, ttc_s, ix, iy)
    motion_ratio: float
    scene_cut: bool
    process_ms: float


def decode_jpeg_bgr(jpeg_bytes: bytes, reduced: int = 1) -> np.ndarray:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    flag = cv2.IMREAD_COLOR
    if reduced == 4:
        flag = cv2.IMREAD_REDUCED_COLOR_4
    elif reduced == 2:
        flag = cv2.IMREAD_REDUCED_COLOR_2
    img = cv2.imdecode(arr, flag)
    if img is None:
        pil = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return img


def action_direction_from_keys(keys: list[str] | set[str]) -> tuple[float, float]:
    ks = {k.lower() for k in keys}
    ax = 0.0
    ay = 0.0
    if ks & {"arrowleft", "a", "left"}:
        ax -= 1.0
    if ks & {"arrowright", "d", "right"}:
        ax += 1.0
    if ks & {"arrowup", "w", "up"}:
        ay -= 1.0
    if ks & {"arrowdown", "s", "down"}:
        ay += 1.0
    norm = math.hypot(ax, ay)
    if norm > 0:
        ax /= norm
        ay /= norm
    return ax, ay


class NeuralVirtualMod:
    """Game-agnostic real-time 20 FPS entity & physics extractor."""

    def __init__(self, proc_width: int = 320, max_entities: int = 32) -> None:
        self.proc_width = proc_width
        self.max_entities = max_entities
        self.reset()

    def reset(self) -> None:
        self._next_eid = 1
        self._tracks: dict[int, TrackedEntity] = {}
        self._prev_gray: np.ndarray | None = None
        self._prev_t: float | None = None
        self._last_action_dir: tuple[float, float] = (0.0, 0.0)
        self._thumb_history: deque[tuple[float, np.ndarray]] = deque(maxlen=120)
        self._last_bgr: np.ndarray | None = None
        self._last_state: VirtualModState | None = None

    def _estimate_ego_motion(self, prev_g: np.ndarray, curr_g: np.ndarray) -> tuple[float, float]:
        pts = cv2.goodFeaturesToTrack(prev_g, maxCorners=60, qualityLevel=0.05, minDistance=12)
        if pts is None or len(pts) < 8:
            return 0.0, 0.0
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_g, curr_g, pts, None, winSize=(15, 15), maxLevel=2
        )
        if nxt is None or status is None:
            return 0.0, 0.0
        good_prev = pts[status.ravel() == 1]
        good_nxt = nxt[status.ravel() == 1]
        if len(good_prev) < 6:
            return 0.0, 0.0
        d = (good_nxt - good_prev).reshape(-1, 2)
        # Median captures dominant camera scroll while ignoring moving foreground sprites
        med_dx = float(np.median(d[:, 0]))
        med_dy = float(np.median(d[:, 1]))
        if math.hypot(med_dx, med_dy) < 0.6:
            return 0.0, 0.0
        return med_dx, med_dy

    def _detect_moving_blobs(
        self,
        prev_g: np.ndarray,
        curr_g: np.ndarray,
        curr_small_bgr: np.ndarray,
        shift_x: float,
        shift_y: float,
    ) -> tuple[list[tuple[float, float, float, float, float, tuple[int, int, int]]], float]:
        sh, sw = curr_g.shape
        if abs(shift_x) > 0.5 or abs(shift_y) > 0.5:
            M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            warped_prev = cv2.warpAffine(prev_g, M, (sw, sh), borderMode=cv2.BORDER_REPLICATE)
        else:
            warped_prev = prev_g

        diff = cv2.absdiff(curr_g, warped_prev)
        _, mask = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, kernel, iterations=1)

        motion_ratio = float(np.count_nonzero(mask)) / float(sw * sh)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

        detections = []
        min_area = max(6, int(sw * sh * 0.00012))
        max_area = int(sw * sh * 0.35)
        for lbl in range(1, num_labels):
            x, y, w, h, area = stats[lbl]
            if area < min_area or area > max_area:
                continue
            cx, cy = centroids[lbl]
            roi = curr_small_bgr[y : y + h, x : x + w]
            roi_m = labels[y : y + h, x : x + w] == lbl
            if np.any(roi_m):
                mean_col = roi[roi_m].mean(axis=0)
                bgr = (int(mean_col[0]), int(mean_col[1]), int(mean_col[2]))
            else:
                bgr = (200, 200, 200)
            detections.append(
                (cx / sw, cy / sh, w / sw, h / sh, area / float(sw * sh), bgr)
            )
        detections.sort(key=lambda item: -item[4])
        return detections[: self.max_entities], motion_ratio

    def _update_tracks(
        self,
        detections: list[tuple[float, float, float, float, float, tuple[int, int, int]]],
        dt: float,
        action_dir: tuple[float, float],
    ) -> None:
        dt = max(dt, 0.025)
        unmatched_tracks = set(self._tracks.keys())
        unmatched_dets = list(range(len(detections)))

        # Greedy nearest-neighbor matching using predicted position
        pairs = []
        for tid, tr in self._tracks.items():
            px = tr.x + tr.vx * dt
            py = tr.y + tr.vy * dt
            for di in unmatched_dets:
                dx, dy, dw, dh, darea, _ = detections[di]
                dist = math.hypot(dx - px, dy - py)
                if dist < 0.10:
                    pairs.append((dist, tid, di))
        pairs.sort(key=lambda p: p[0])

        matched_t = set()
        matched_d = set()
        ax, ay = action_dir
        has_act = math.hypot(ax, ay) > 0.1

        for _, tid, di in pairs:
            if tid in matched_t or di in matched_d:
                continue
            matched_t.add(tid)
            matched_d.add(di)
            tr = self._tracks[tid]
            nx, ny, nw, nh, narea, nbgr = detections[di]
            raw_vx = (nx - tr.x) / dt
            raw_vy = (ny - tr.y) / dt
            # Exponential smoothing for velocity stability
            alpha = 0.45
            tr.vx = alpha * raw_vx + (1 - alpha) * tr.vx
            tr.vy = alpha * raw_vy + (1 - alpha) * tr.vy
            tr.x, tr.y, tr.w, tr.h, tr.area, tr.bgr = nx, ny, nw, nh, narea, nbgr
            tr.age += 1
            tr.missed = 0
            # Self-supervised causal Hero Lock: align entity velocity with held directional keys
            speed = math.hypot(tr.vx, tr.vy)
            if has_act and speed > 0.02:
                cos_sim = (tr.vx * ax + tr.vy * ay) / (speed + 1e-6)
                tr.causal_score = 0.85 * tr.causal_score + 0.15 * cos_sim
            else:
                tr.causal_score *= 0.99

        # Age out unmatched tracks
        for tid in list(unmatched_tracks - matched_t):
            tr = self._tracks[tid]
            tr.missed += 1
            tr.x += tr.vx * dt * 0.5
            tr.y += tr.vy * dt * 0.5
            if tr.missed > 4:
                del self._tracks[tid]

        # Spawn new tracks
        for di in unmatched_dets:
            if di in matched_d or len(self._tracks) >= self.max_entities:
                continue
            nx, ny, nw, nh, narea, nbgr = detections[di]
            eid = self._next_eid
            self._next_eid += 1
            self._tracks[eid] = TrackedEntity(
                eid=eid, x=nx, y=ny, vx=0.0, vy=0.0, w=nw, h=nh, area=narea, bgr=nbgr
            )

    def _compute_hero_and_ttc(self) -> tuple[int | None, list[tuple[int, float, float, float]]]:
        hero_id = None
        best_score = 0.28
        for tr in self._tracks.values():
            tr.is_hero = False
            if tr.age >= 3 and tr.causal_score > best_score:
                best_score = tr.causal_score
                hero_id = tr.eid

        alerts: list[tuple[int, float, float, float]] = []
        if hero_id is not None and hero_id in self._tracks:
            hero = self._tracks[hero_id]
            hero.is_hero = True
            hr = 0.5 * math.hypot(hero.w, hero.h)
            for tr in self._tracks.values():
                if tr.eid == hero_id or tr.age < 2:
                    continue
                # Closest approach within t in [0.05, 0.60]s
                rx, ry = tr.x - hero.x, tr.y - hero.y
                rvx, rvy = tr.vx - hero.vx, tr.vy - hero.vy
                rv2 = rvx * rvx + rvy * rvy
                if rv2 < 1e-5:
                    continue
                t_star = -(rx * rvx + ry * rvy) / rv2
                if 0.05 <= t_star <= 0.60:
                    cx = rx + rvx * t_star
                    cy = ry + rvy * t_star
                    dist = math.hypot(cx, cy)
                    thresh = hr + 0.5 * math.hypot(tr.w, tr.h) + 0.015
                    if dist < thresh:
                        ix = hero.x + hero.vx * t_star
                        iy = hero.y + hero.vy * t_star
                        alerts.append((tr.eid, t_star, ix, iy))
            alerts.sort(key=lambda a: a[1])
        return hero_id, alerts[:5]

    def update(self, obs: Any) -> VirtualModState:
        t0 = time.perf_counter()
        frames = obs.frames if getattr(obs, "frames", None) else [(obs.elapsed_s, obs.image)]
        held_keys = (obs.held or {}).get("keys", [])
        action_dir = action_direction_from_keys(held_keys)
        self._last_action_dir = action_dir

        bg_vx, bg_vy = 0.0, 0.0
        motion_ratio = 0.0
        scene_cut = False
        last_small = None
        full_w = int((obs.info or {}).get("width", 0) or 0)
        full_h = int((obs.info or {}).get("height", 0) or 0)
        # Use libjpeg DCT 1/4 fast decode for large viewports (>900px wide), 1/2 for medium
        reduce_factor = 4 if full_w >= 900 else (2 if full_w >= 500 else 1)

        sample_frames = frames[-2:] if len(frames) >= 2 else frames
        for ts, jpeg in sample_frames:
            small_bgr = decode_jpeg_bgr(jpeg, reduced=reduce_factor)
            last_small = small_bgr
            sh_raw, sw_raw = small_bgr.shape[:2]
            if full_w == 0:
                full_w, full_h = sw_raw * reduce_factor, sh_raw * reduce_factor
            scale = self.proc_width / float(sw_raw)
            sh = max(64, int(round(sh_raw * scale)))
            small = (
                cv2.resize(small_bgr, (self.proc_width, sh), interpolation=cv2.INTER_AREA)
                if abs(scale - 1.0) > 0.15
                else small_bgr
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
                dt = max(0.025, float(ts) - float(self._prev_t or 0.0))
                sx, sy = self._estimate_ego_motion(self._prev_gray, gray)
                bg_vx = (sx / small.shape[1]) / dt
                bg_vy = (sy / small.shape[0]) / dt
                dets, motion_ratio = self._detect_moving_blobs(self._prev_gray, gray, small, sx, sy)
                if motion_ratio > 0.22:
                    # Full-screen transition (menu <-> gameplay / death popup / new level): flush stale tracks!
                    scene_cut = True
                    self._tracks.clear()
                else:
                    self._update_tracks(dets, dt, action_dir)

            self._prev_gray = gray
            self._prev_t = float(ts)

        if last_small is not None:
            self._last_bgr = last_small
            thumb = cv2.resize(last_small, (120, 75), interpolation=cv2.INTER_AREA)
            self._thumb_history.append((float(obs.elapsed_s), thumb))

        hero_id, alerts = self._compute_hero_and_ttc()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        state = VirtualModState(
            frame_idx=int(obs.frame or 0),
            elapsed_s=float(obs.elapsed_s),
            width=full_w,
            height=full_h,
            bg_vx=bg_vx,
            bg_vy=bg_vy,
            entities=sorted(self._tracks.values(), key=lambda e: (-int(e.is_hero), -e.age, -e.area)),
            hero_id=hero_id,
            ttc_alerts=alerts,
            motion_ratio=motion_ratio,
            scene_cut=scene_cut,
            process_ms=elapsed_ms,
        )
        self._last_state = state
        return state

    def render_jarvis_hud(self, max_width: int = 800) -> np.ndarray | None:
        if self._last_bgr is None or self._last_state is None:
            return None
        st = self._last_state
        img = self._last_bgr.copy()
        h, w = img.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            img = cv2.resize(img, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]

        # Subtle normalized coordinate grid (4x4) for VLM spatial grounding
        overlay = img.copy()
        for k in (1, 2, 3):
            gx = int(w * k / 4)
            gy = int(h * k / 4)
            cv2.line(overlay, (gx, 0), (gx, h), (90, 90, 90), 1)
            cv2.line(overlay, (0, gy), (w, gy), (90, 90, 90), 1)
        cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)

        # Draw tracked entities & clean clamped 0.5s future trajectory arrows
        for tr in st.entities[:18]:
            if tr.age < 2 and not tr.is_hero:
                continue
            cx, cy = int(tr.x * w), int(tr.y * h)
            bw, bh = max(8, int(tr.w * w)), max(8, int(tr.h * h))
            x1, y1 = max(0, cx - bw // 2), max(0, cy - bh // 2)
            x2, y2 = min(w - 1, cx + bw // 2), min(h - 1, cy + bh // 2)

            if tr.is_hero:
                color = (0, 255, 120)
                label = f"HERO#{tr.eid}"
                rad = max(24, int(min(w, h) * 0.08))
                cv2.circle(img, (cx, cy), rad, (0, 255, 120), 1, cv2.LINE_AA)
            else:
                color = (0, 210, 255)
                label = f"#{tr.eid}"

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2 if tr.is_hero else 1)
            cv2.putText(img, label, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)

            # Extrapolated 0.5s velocity vector (clamped to avoid cross-screen noise spikes)
            speed = math.hypot(tr.vx, tr.vy)
            if tr.age >= 3 and 0.03 <= speed <= 1.2:
                dvx = np.clip(tr.vx * 0.5, -0.18, 0.18)
                dvy = np.clip(tr.vy * 0.5, -0.18, 0.18)
                fx = int(np.clip((tr.x + dvx) * w, 0, w - 1))
                fy = int(np.clip((tr.y + dvy) * h, 0, h - 1))
                cv2.arrowedLine(img, (cx, cy), (fx, fy), (0, 140, 255) if not tr.is_hero else (0, 255, 180), 2, tipLength=0.28)

        # Draw TTC collision crosshairs
        for eid, ttc_s, ix, iy in st.ttc_alerts:
            px, py = int(np.clip(ix * w, 8, w - 8)), int(np.clip(iy * h, 8, h - 8))
            cv2.drawMarker(img, (px, py), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
            cv2.putText(img, f"TTC {ttc_s:.2f}s!", (px + 8, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)

        # Header telemetry bar
        bar_h = 26
        hud_text = (
            f"t={st.elapsed_s:4.1f}s | ent={len(st.entities):2d} | "
            f"hero={'#'+str(st.hero_id) if st.hero_id else 'none'} | "
            f"ego=({st.bg_vx:+.2f},{st.bg_vy:+.2f}) | mod={st.process_ms:.1f}ms"
        )
        cv2.rectangle(img, (0, 0), (w, bar_h), (15, 18, 24), -1)
        cv2.putText(img, hud_text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 245, 255), 1, cv2.LINE_AA)

        # Bottom logarithmic filmstrip (up to 4 historical snapshots)
        strip_h = 68
        strip = np.full((strip_h, w, 3), 18, dtype=np.uint8)
        if self._thumb_history:
            now_t = st.elapsed_s
            offsets = [8.0, 4.0, 1.5, 0.4]
            slot_w = w // len(offsets)
            for idx, dt_back in enumerate(offsets):
                target_t = max(0.0, now_t - dt_back)
                best_t, best_thumb = min(self._thumb_history, key=lambda x: abs(x[0] - target_t))
                tw = min(slot_w - 6, 112)
                th = strip_h - 18
                resized = cv2.resize(best_thumb, (tw, th), interpolation=cv2.INTER_AREA)
                x0 = idx * slot_w + 3
                strip[16 : 16 + th, x0 : x0 + tw] = resized
                cv2.putText(
                    strip,
                    f"t-{max(0.0, now_t - best_t):.1f}s",
                    (x0 + 2, 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (180, 220, 255),
                    1,
                    cv2.LINE_AA,
                )

        return np.vstack([img, strip])
