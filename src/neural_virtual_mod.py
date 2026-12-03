"""Zero-shot Neural Virtual Mod v2 & Tri-Mode Jarvis HUD (CHIMERA-HKRL v3.0).

Upgrades incorporating ChatGPT 6 Pro red-team review + live 4-game observations:
1. RANSAC affine camera ego-motion estimation (`estimateAffinePartial2D`), retaining
   `camera_velocity` (bg_vx, bg_vy) as a first-class feature instead of discarding it.
2. Dual-path self-supervised Causal Hero Lock:
   - Path A (fixed camera): action_dir <-> entity_velocity
   - Path B (player-centered scrolling camera): action_dir <-> (-camera_velocity)
3. Automatic Tri-Mode perception switcher (`TRACKING_MODE` / `SYMBOLIC_MODE` / `SCENE_MODE`):
   - Prevents noisy optical-flow arrows on turn-based / menu / particle-heavy frames.
4. 60-frame (3s @ 20FPS) Forensic frame ring buffer with unconfirmed hazard-candidate collection
   blame attribution on `SCENE_CUT` events.
5. Hardware-accelerated DCT 1/4 JPEG decoding (`IMREAD_REDUCED_COLOR_4`) keeping CPU P0
   well within the 130ms next-grid deadline.
"""
from __future__ import annotations

import io
import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:
    from .action_ledger import ActionLedger, direction_from_keys
    from .game_compiler.contracts import finite_number, positive_int
    from .game_compiler.safety_shield import contact_radius, first_contact_time
    from .game_lifecycle import GameLifecycle
except ImportError:  # direct src/ import in the Kaggle submission
    from action_ledger import ActionLedger, direction_from_keys
    from game_compiler.contracts import finite_number, positive_int
    from game_compiler.safety_shield import contact_radius, first_contact_time
    from game_lifecycle import GameLifecycle

_LOG = logging.getLogger(__name__)


@dataclass
class TrackedEntity:
    eid: int
    x: float          # normalized [0, 1]
    y: float          # normalized [0, 1]
    vx: float         # relative velocity (normalized units / sec)
    vy: float
    w: float
    h: float
    area: float
    bgr: tuple[int, int, int]
    age: int = 1
    missed: int = 0
    causal_score: float = 0.0
    is_hero: bool = False
    is_hazard_candidate: bool = False


@dataclass
class ForensicRecord:
    frame_idx: int
    elapsed_s: float
    hero_xy: tuple[float, float] | None
    entities: list[tuple[int, float, float, float, float, tuple[int, int, int]]]
    action_dir: tuple[float, float]
    camera_confidence: float = 0.0
    action_known: bool = False
    reused_picture: bool = False
    tracks_updated: bool = False


@dataclass
class StaticProposal:
    pid: int
    x: float          # normalized center [0, 1]
    y: float
    w: float
    h: float
    area: float
    contrast: float
    bgr: tuple[int, int, int]
    kind_hint: str = "salient_object"  # "ui_rect" | "salient_object"


@dataclass(frozen=True)
class ObservationFreshness:
    """Source time and measurement time are separate from pixel equality.

    A static picture at a new, stamped source frame is a new observation. It
    can establish a neutral control interval, but cannot manufacture a new
    optical-flow/track measurement. ``reused_picture`` remains tail telemetry.
    """

    source_advanced: bool
    decision_pixels_changed: bool
    tail_subframes_static: bool
    picture_source_frame: int | None
    observed_frame: int
    episode_epoch: int
    ledger_epoch: int
    track_measurement_frame: int | None = None
    picture_matches_observation: bool = True

    def is_current(self, frame: int, episode_epoch: int | None = None,
                   ledger_epoch: int | None = None) -> bool:
        return bool(
            self.source_advanced and self.picture_matches_observation
            and self.picture_source_frame == self.observed_frame == frame
            and (episode_epoch is None or self.episode_epoch == episode_epoch)
            and (ledger_epoch is None or self.ledger_epoch == ledger_epoch)
        )


@dataclass
class VirtualModState:
    frame_idx: int
    elapsed_s: float
    width: int
    height: int
    perception_mode: str    # "TRACKING" | "SYMBOLIC" | "SCENE"
    bg_vx: float            # camera velocity (first-class feature)
    bg_vy: float
    camera_causal_score: float
    entities: list[TrackedEntity]
    hero_id: int | None
    ttc_alerts: list[tuple[int, float, float, float]]  # (eid, ttc_s, ix, iy)
    motion_ratio: float
    scene_cut: bool
    death_suspected: bool
    respawn_suspected: bool
    camera_confidence: float
    hazard_candidates_count: int
    process_ms: float
    picture_frame: int | None = None
    reused_picture: bool = False
    static_proposals: list[StaticProposal] = field(default_factory=list)
    scene_hash: str = ""
    freshness: ObservationFreshness | None = None


def _jpeg_array(jpeg_bytes: bytes) -> np.ndarray:
    if not isinstance(jpeg_bytes, bytes) or not jpeg_bytes:
        raise ValueError("Empty or non-bytes image payload")
    if jpeg_bytes.startswith(b"\xff\xd8") and jpeg_bytes.rfind(b"\xff\xd9", 2) < 0:
        raise ValueError("JPEG is missing its end marker")
    return np.frombuffer(jpeg_bytes, dtype=np.uint8)


def decode_jpeg_bgr(jpeg_bytes: bytes, reduced: int = 1) -> np.ndarray:
    arr = _jpeg_array(jpeg_bytes)
    flag = cv2.IMREAD_COLOR
    if reduced == 4:
        flag = cv2.IMREAD_REDUCED_COLOR_4
    elif reduced == 2:
        flag = cv2.IMREAD_REDUCED_COLOR_2
    try:
        img = cv2.imdecode(arr, flag)
    except cv2.error:
        img = None
    if img is not None and img.size:
        return img
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as image:
            if reduced > 1:
                image.draft("RGB", tuple(max(1, side // reduced) for side in image.size))
            rgb = np.asarray(image.convert("RGB"))
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Image payload could not be decoded") from exc
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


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


def _color_dist(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1], c1[2] - c2[2])


class NeuralVirtualMod:
    """Game-agnostic real-time 20 FPS entity, camera-motion, and forensic extractor."""

    def __init__(
        self, proc_width: int = 240, max_entities: int = 32, capture_hud: bool = True,
        *, first_contact_ttc: bool = True,
    ) -> None:
        self.proc_width = min(256, max(160, int(proc_width)))
        self.max_entities = max_entities
        self.capture_hud = capture_hud
        self.first_contact_ttc = bool(first_contact_ttc)
        self.reset()

    def reset(self) -> None:
        self._clear_page_state()
        self._ledger = ActionLedger()
        self._last_ledger_epoch: tuple[int, int] | None = None

    def _clear_page_state(self) -> None:
        self._next_eid = 1
        self._tracks: dict[int, TrackedEntity] = {}
        self._prev_gray: np.ndarray | None = None  # last heavy (10 Hz) grayscale frame
        self._prev_heavy_frame: int | None = None
        self._prev_heavy_jpeg: bytes | None = None
        self._light_prev_gray: np.ndarray | None = None
        self._light_target_wh: tuple[int, int] | None = None
        self._prev_t: float | None = None          # timestamp of last heavy frame
        self._heavy_update_count: int = 0
        self._last_action_dir: tuple[float, float] = (0.0, 0.0)
        self._camera_causal_score: float = 0.0
        self._thumb_history: deque[tuple[float, np.ndarray]] = deque(maxlen=120)
        self._motion_history: deque[float] = deque(maxlen=15)
        self._forensic_ring: deque[ForensicRecord] = deque(maxlen=60)
        self._suspected_hazard_prototypes: list[tuple[tuple[int, int, int], float]] = []  # (bgr, area)
        self._last_small_bgr: np.ndarray | None = None
        self._last_full_jpeg: bytes | None = None
        self._last_picture_frame: int | None = None
        self._last_picture_jpeg: bytes | None = None
        self._picture_rejection_reasons: set[str] = set()
        self._last_track_measurement_frame: int | None = None
        self._last_state: VirtualModState | None = None
        self._last_scene_hist: np.ndarray | None = None
        self._last_static_proposals: list[StaticProposal] = []
        self._last_scene_hash: str = ""
        self._death_latched = False
        self._lifecycle = GameLifecycle(confirmation_frames=2)

    @property
    def ledger(self) -> ActionLedger:
        return self._ledger

    @property
    def last_small_bgr(self) -> np.ndarray | None:
        return self._last_small_bgr

    def current_picture_jpeg(self, frame: int) -> bytes | None:
        return self._last_picture_jpeg if self._last_picture_frame == frame else None

    def _reject_picture(self, frame: int, reason: str) -> None:
        if reason not in self._picture_rejection_reasons:
            self._picture_rejection_reasons.add(reason)
            _LOG.warning("Dropped source picture at frame %s (%s)", frame, reason)

    def recent_track_frames(self, min_frame: int) -> tuple[ForensicRecord, ...]:
        """Return exactly the source frames on which _update_tracks ran."""
        return tuple(row for row in self._forensic_ring
                     if row.frame_idx >= min_frame and row.tracks_updated)

    @staticmethod
    def _compute_scene_hash(gray: np.ndarray) -> str:
        """Fast 64-bit average perceptual hash (<0.05 ms on small grayscale)."""
        tiny = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
        bits = (tiny >= float(tiny.mean())).ravel()
        val = 0
        for bit in bits:
            val = (val << 1) | int(bool(bit))
        return f"{val:016x}"

    @staticmethod
    def _detect_static_proposals(gray: np.ndarray, bgr: np.ndarray, max_items: int = 16) -> list[StaticProposal]:
        """Fast (<1.5 ms) CPU detector for stationary salient objects & high-contrast UI rects."""
        h, w = gray.shape[:2]
        if h < 16 or w < 16:
            return []
        edges = cv2.Canny(gray, 55, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(w * h)
        scored: list[tuple[float, StaticProposal]] = []
        pid = 1
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area_px = float(bw * bh)
            area_norm = area_px / frame_area
            if area_norm < 0.0012 or area_norm > 0.45 or bw < 4 or bh < 4:
                continue
            patch_g = gray[y:y + bh, x:x + bw]
            contrast = float(patch_g.std())
            if contrast < 12.0:
                continue
            patch_bgr = bgr[y:y + bh, x:x + bw]
            mean_bgr = patch_bgr.mean(axis=(0, 1))
            fill_ratio = float(cv2.contourArea(cnt)) / max(area_px, 1.0)
            aspect = float(bw) / max(float(bh), 1.0)
            is_ui_rect = (fill_ratio >= 0.55 and area_norm >= 0.005 and (aspect >= 1.35 or area_norm >= 0.02))
            kind_hint = "ui_rect" if is_ui_rect else "salient_object"
            prop = StaticProposal(
                pid=pid,
                x=(x + bw * 0.5) / float(w),
                y=(y + bh * 0.5) / float(h),
                w=bw / float(w),
                h=bh / float(h),
                area=area_norm,
                contrast=contrast,
                bgr=(int(mean_bgr[0]), int(mean_bgr[1]), int(mean_bgr[2])),
                kind_hint=kind_hint,
            )
            pid += 1
            score = contrast * (1.25 if is_ui_rect else 1.0) * min(area_norm * 40.0, 2.0)
            scored.append((score, prop))
        scored.sort(key=lambda item: -item[0])
        return [item[1] for item in scored[:max_items]]

    def _estimate_ego_motion_ransac(
        self, prev_g: np.ndarray, curr_g: np.ndarray
    ) -> tuple[float, float, float]:
        """Return translation and a conservative affine-fit confidence [0, 1]."""
        pts = cv2.goodFeaturesToTrack(prev_g, maxCorners=120, qualityLevel=0.03, minDistance=8)
        if pts is None or len(pts) < 8:
            return 0.0, 0.0, 0.0
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_g, curr_g, pts, None, winSize=(15, 15), maxLevel=2
        )
        if nxt is None or status is None:
            return 0.0, 0.0, 0.0
        good_prev = pts[status.ravel() == 1].reshape(-1, 2)
        good_nxt = nxt[status.ravel() == 1].reshape(-1, 2)
        if len(good_prev) < 8:
            return 0.0, 0.0, 0.0
        M, inliers = cv2.estimateAffinePartial2D(
            good_prev, good_nxt, method=cv2.RANSAC,
            ransacReprojThreshold=2.5, maxIters=300, confidence=0.99
        )
        if M is None or inliers is None:
            return 0.0, 0.0, 0.0
        inlier_mask = inliers.ravel().astype(bool)
        inlier_ratio = float(inlier_mask.mean())
        predicted = cv2.transform(good_prev.reshape(-1, 1, 2), M).reshape(-1, 2)
        residual = np.linalg.norm(predicted - good_nxt, axis=1)
        reproj = float(np.median(residual[inlier_mask])) if np.any(inlier_mask) else float("inf")
        # Reject weak, unstable, or implausibly large transforms. Rotation/scale are
        # not represented in bg_vx/bg_vy, so those cases must not claim high confidence.
        scale = math.hypot(float(M[0, 0]), float(M[1, 0]))
        rotation = abs(math.atan2(float(M[1, 0]), float(M[0, 0])))
        dx, dy = float(M[0, 2]), float(M[1, 2])
        if not all(map(math.isfinite, (reproj, scale, rotation, dx, dy))):
            return 0.0, 0.0, 0.0
        if inlier_ratio < 0.35 or reproj > 1.8 or not (0.90 <= scale <= 1.10) or rotation > 0.12:
            return dx, dy, 0.0
        confidence = min(1.0, inlier_ratio) * math.exp(-reproj / 2.0)
        return dx, dy, float(confidence)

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
            diff = cv2.absdiff(curr_g, warped_prev)
            # Do not infer HUD identity from raw pixel stationarity: static scenery can
            # satisfy the same test. HUD masking belongs in a temporal, position-aware model.
        else:
            diff = cv2.absdiff(curr_g, prev_g)
        _, mask = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, kernel, iterations=1)

        motion_ratio = float(np.count_nonzero(mask)) / float(sw * sh)
        _, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

        detections = []
        min_area = max(6, int(sw * sh * 0.00012))
        max_area = int(sw * sh * 0.30)
        areas = stats[:, cv2.CC_STAT_AREA]
        eligible = np.flatnonzero((areas[1:] >= min_area) & (areas[1:] <= max_area)) + 1
        largest = eligible[np.argsort(-areas[eligible], kind="stable")[: self.max_entities]]
        for lbl in largest:
            x, y, w, h, area = stats[lbl]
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
        return detections, motion_ratio

    def _matches_hazard_candidate(self, bgr: tuple[int, int, int], area: float) -> bool:
        for pbgr, parea in self._suspected_hazard_prototypes:
            if _color_dist(bgr, pbgr) < 42.0 and 0.35 <= (area / max(parea, 1e-6)) <= 3.0:
                return True
        return False

    def _record_scene_cut_hazard_candidates(self, cut_time: float | None = None) -> None:
        """Collect nearby hazard candidates before a scene cut; this is not death attribution."""
        if len(self._forensic_ring) < 4:
            return
        # Select records by real elapsed time, not API decision count. The
        # forensic window is the 100-400ms immediately preceding the cut.
        cut_time = float(cut_time if cut_time is not None else (self._prev_t or 0.0))
        window = [
            rec for rec in self._forensic_ring
            if rec.action_known and not rec.reused_picture and 0.10 <= cut_time - rec.elapsed_s <= 0.40
        ]
        best_dist = 0.12
        suspect: tuple[tuple[int, int, int], float] | None = None
        for rec in window:
            if rec.hero_xy is None:
                continue
            hx, hy = rec.hero_xy
            for eid, ex, ey, ew, eh, ebgr in rec.entities:
                d = math.hypot(ex - hx, ey - hy)
                if 0.004 < d < best_dist:
                    best_dist = d
                    suspect = (ebgr, ew * eh)
        if suspect is not None:
            if not self._matches_hazard_candidate(suspect[0], suspect[1]):
                self._suspected_hazard_prototypes.append(suspect)
                if len(self._suspected_hazard_prototypes) > 8:
                    self._suspected_hazard_prototypes.pop(0)

    def _update_tracks(
        self,
        detections: list[tuple[float, float, float, float, float, tuple[int, int, int]]],
        dt: float,
        action_dir: tuple[float, float] | None,
    ) -> None:
        dt = max(dt, 0.025)
        unmatched_tracks = set(self._tracks.keys())
        unmatched_dets = list(range(len(detections)))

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
        ax, ay = action_dir or (0.0, 0.0)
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
            alpha = 0.45
            tr.vx = alpha * raw_vx + (1 - alpha) * tr.vx
            tr.vy = alpha * raw_vy + (1 - alpha) * tr.vy
            tr.x, tr.y, tr.w, tr.h, tr.area, tr.bgr = nx, ny, nw, nh, narea, nbgr
            tr.age += 1
            tr.missed = 0
            tr.is_hazard_candidate = self._matches_hazard_candidate(nbgr, narea)

            # Correlation is only a weak candidate feature. Exact action schedule is
            # supplied per source frame; require motion in the commanded direction,
            # penalize contradictory motion, and never label this score causal proof.
            speed = math.hypot(tr.vx, tr.vy)
            if has_act and speed > 0.018:
                cos_sim = (tr.vx * ax + tr.vy * ay) / (speed + 1e-6)
                evidence = max(-1.0, min(1.0, cos_sim))
                tr.causal_score = 0.92 * tr.causal_score + 0.08 * evidence
            elif action_dir is not None:
                tr.causal_score *= 0.97

        for tid in list(unmatched_tracks - matched_t):
            tr = self._tracks[tid]
            tr.missed += 1
            tr.x += tr.vx * dt * 0.4
            tr.y += tr.vy * dt * 0.4
            if tr.missed > 4:
                del self._tracks[tid]

        for di in unmatched_dets:
            if di in matched_d or len(self._tracks) >= self.max_entities:
                continue
            nx, ny, nw, nh, narea, nbgr = detections[di]
            eid = self._next_eid
            self._next_eid += 1
            self._tracks[eid] = TrackedEntity(
                eid=eid,
                x=nx,
                y=ny,
                vx=0.0,
                vy=0.0,
                w=nw,
                h=nh,
                area=narea,
                bgr=nbgr,
                is_hazard_candidate=self._matches_hazard_candidate(nbgr, narea),
            )

    def _classify_perception_mode(self, motion_ratio: float, stable_count: int) -> str:
        """Auto-switch between TRACKING / SYMBOLIC / SCENE modes per 6 Pro red-team spec."""
        self._motion_history.append(motion_ratio)
        if len(self._motion_history) < 3:
            return "SYMBOLIC"
        recent = list(self._motion_history)[-6:]
        low_motion_frac = sum(1 for m in recent if m < 0.0025) / len(recent)
        high_motion_frac = sum(1 for m in recent if m > 0.14) / len(recent)

        # Mostly static between turns or static menu/UI -> SYMBOLIC (turn-based / menu / puzzle)
        if low_motion_frac >= 0.65 and stable_count <= 2:
            return "SYMBOLIC"
        # Persistent chaotic global motion / particle storms -> SCENE
        if high_motion_frac >= 0.50:
            return "SCENE"
        # Clean coherent entity tracks -> TRACKING
        return "TRACKING" if stable_count >= 1 else "SYMBOLIC"

    def _compute_hero_and_ttc(
        self, viewport: tuple[int, int] = (1, 1),
    ) -> tuple[int | None, list[tuple[int, float, float, float]]]:
        hero_id = None
        best_score = 0.22
        for tr in self._tracks.values():
            tr.is_hero = False
            if tr.age >= 2 and tr.causal_score > best_score:
                best_score = tr.causal_score
                hero_id = tr.eid

        # Dual-path fallback: if camera moves opposite to player's keys, player is centered
        if hero_id is None and self._camera_causal_score > 0.30 and self._tracks:
            center_cand = min(
                self._tracks.values(),
                key=lambda tr: math.hypot(tr.x - 0.5, tr.y - 0.5),
            )
            if math.hypot(center_cand.x - 0.5, center_cand.y - 0.5) < 0.16:
                hero_id = center_cand.eid

        alerts: list[tuple[int, float, float, float]] = []
        if hero_id is not None and hero_id in self._tracks:
            hero = self._tracks[hero_id]
            hero.is_hero = True
            if not self.first_contact_ttc:
                hr = 0.5 * math.hypot(hero.w, hero.h)
                for tr in self._tracks.values():
                    if tr.eid == hero_id or tr.age < 2:
                        continue
                    rx, ry = tr.x - hero.x, tr.y - hero.y
                    rvx, rvy = tr.vx - hero.vx, tr.vy - hero.vy
                    rv2 = rvx * rvx + rvy * rvy
                    if rv2 < 1e-5:
                        continue
                    t_star = -(rx * rvx + ry * rvy) / rv2
                    if 0.0 <= t_star <= 0.60:
                        cx = rx + rvx * t_star
                        cy = ry + rvy * t_star
                        if math.hypot(cx, cy) < hr + 0.5 * math.hypot(tr.w, tr.h) + 0.018:
                            alerts.append((tr.eid, t_star, hero.x + hero.vx * t_star, hero.y + hero.vy * t_star))
                alerts.sort(key=lambda a: a[1])
                return hero_id, alerts[:5]
            tracks = [tr for tr in self._tracks.values() if tr.eid != hero_id and tr.age >= 2]
            if tracks:
                scale = np.asarray(viewport, dtype=np.float64)
                offsets = np.asarray([(tr.x - hero.x, tr.y - hero.y) for tr in tracks]) * scale
                velocities = np.asarray([(tr.vx - hero.vx, tr.vy - hero.vy) for tr in tracks]) * scale
                closing = (offsets[:, 0] * velocities[:, 0] + offsets[:, 1] * velocities[:, 1]) < -1e-3
                sizes = np.asarray([(tr.w, tr.h) for tr in tracks]) * scale
                radii = contact_radius(np.asarray((hero.w, hero.h)) * scale, sizes, 0.018 * min(viewport))
                for tr, is_closing, t_contact in zip(tracks, closing, first_contact_time(offsets, velocities, radii)):
                    if is_closing and 0.0 <= t_contact <= 0.65:
                        t = float(t_contact)
                        alerts.append((tr.eid, t, hero.x + hero.vx * t, hero.y + hero.vy * t))
                alerts.sort(key=lambda a: a[1])
                alerts = alerts[:8]
        return hero_id, alerts

    def update(self, obs: Any, ledger: ActionLedger | None = None) -> VirtualModState:
        t0 = time.perf_counter()
        active_ledger = self._ledger if ledger is None else ledger
        reloaded = False
        if ledger is None:
            ledger_meta = active_ledger.on_observation(obs)
            reloaded = bool(ledger_meta.get("reloaded"))

        epoch_key = (int(getattr(active_ledger, "episode_epoch", 0)), int(getattr(active_ledger, "epoch", 0)))
        epoch_changed = reloaded or (self._last_ledger_epoch is not None and epoch_key != self._last_ledger_epoch)
        if epoch_changed:
            self._clear_page_state()
        self._last_ledger_epoch = epoch_key

        raw_frame = finite_number(getattr(obs, "frame", 0))
        current_frame = int(raw_frame) if raw_frame is not None else (self._last_picture_frame or 0)
        info = obs.info or {}
        fps = finite_number(info.get("fps"))
        fps = fps if fps is not None and fps >= 1 else 20.0
        elapsed_s = finite_number(getattr(obs, "elapsed_s", None))
        if elapsed_s is None:
            elapsed_s = self._last_state.elapsed_s if self._last_state is not None else current_frame / fps
        recent = (getattr(obs, "frames", None) or [])[-4:]
        history = [] if epoch_changed else (getattr(obs, "history", None) or [])[-4:]
        if current_frame == 0 and not recent and obs.image:
            recent = [(0.0, obs.image)]
        previous_frame = self._last_picture_frame if self._last_picture_frame is not None else -1
        previous_decision_jpeg = self._last_picture_jpeg
        samples = {}
        recent_frames = set()
        for is_recent, window in ((False, history), (True, recent)):
            for source in window:
                if not isinstance(source, (tuple, list)) or len(source) != 2:
                    self._reject_picture(current_frame, "invalid source sample")
                    continue
                ts = finite_number(source[0])
                jpeg = source[1]
                if ts is None or not math.isfinite(ts * fps):
                    self._reject_picture(current_frame, "invalid source timestamp")
                    continue
                sample_frame = round(ts * fps)
                if (previous_frame < sample_frame <= current_frame
                        and (not epoch_changed or sample_frame == current_frame)):
                    if not isinstance(jpeg, bytes) or not jpeg:
                        self._reject_picture(sample_frame, "empty or non-bytes image payload")
                        continue
                    samples[sample_frame] = ts, jpeg
                    if is_recent:
                        recent_frames.add(sample_frame)
        frames = sorted(samples.items())
        post = active_ledger.post_input(current_frame)
        self._last_action_dir = direction_from_keys(post.keys) if post.keys_known else (0.0, 0.0)
        reused_picture = True

        bg_vx = bg_vy = 0.0
        motion_ratio = 0.0
        scene_cut = False
        death_suspected = False
        respawn_suspected = False
        camera_confidence = 0.0
        last_small = None
        full_w, full_h = positive_int(info.get("width"), 0), positive_int(info.get("height"), 0)
        # Lock a single exact light-frame resolution (fixes 1600x900 113x200 vs 112x200 bug!)
        if full_w > 0 and full_h > 0:
            light_w, light_h = (full_w + 7) // 8, (full_h + 7) // 8
            light_scale = min(1.0, 256 / max(light_w, light_h))
            self._light_target_wh = (max(16, round(light_w * light_scale)),
                                     max(16, round(light_h * light_scale)))

        # All four source frames receive ultra-fast 1/8 grayscale DCT decode (<1.5ms/frame)
        # normalized to `_light_target_wh` for 20Hz differencing, histogram checks, and forensic capture.
        # Expensive 1/4 color decode + RANSAC + connected components + tracking run on frames 2 & 4 (10 Hz).
        heavy_offsets = {len(frames) - 3, len(frames) - 1} if len(recent_frames) >= 4 else {len(frames) - 1}
        for frame_offset, (sample_frame_idx, (ts, jpeg)) in enumerate(frames):
            is_heavy = frame_offset in heavy_offsets
            try:
                if is_heavy:
                    small_bgr = decode_jpeg_bgr(jpeg, reduced=4)
                    gray_light = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
                else:
                    gray_light = cv2.imdecode(_jpeg_array(jpeg), cv2.IMREAD_REDUCED_GRAYSCALE_8)
                    if gray_light is None or not gray_light.size:
                        gray_light = cv2.cvtColor(decode_jpeg_bgr(jpeg, reduced=4), cv2.COLOR_BGR2GRAY)
                    small_bgr = None
            except (ValueError, cv2.error):
                self._reject_picture(sample_frame_idx, "image decode failed")
                continue

            if small_bgr is not None:
                last_small = small_bgr
                sh_raw, sw_raw = small_bgr.shape[:2]
                if full_w <= 0 or full_h <= 0:
                    full_w, full_h = sw_raw * 4, sh_raw * 4
                if self._light_target_wh is None:
                    self._light_target_wh = (min(256, max(16, (sw_raw + 1) // 2)),
                                             min(256, max(16, (sh_raw + 1) // 2)))
            else:
                sw_raw = sh_raw = 0
            if self._light_target_wh is None:
                self._light_target_wh = tuple(min(256, size) for size in gray_light.shape[::-1])
            if gray_light.shape[::-1] != self._light_target_wh:
                gray_light = cv2.resize(gray_light, self._light_target_wh, interpolation=cv2.INTER_AREA)

            reused_picture = jpeg == self._last_picture_jpeg
            tracks_updated = False
            self._last_picture_frame, self._last_picture_jpeg = sample_frame_idx, jpeg
            if self.capture_hud:
                self._last_full_jpeg = jpeg
            frame_input = active_ledger.pre_input(sample_frame_idx)
            frame_action_known = frame_input.keys_known
            frame_action_dir = direction_from_keys(frame_input.keys) if frame_action_known else (0.0, 0.0)

            light_motion_ratio = 0.0
            hist = cv2.calcHist([gray_light], [0], None, [32], [0, 256])
            cv2.normalize(hist, hist)
            hist_shift = 0.0
            if self._last_scene_hist is not None:
                hist_shift = float(cv2.compareHist(
                    self._last_scene_hist, hist, cv2.HISTCMP_BHATTACHARYYA
                ))
            self._last_scene_hist = hist

            if self._light_prev_gray is not None and self._light_prev_gray.shape == gray_light.shape:
                light_diff = cv2.absdiff(gray_light, self._light_prev_gray)
                _, light_mask = cv2.threshold(light_diff, 16, 255, cv2.THRESH_BINARY)
                light_motion_ratio = float(np.count_nonzero(light_mask)) / float(gray_light.size)
            self._light_prev_gray = gray_light

            # Scene transitions flush BOTH tracks AND heavy-frame baseline so optical flow never bridges a cut!
            frame_scene_cut = hist_shift > 0.62 and light_motion_ratio > 0.12
            if frame_scene_cut:
                scene_cut = True
                self._record_scene_cut_hazard_candidates(float(ts))
                self._tracks.clear()
                self._prev_gray = None
                self._prev_heavy_frame = None
                self._prev_heavy_jpeg = None
                self._last_track_measurement_frame = None
                self._camera_causal_score *= 0.5

            if is_heavy and small_bgr is not None:
                self._heavy_update_count += 1
                scale = min(1.0, self.proc_width / max(sw_raw, sh_raw))
                small = cv2.resize(
                    small_bgr, (max(1, round(sw_raw * scale)), max(1, round(sh_raw * scale))),
                    interpolation=cv2.INTER_AREA,
                ) if scale < 1 else small_bgr
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

                # Use interval action exposure across `(prev_heavy_frame .. sample_frame_idx]`
                # Unknown action windows MUST disable causal hero/camera scoring (never fall back to held!)
                if self._prev_heavy_frame is not None and sample_frame_idx > self._prev_heavy_frame:
                    exp_x, exp_y, known_r = active_ledger.interval_direction_exposure(
                        self._prev_heavy_frame, sample_frame_idx
                    )
                    if known_r == 1.0:
                        heavy_action_dir = (exp_x, exp_y)
                        heavy_action_known = True
                    else:
                        heavy_action_dir = (0.0, 0.0)
                        heavy_action_known = False
                else:
                    heavy_action_dir = frame_action_dir if frame_action_known else (0.0, 0.0)
                    heavy_action_known = frame_action_known

                if self._prev_gray is not None and self._prev_gray.shape == gray.shape and jpeg != self._prev_heavy_jpeg:
                    dt = max(0.025, float(ts) - float(self._prev_t or 0.0))
                    sx, sy, camera_confidence = self._estimate_ego_motion_ransac(
                        self._prev_gray, gray
                    )
                    if camera_confidence >= 0.25:
                        bg_vx = (sx / small.shape[1]) / dt
                        bg_vy = (sy / small.shape[0]) / dt
                    else:
                        bg_vx = bg_vy = 0.0

                    cam_speed = math.hypot(bg_vx, bg_vy)
                    if (heavy_action_known
                            and camera_confidence >= 0.25
                            and math.hypot(*heavy_action_dir) > 0.1
                            and cam_speed > 0.03):
                        cos_cam = (
                            (-bg_vx) * heavy_action_dir[0]
                            + (-bg_vy) * heavy_action_dir[1]
                        ) / (cam_speed + 1e-6)
                        self._camera_causal_score = (
                            0.85 * self._camera_causal_score + 0.15 * cos_cam
                        )
                    elif heavy_action_known:
                        self._camera_causal_score *= 0.99

                    dets, heavy_motion_ratio = self._detect_moving_blobs(
                        self._prev_gray, gray, small,
                        sx if camera_confidence >= 0.25 else 0.0,
                        sy if camera_confidence >= 0.25 else 0.0,
                    )
                    motion_ratio = max(motion_ratio, light_motion_ratio, heavy_motion_ratio)
                    if not frame_scene_cut:
                        self._update_tracks(dets, dt, heavy_action_dir if heavy_action_known else None)
                        # The last light subframe can be identical even though
                        # this heavy endpoint differs from the previous heavy
                        # endpoint. Record the measurement we actually made.
                        tracks_updated = True
                        self._last_track_measurement_frame = sample_frame_idx
                else:
                    motion_ratio = max(motion_ratio, light_motion_ratio)

                self._last_scene_hash = self._compute_scene_hash(gray)
                self._last_static_proposals = self._detect_static_proposals(gray, small, max_items=16)
                self._prev_gray = gray
                self._prev_t = float(ts)
                self._prev_heavy_frame = sample_frame_idx
                self._prev_heavy_jpeg = jpeg
            else:
                motion_ratio = max(motion_ratio, light_motion_ratio)

            # One compact record per actual source frame (20 Hz), even though tracking
            # updates at 10 Hz. Held positions between heavy frames are timestamped as
            # observations, not fabricated interpolated measurements.
            hero_candidates = [
                e for e in self._tracks.values()
                if e.age >= 2 and e.missed == 0 and e.causal_score > 0.22
            ]
            frame_hero = max(hero_candidates, key=lambda e: e.causal_score) if hero_candidates else None
            self._forensic_ring.append(ForensicRecord(
                frame_idx=sample_frame_idx,
                elapsed_s=float(ts),
                hero_xy=(frame_hero.x, frame_hero.y) if frame_hero else None,
                entities=[
                    (e.eid, e.x, e.y, e.w, e.h, e.bgr)
                    for e in self._tracks.values()
                    if e.missed == 0 and (frame_hero is None or e.eid != frame_hero.eid)
                ],
                action_dir=frame_action_dir,
                camera_confidence=camera_confidence,
                action_known=frame_action_known,
                reused_picture=reused_picture,
                tracks_updated=tracks_updated,
            ))
            while self._forensic_ring and float(ts) - self._forensic_ring[0].elapsed_s > 3.0:
                self._forensic_ring.popleft()

        if last_small is not None:
            self._last_small_bgr = last_small
            if self.capture_hud:
                thumb = cv2.resize(last_small, (120, 75), interpolation=cv2.INTER_AREA)
                self._thumb_history.append((elapsed_s, thumb))

        viewport = (full_w, full_h) if full_w > 0 and full_h > 0 else (1, 1)
        hero_id, alerts = self._compute_hero_and_ttc(viewport)
        stable_count = sum(1 for e in self._tracks.values() if e.age >= 2)
        source_advanced = self._last_picture_frame is not None and self._last_picture_frame > previous_frame
        if source_advanced:
            mode = self._classify_perception_mode(motion_ratio, stable_count)
            lifecycle_event = self._lifecycle.update(
                scene_cut=scene_cut,
                hero_visible=hero_id is not None,
                gameplay_evidence=(mode == "TRACKING" and stable_count >= 2),
            )
            death_suspected = lifecycle_event.death_suspected
            respawn_suspected = lifecycle_event.respawn_suspected
        else:
            mode = self._last_state.perception_mode if self._last_state is not None else "SYMBOLIC"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        state = VirtualModState(
            frame_idx=current_frame,
            elapsed_s=elapsed_s,
            width=full_w,
            height=full_h,
            perception_mode=mode,
            bg_vx=bg_vx,
            bg_vy=bg_vy,
            camera_causal_score=self._camera_causal_score,
            entities=sorted(
                self._tracks.values(),
                key=lambda e: (-int(e.is_hero), -e.age, -e.area),
            ),
            hero_id=hero_id,
            ttc_alerts=alerts,
            motion_ratio=motion_ratio,
            scene_cut=scene_cut,
            death_suspected=death_suspected,
            respawn_suspected=respawn_suspected,
            camera_confidence=camera_confidence,
            hazard_candidates_count=len(self._suspected_hazard_prototypes),
            process_ms=elapsed_ms,
            picture_frame=self._last_picture_frame,
            reused_picture=reused_picture,
            static_proposals=list(self._last_static_proposals),
            scene_hash=self._last_scene_hash,
            freshness=ObservationFreshness(
                source_advanced=source_advanced,
                decision_pixels_changed=source_advanced and self._last_picture_jpeg != previous_decision_jpeg,
                tail_subframes_static=source_advanced and reused_picture,
                picture_source_frame=self._last_picture_frame,
                observed_frame=current_frame,
                episode_epoch=epoch_key[0], ledger_epoch=epoch_key[1],
                track_measurement_frame=self._last_track_measurement_frame,
                picture_matches_observation=self._last_picture_frame == current_frame
                and self._last_picture_jpeg == getattr(obs, "image", None),
            ),
        )
        self._last_state = state
        return state

    def render_jarvis_hud(self, max_width: int = 800) -> np.ndarray | None:
        if self._last_state is None:
            return None
        img = None
        if self._last_full_jpeg is not None:
            try:
                img = decode_jpeg_bgr(self._last_full_jpeg, reduced=1)
            except ValueError:
                self._reject_picture(self._last_state.frame_idx, "HUD image decode failed")
        if img is None and self._last_small_bgr is not None:
            img = self._last_small_bgr.copy()
        if img is None:
            return None

        st = self._last_state
        h, w = img.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            img = cv2.resize(img, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]

        # Mode-adaptive grid overlay: finer 8x8 in SYMBOLIC (turn-based/UI), subtle 4x4 in TRACKING
        divs = 8 if st.perception_mode == "SYMBOLIC" else 4
        overlay = img.copy()
        for k in range(1, divs):
            gx = int(w * k / divs)
            gy = int(h * k / divs)
            cv2.line(overlay, (gx, 0), (gx, h), (95, 95, 95), 1)
            cv2.line(overlay, (0, gy), (w, gy), (95, 95, 95), 1)
        cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)

        # Only draw motion boxes & velocity vectors in TRACKING mode (keeps SYMBOLIC/SCENE crystal clean!)
        if st.perception_mode == "TRACKING":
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
                    rad = max(22, int(min(w, h) * 0.08))
                    cv2.circle(img, (cx, cy), rad, (0, 255, 120), 1, cv2.LINE_AA)
                elif tr.is_hazard_candidate:
                    color = (0, 40, 255)
                    label = f"HAZARD?#{tr.eid}"
                else:
                    color = (0, 210, 255)
                    label = f"#{tr.eid}"

                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2 if (tr.is_hero or tr.is_hazard_candidate) else 1)
                cv2.putText(img, label, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)

                speed = math.hypot(tr.vx, tr.vy)
                if tr.age >= 3 and 0.03 <= speed <= 1.2:
                    dvx = np.clip(tr.vx * 0.5, -0.16, 0.16)
                    dvy = np.clip(tr.vy * 0.5, -0.16, 0.16)
                    fx = int(np.clip((tr.x + dvx) * w, 0, w - 1))
                    fy = int(np.clip((tr.y + dvy) * h, 0, h - 1))
                    cv2.arrowedLine(
                        img,
                        (cx, cy),
                        (fx, fy),
                        (0, 140, 255) if not tr.is_hero else (0, 255, 180),
                        2,
                        tipLength=0.28,
                    )

            for eid, ttc_s, ix, iy in st.ttc_alerts:
                px, py = int(np.clip(ix * w, 8, w - 8)), int(np.clip(iy * h, 8, h - 8))
                cv2.drawMarker(img, (px, py), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
                cv2.putText(img, f"TTC {ttc_s:.2f}s!", (px + 8, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)

        # Header telemetry bar
        bar_h = 26
        hud_text = (
            f"[{st.perception_mode}] t={st.elapsed_s:4.1f}s | ent={len(st.entities):2d} | "
            f"hero={'#'+str(st.hero_id) if st.hero_id else 'none'} | "
            f"cam=({st.bg_vx:+.2f},{st.bg_vy:+.2f}) | mod={st.process_ms:.1f}ms"
        )
        cv2.rectangle(img, (0, 0), (w, bar_h), (15, 18, 24), -1)
        cv2.putText(img, hud_text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 245, 255), 1, cv2.LINE_AA)

        # Bottom logarithmic filmstrip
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
