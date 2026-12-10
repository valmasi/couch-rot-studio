"""
2-Bone Inverse Kinematics (IK) Articulated Arm & Swappable Cel-Shaded Hand Layer Engine.

Gives Jax, Milo, and Zoe separate articulated Upper-Arm, Forearm, and Multi-Pose Cartoon Hand
layers color-matched to their exact outfits and sampled skin tones:
- Analytical 2-Bone Law-of-Cosines IK solver with natural gravity elbow hang
- Second-order damped spring wrist trajectories (zero robotic linear lerps!)
- 6 2x-supersampled cel-shaded cartoon hand poses:
    OPEN_GESTURE, POINT, FIST_SLAM, THROW_RELEASE, PALM_SHRUG, ROCK_HORNS
- Synchronized with Pymunk 2D physics events (overhand prop throws, couch fist-slams,
  guitar drops & mic drops) plus expressive conversational gestures!
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

# Outfit sleeve styling matched pixel-for-pixel to jax.png, milo.png, zoe.png, and band jackets
SLEEVE_STYLES: Dict[str, Dict[str, Any]] = {
    "JAX": {
        "fabric_rgb": (40, 37, 33),
        "shadow_rgb": (26, 24, 21),
        "cuff_rgb": (31, 29, 25),
        "stripe_rgb": None,
        "upper_w": 58,
        "fore_w": 48,
    },
    "MILO": {
        "fabric_rgb": (31, 44, 68),
        "shadow_rgb": (21, 30, 48),
        "cuff_rgb": (236, 240, 246),  # Crisp white button-down shirt cuff matching his collar!
        "stripe_rgb": None,
        "upper_w": 54,
        "fore_w": 44,
    },
    "ZOE": {
        "fabric_rgb": (30, 31, 36),
        "shadow_rgb": (19, 20, 24),
        "cuff_rgb": (25, 26, 30),
        "stripe_rgb": (176, 44, 60),  # Signature crimson track/biker jacket racing stripe!
        "upper_w": 52,
        "fore_w": 42,
    },
}

# Shoulder socket anchors tucked cleanly inside/behind each character's real illustrated shoulders
SHOULDER_SOCKETS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "JAX": {"L": (0.23, 0.77), "R": (0.77, 0.78)},
    "MILO": {"L": (0.24, 0.78), "R": (0.76, 0.78)},
    "ZOE": {"L": (0.24, 0.78), "R": (0.75, 0.77)},
    "JAX_BAND": {"L": (0.27, 0.44), "R": (0.62, 0.44)},
    "MILO_BAND": {"L": (0.26, 0.46), "R": (0.70, 0.46)},
    "ZOE_BAND": {"L": (0.37, 0.48), "R": (0.74, 0.48)},
}


def solve_2bone_ik(
    shoulder: Tuple[float, float],
    target: Tuple[float, float],
    len1: float,
    len2: float,
    bend_sign: float = 1.0,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    Analytical 2-bone Inverse Kinematics (Shoulder -> Elbow -> Wrist).
    bend_sign (+1 or -1) biases the elbow outward/downward like real human anatomy.
    """
    sx, sy = shoulder
    tx, ty = target
    dx = tx - sx
    dy = ty - sy
    dist = math.hypot(dx, dy)
    max_reach = (len1 + len2) * 0.985
    min_reach = abs(len1 - len2) + 8.0

    if dist < 1e-4:
        dx, dy, dist = 0.0, min_reach, min_reach
    if dist > max_reach:
        scale = max_reach / dist
        dx *= scale
        dy *= scale
        dist = max_reach
    elif dist < min_reach:
        scale = min_reach / dist
        dx *= scale
        dy *= scale
        dist = min_reach

    wx, wy = sx + dx, sy + dy
    cos_a = max(-1.0, min(1.0, (len1 * len1 + dist * dist - len2 * len2) / (2.0 * len1 * dist)))
    angle_a = math.acos(cos_a)
    base_ang = math.atan2(dy, dx)

    # Bias elbow downward (+y in screen space) / outward so elbows never invert awkwardly upward!
    cand1_ang = base_ang + angle_a
    cand2_ang = base_ang - angle_a
    e1 = (sx + math.cos(cand1_ang) * len1, sy + math.sin(cand1_ang) * len1)
    e2 = (sx + math.cos(cand2_ang) * len1, sy + math.sin(cand2_ang) * len1)

    # Prefer the elbow solution with higher Y (gravity hang) + outward X sign
    score1 = e1[1] * 1.2 + e1[0] * 0.35 * bend_sign
    score2 = e2[1] * 1.2 + e2[0] * 0.35 * bend_sign
    elbow = e1 if score1 >= score2 else e2
    return elbow, (wx, wy)


@lru_cache(maxsize=128)
def _build_supersampled_hand(
    pose_name: str,
    skin_rgb: Tuple[int, int, int],
    flip_x: bool = False,
) -> Image.Image:
    """
    Render a crisp 2x-supersampled cel-shaded cartoon hand sprite (downsampled via LANCZOS).
    Base orientation: forearm enters from LEFT (-X), fingers point RIGHT (+X).
    """
    SS = 2
    size = 116 * SS
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = 48 * SS, 58 * SS
    ink = (10, 10, 14, 255)
    sw = 4 * SS
    shade = (
        max(0, int(skin_rgb[0] * 0.84)),
        max(0, int(skin_rgb[1] * 0.82)),
        max(0, int(skin_rgb[2] * 0.82)),
        255,
    )
    skin = (*skin_rgb, 255)

    def pill(x0: float, y0: float, x1: float, y1: float, r: int = 8, fill=skin) -> None:
        lx, rx = min(x0, x1) * SS, max(x0, x1) * SS
        ty, by = min(y0, y1) * SS, max(y0, y1) * SS
        d.rounded_rectangle([lx, ty, rx, by], radius=r * SS, fill=fill, outline=ink, width=sw)

    if pose_name == "FIST_SLAM":
        # Chunky clenched cartoon punch/slam fist with knuckle contour & wrapped thumb
        d.rounded_rectangle([24 * SS, 36 * SS, 76 * SS, 82 * SS], radius=16 * SS, fill=skin, outline=ink, width=sw)
        # Curled finger divisions
        for fy in (48, 60, 71):
            d.line([(54 * SS, fy * SS), (73 * SS, fy * SS)], fill=ink, width=3 * SS)
        # Shaded palm underside
        d.arc([28 * SS, 52 * SS, 64 * SS, 78 * SS], start=20, end=155, fill=ink, width=3 * SS)
        # Wrapped thumb across top-front
        pill(34, 29, 68, 46, r=8)

    elif pose_name == "POINT":
        # Folded lower 3 fingers + crisp extended accusing/ackshually index finger!
        d.rounded_rectangle([22 * SS, 40 * SS, 64 * SS, 80 * SS], radius=14 * SS, fill=skin, outline=ink, width=sw)
        # Extended index finger
        pill(48, 38, 102, 53, r=7)
        # Curled middle, ring, pinky knuckles
        pill(46, 53, 72, 65, r=6, fill=shade)
        pill(44, 63, 68, 75, r=6, fill=shade)
        # Tucked thumb on top
        pill(34, 28, 62, 43, r=7)

    elif pose_name == "ROCK_HORNS":
        # Iconic rockstar 🤘 horns (extended index & pinky, folded middle/ring + thumb lock)
        d.rounded_rectangle([22 * SS, 38 * SS, 64 * SS, 82 * SS], radius=14 * SS, fill=skin, outline=ink, width=sw)
        pill(48, 34, 98, 48, r=7)   # Index horn
        pill(46, 68, 94, 82, r=7)   # Pinky horn
        pill(45, 48, 70, 60, r=6, fill=shade)
        pill(45, 58, 70, 70, r=6, fill=shade)
        pill(36, 44, 66, 62, r=7)   # Thumb locking middle fingers

    elif pose_name == "THROW_RELEASE":
        # Wide dynamic splayed open hand right after hurling a prop!
        for ang_deg, flen, fw in [(-34, 44, 12), (-12, 50, 13), (10, 48, 13), (30, 40, 11)]:
            rad = math.radians(ang_deg)
            fx1 = 50 + math.cos(rad) * flen
            fy1 = 58 + math.sin(rad) * flen
            # Draw angled finger capsule via polygon + end circle
            nx_v = -math.sin(rad) * (fw * 0.5)
            ny_v = math.cos(rad) * (fw * 0.5)
            bx, by = 46, 58
            pts = [
                ((bx + nx_v) * SS, (by + ny_v) * SS),
                ((fx1 + nx_v) * SS, (fy1 + ny_v) * SS),
                ((fx1 - nx_v) * SS, (fy1 - ny_v) * SS),
                ((bx - nx_v) * SS, (by - ny_v) * SS),
            ]
            d.polygon(pts, fill=skin, outline=ink)
            d.line([pts[0], pts[1]], fill=ink, width=sw)
            d.line([pts[2], pts[3]], fill=ink, width=sw)
            r_tip = int(fw * 0.5 * SS)
            d.ellipse([fx1 * SS - r_tip, fy1 * SS - r_tip, fx1 * SS + r_tip, fy1 * SS + r_tip], fill=skin, outline=ink, width=sw)
        d.ellipse([22 * SS, 36 * SS, 66 * SS, 80 * SS], fill=skin, outline=ink, width=sw)
        pill(30, 20, 56, 44, r=7)  # High open thumb

    elif pose_name == "PALM_SHRUG":
        # Upturned 'WTF / Why?!' expressive cartoon open palm
        d.ellipse([22 * SS, 40 * SS, 70 * SS, 80 * SS], fill=skin, outline=ink, width=sw)
        pill(52, 37, 94, 50, r=6)
        pill(54, 49, 98, 62, r=6)
        pill(50, 61, 90, 74, r=6)
        pill(30, 24, 58, 45, r=7)
        d.arc([34 * SS, 48 * SS, 60 * SS, 72 * SS], start=35, end=155, fill=shade, width=3 * SS)

    else:
        # OPEN_GESTURE: Natural relaxed conversational gesture hand
        d.rounded_rectangle([22 * SS, 39 * SS, 68 * SS, 79 * SS], radius=15 * SS, fill=skin, outline=ink, width=sw)
        pill(50, 39, 92, 52, r=6)
        pill(52, 51, 95, 64, r=6)
        pill(48, 63, 86, 76, r=6, fill=shade)
        pill(32, 26, 62, 43, r=7)

    out = img.resize((116, 116), Image.Resampling.LANCZOS)
    if flip_x:
        out = out.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return out


def _draw_thick_cel_limb_segment(
    canvas: Image.Image,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    w0: float,
    w1: float,
    fabric_rgb: Tuple[int, int, int],
    shadow_rgb: Tuple[int, int, int],
    cuff_rgb: Optional[Tuple[int, int, int]] = None,
    stripe_rgb: Optional[Tuple[int, int, int]] = None,
) -> None:
    """Draw an anti-aliased tapered cel-shaded jacket/hoodie/sweater sleeve segment with ink outlines."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    seg_len = math.hypot(dx, dy)
    if seg_len < 3.0:
        return

    ux, uy = dx / seg_len, dy / seg_len
    nx_v, ny_v = -uy, ux  # Perpendicular normal
    ink = (10, 10, 14, 255)
    d = ImageDraw.Draw(canvas, "RGBA")

    r0, r1 = w0 * 0.5, w1 * 0.5
    # Outer black ink silhouette (+4.5px stroke margin)
    pad_ink = 4.5
    ro0, ro1 = r0 + pad_ink, r1 + pad_ink
    outer_poly = [
        (x0 + nx_v * ro0, y0 + ny_v * ro0),
        (x1 + nx_v * ro1, y1 + ny_v * ro1),
        (x1 - nx_v * ro1, y1 - ny_v * ro1),
        (x0 - nx_v * ro0, y0 - ny_v * ro0),
    ]
    d.polygon(outer_poly, fill=ink)
    d.ellipse([x0 - ro0, y0 - ro0, x0 + ro0, y0 + ro0], fill=ink)
    d.ellipse([x1 - ro1, y1 - ro1, x1 + ro1, y1 + ro1], fill=ink)

    # Main fabric fill
    inner_poly = [
        (x0 + nx_v * r0, y0 + ny_v * r0),
        (x1 + nx_v * r1, y1 + ny_v * r1),
        (x1 - nx_v * r1, y1 - ny_v * r1),
        (x0 - nx_v * r0, y0 - ny_v * r0),
    ]
    d.polygon(inner_poly, fill=(*fabric_rgb, 255))
    d.ellipse([x0 - r0, y0 - r0, x0 + r0, y0 + r0], fill=(*fabric_rgb, 255))
    d.ellipse([x1 - r1, y1 - r1, x1 + r1, y1 + r1], fill=(*fabric_rgb, 255))

    # Underside cel-shadow band along lower edge of sleeve
    sh_poly = [
        (x0 - nx_v * (r0 * 0.25), y0 - ny_v * (r0 * 0.25)),
        (x1 - nx_v * (r1 * 0.25), y1 - ny_v * (r1 * 0.25)),
        (x1 - nx_v * r1, y1 - ny_v * r1),
        (x0 - nx_v * r0, y0 - ny_v * r0),
    ]
    d.polygon(sh_poly, fill=(*shadow_rgb, 190))

    # Optional athletic racing stripe (Zoe's crimson sleeve stripe!)
    if stripe_rgb is not None:
        st_poly = [
            (x0 + nx_v * (r0 * 0.45), y0 + ny_v * (r0 * 0.45)),
            (x1 + nx_v * (r1 * 0.45), y1 + ny_v * (r1 * 0.45)),
            (x1 + nx_v * (r1 * 0.82), y1 + ny_v * (r1 * 0.82)),
            (x0 + nx_v * (r0 * 0.82), y0 + ny_v * (r0 * 0.82)),
        ]
        d.polygon(st_poly, fill=(*stripe_rgb, 245))

    # Optional wrist cuff (Milo's crisp white shirt cuff or ribbed hoodie cuff)
    if cuff_rgb is not None and seg_len > 18.0:
        c_len = min(13.0, seg_len * 0.24)
        cx0, cy0 = x1 - ux * c_len, y1 - uy * c_len
        c_poly = [
            (cx0 + nx_v * r1, cy0 + ny_v * r1),
            (x1 + nx_v * r1, y1 + ny_v * r1),
            (x1 - nx_v * r1, y1 - ny_v * r1),
            (cx0 - nx_v * r1, cy0 - ny_v * r1),
        ]
        d.polygon(c_poly, fill=(*cuff_rgb, 255), outline=ink)


def simulate_character_arms(
    cast_trajectories: Dict[str, List[Dict[str, Any]]],
    placed_lines: List[Dict[str, Any]],
    seat_centers: Dict[str, Tuple[int, int]],
    physics_cues: List[Dict[str, Any]],
    total_frames: int,
    fps: int,
    is_band_gig: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Pre-simulate 30fps spring-damped 2-bone IK arm & hand choreography for JAX, MILO, and ZOE.
    Synchronizes hand poses & wrist trajectories with:
    - Overhand Pymunk prop throws (WINDUP -> RELEASE)
    - Jax's couch-cushion FIST SLAM (RAISE -> SLAM IMPACT)
    - Rockstar Guitar Drop / Mic Drop (RELEASE -> DOUBLE ROCK HORNS 🤘)
    - Expressive conversational pointing, palm shrugs, Milo glasses-push & Zoe temple-facepalm!
    """
    dt = 1.0 / float(fps)
    arm_tracks: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ("JAX", "MILO", "ZOE")}

    # Index physics cues by actor for exact frame-accurate windup & release!
    cues_by_actor: Dict[str, List[Dict[str, Any]]] = {"JAX": [], "MILO": [], "ZOE": []}
    for cue in physics_cues:
        actor = cue.get("actor")
        if actor in cues_by_actor:
            cues_by_actor[actor].append(cue)

    # Spring state per character for Left and Right wrists: [x, vx, y, vy]
    wrist_springs: Dict[str, Dict[str, List[float]]] = {}
    for spk in ("JAX", "MILO", "ZOE"):
        cx, cy = seat_centers[spk]
        wrist_springs[spk] = {
            "L": [cx - 95.0, 0.0, cy + 195.0, 0.0],
            "R": [cx + 95.0, 0.0, cy + 195.0, 0.0],
        }

    for f in range(total_frames):
        t_sec = f / float(fps)
        active_line: Optional[Dict[str, Any]] = None
        for ln in placed_lines:
            if ln["start"] <= t_sec <= ln["end"]:
                active_line = ln
                break

        active_spk = active_line["speaker"] if active_line else None
        active_emo = active_line.get("emotion", "neutral") if active_line else "neutral"

        for idx_c, spk in enumerate(("JAX", "MILO", "ZOE")):
            pose = cast_trajectories[spk][f]
            amp = float(pose["amp"])
            scale = float(pose["scale"])
            lean_x = float(pose["lean_x"])
            cx, cy = seat_centers[spk]

            # Compute world-space shoulder sockets tracking character lean & shrug!
            r_key = f"{spk}_BAND" if is_band_gig else spk
            sock = SHOULDER_SOCKETS[r_key]
            # Base sprite dimensions ~ (400 x 520 couch, 420 x 560 band)
            sp_w = (430.0 if is_band_gig else 396.0) * scale
            sp_h = (560.0 if is_band_gig else 520.0) * scale
            top_left_x = cx - sp_w * 0.5 + lean_x * 0.72
            top_left_y = cy - sp_h * 0.5 - float(pose["shrug"]) * 0.65

            sh_L = (top_left_x + sp_w * sock["L"][0], top_left_y + sp_h * sock["L"][1])
            sh_R = (top_left_x + sp_w * sock["R"][0], top_left_y + sp_h * sock["R"][1])

            # Check if an active physics stunt (THROW, COUCH_SLAM, GUITAR_DROP, MIC_DROP) is happening!
            # NOTE: Once GUITAR_DROP or MIC_DROP triggers (dt_cue >= 0), the instrument stays dropped for the rest of the song!
            active_stunt: Optional[Dict[str, Any]] = None
            stunt_dt = 0.0
            for cue in cues_by_actor[spk]:
                dt_cue = t_sec - cue["time"]
                if cue["type"] in {"GUITAR_DROP", "MIC_DROP"} and dt_cue >= 0.0:
                    active_stunt = cue
                    stunt_dt = dt_cue
                    break
                if -0.30 <= dt_cue <= 0.52:
                    active_stunt = cue
                    stunt_dt = dt_cue
                    break

            # Only display articulated arms when actively gesturing, reacting, slamming, throwing, or post-drop!
            # (Prevents stiff mannequin arms dangling over the couch when a listener is quietly relaxed!)
            show_L = False
            show_R = False
            instrument_dropped = False

            # Natural tucked lap coordinates so arms rise smoothly from lap into gestures
            rest_L = (sh_L[0] + 14.0, sh_L[1] + 95.0 * scale)
            rest_R = (sh_R[0] - 14.0, sh_R[1] + 95.0 * scale)
            tgt_L_x, tgt_L_y = rest_L
            tgt_R_x, tgt_R_y = rest_R
            hand_L = "OPEN_GESTURE"
            hand_R = "OPEN_GESTURE"
            k_spring, d_spring = 175.0, 18.0

            if active_stunt is not None:
                ctype = active_stunt["type"]
                if ctype == "THROW":
                    # Overhand wind-up (-0.28..0.0s) -> high-velocity snap throw toward target friend (0.0..0.45s)!
                    dir_x = 1.0 if active_stunt.get("target_x", 540.0) >= cx else -1.0
                    use_right = dir_x >= 0
                    k_spring, d_spring = 310.0, 19.0
                    if stunt_dt < 0.0:
                        # Wind back behind head/shoulder
                        wx = (sh_R[0] if use_right else sh_L[0]) - dir_x * 68.0
                        wy = (sh_R[1] if use_right else sh_L[1]) - 95.0
                        h_pose = "FIST_SLAM"
                    elif stunt_dt < 0.42:
                        # Snap forward & release!
                        wx = (sh_R[0] if use_right else sh_L[0]) + dir_x * 138.0
                        wy = (sh_R[1] if use_right else sh_L[1]) - 72.0
                        h_pose = "THROW_RELEASE"
                    else:
                        wx, wy = (rest_R if use_right else rest_L)
                        h_pose = "OPEN_GESTURE"

                    if use_right:
                        tgt_R_x, tgt_R_y, hand_R, show_R = wx, wy, h_pose, True
                    else:
                        tgt_L_x, tgt_L_y, hand_L, show_L = wx, wy, h_pose, True

                elif ctype == "COUCH_SLAM":
                    # Double-fist or heavy right-fist raise (-0.26..0.0s) -> SMASH onto couch cushion (0.0..0.38s)!
                    k_spring, d_spring = 340.0, 18.0
                    if stunt_dt < 0.0:
                        tgt_R_x, tgt_R_y = sh_R[0] + 35.0, sh_R[1] - 115.0
                        tgt_L_x, tgt_L_y = sh_L[0] - 25.0, sh_L[1] - 90.0
                        hand_R = hand_L = "FIST_SLAM"
                    elif stunt_dt < 0.40:
                        # Slam straight down onto the plush sofa cushion!
                        tgt_R_x, tgt_R_y = sh_R[0] + 42.0, cy + 178.0
                        tgt_L_x, tgt_L_y = sh_L[0] - 32.0, cy + 175.0
                        hand_R = hand_L = "FIST_SLAM"
                    show_L = show_R = True

                elif ctype == "GUITAR_DROP" and stunt_dt >= 0.0:
                    # Jax drops his Explorer guitar and throws DOUBLE ROCK HORNS 🤘 high into the stage lights!
                    instrument_dropped = True
                    show_L = show_R = True
                    k_spring, d_spring = 240.0, 16.0
                    pump = math.sin(t_sec * 12.0) * 18.0
                    tgt_L_x, tgt_L_y = sh_L[0] - 78.0, sh_L[1] - 135.0 + pump
                    tgt_R_x, tgt_R_y = sh_R[0] + 82.0, sh_R[1] - 140.0 - pump
                    hand_L = hand_R = "ROCK_HORNS"

                elif ctype == "MIC_DROP" and stunt_dt >= 0.0:
                    # Zoe extends her arm out to the side and drops the vintage gold mic with cold-blooded swagger!
                    instrument_dropped = True
                    show_L = True
                    k_spring, d_spring = 230.0, 18.0
                    if stunt_dt < 0.55:
                        tgt_L_x, tgt_L_y = sh_L[0] - 115.0, sh_L[1] - 18.0
                        hand_L = "THROW_RELEASE"
                    else:
                        tgt_L_x, tgt_L_y = sh_L[0] - 85.0, sh_L[1] - 120.0 + math.sin(t_sec * 10.0) * 14.0
                        hand_L = "ROCK_HORNS"

            elif not is_band_gig:
                # Rich Conversational Couch Acting Gestures (+ Explicit Script `action` Directions!)
                is_speaking = bool(pose["is_speaking"])
                line_act = str(active_line.get("action") or "none").lower() if (active_line and is_speaking) else "none"

                if line_act == "glasses_push":
                    tgt_R_x, tgt_R_y = cx + 18.0 + lean_x, cy - 72.0
                    hand_R, show_R = "POINT", True
                elif line_act == "facepalm":
                    tgt_L_x, tgt_L_y = cx - 38.0 + lean_x, cy - 58.0
                    hand_L, show_L = "OPEN_GESTURE", True
                elif line_act == "shrug":
                    tgt_R_x, tgt_R_y = sh_R[0] + 72.0, sh_R[1] - 42.0
                    tgt_L_x, tgt_L_y = sh_L[0] - 66.0, sh_L[1] - 38.0
                    hand_L = hand_R = "PALM_SHRUG"
                    show_L = show_R = True
                elif line_act == "point_accuse":
                    if spk == "ZOE":
                        tgt_L_x, tgt_L_y = sh_L[0] - 88.0, sh_L[1] - 28.0
                        hand_L, show_L = "POINT", True
                    else:
                        tgt_R_x, tgt_R_y = sh_R[0] + 88.0, sh_R[1] - 28.0
                        hand_R, show_R = "POINT", True
                elif is_speaking and amp > 0.07:
                    wave1 = math.sin(t_sec * 5.2 + idx_c) * 28.0 * (0.4 + amp * 0.8)
                    wave2 = math.cos(t_sec * 4.1 + idx_c) * 20.0 * amp
                    if spk == "JAX":
                        # Jax gestures big: accuses toward right (Milo/Zoe) or double-palm shrugs!
                        if active_emo in {"angry", "unhinged"}:
                            tgt_R_x, tgt_R_y = sh_R[0] + 84.0 + wave1, sh_R[1] - 34.0 + wave2
                            tgt_L_x, tgt_L_y = sh_L[0] - 48.0, sh_L[1] + 10.0 - abs(wave2)
                            hand_R = "POINT" if (f // 28) % 2 == 0 else "FIST_SLAM"
                            hand_L = "PALM_SHRUG"
                            show_L = show_R = True
                        elif active_emo == "shocked":
                            tgt_R_x, tgt_R_y = sh_R[0] + 74.0, sh_R[1] - 42.0 + wave2
                            tgt_L_x, tgt_L_y = sh_L[0] - 64.0, sh_L[1] - 38.0 - wave2
                            hand_R = hand_L = "PALM_SHRUG"
                            show_L = show_R = True
                        else:
                            tgt_R_x, tgt_R_y = sh_R[0] + 72.0 + wave1 * 0.7, sh_R[1] - 12.0 + wave2
                            hand_R = "POINT" if (f // 36) % 3 == 0 else "OPEN_GESTURE"
                            show_R = True

                    elif spk == "MILO":
                        # Milo: Right hand raises crisp 'Statistically...' index finger or adjusts glasses!
                        if (f // 45) % 3 == 1 and active_emo in {"deadpan", "smug"}:
                            tgt_R_x, tgt_R_y = cx + 18.0 + lean_x, cy - 72.0
                            hand_R = "POINT"
                        else:
                            tgt_R_x, tgt_R_y = sh_R[0] + 54.0 + wave1 * 0.35, sh_R[1] - 32.0 + wave2 * 0.4
                            hand_R = "POINT" if active_emo in {"deadpan", "smug"} else "OPEN_GESTURE"
                        show_R = True

                    elif spk == "ZOE":
                        # Zoe: Sassy left-hand gesture toward Jax/Milo
                        tgt_L_x, tgt_L_y = sh_L[0] - 76.0 + wave1 * 0.65, sh_L[1] - 16.0 + wave2
                        hand_L = "POINT" if active_emo in {"smug", "angry"} else ("PALM_SHRUG" if active_emo == "shocked" else "OPEN_GESTURE")
                        show_L = True
                else:
                    # Active Listener Hand Reactions!
                    if active_emo in {"unhinged", "shocked"} and active_spk == "JAX" and spk == "ZOE":
                        tgt_L_x, tgt_L_y = cx - 44.0 + lean_x, cy - 56.0
                        hand_L = "OPEN_GESTURE"
                        show_L = True
                    elif abs(lean_x) > 12.0 and active_emo in {"shocked", "unhinged"}:
                        tgt_R_x, tgt_R_y = sh_R[0] + 44.0, sh_R[1] - 18.0
                        hand_R = "PALM_SHRUG"
                        show_R = True

            # Step damped wrist springs
            for side, tx, ty in (("L", tgt_L_x, tgt_L_y), ("R", tgt_R_x, tgt_R_y)):
                ws = wrist_springs[spk][side]
                ax = k_spring * (tx - ws[0]) - d_spring * ws[1]
                ay = k_spring * (ty - ws[2]) - d_spring * ws[3]
                ws[1] += ax * dt
                ws[3] += ay * dt
                ws[0] += ws[1] * dt
                ws[2] += ws[3] * dt

            len1 = (88.0 if is_band_gig else 94.0) * scale
            len2 = (84.0 if is_band_gig else 90.0) * scale
            elb_L, wr_L = solve_2bone_ik(sh_L, (wrist_springs[spk]["L"][0], wrist_springs[spk]["L"][2]), len1, len2, bend_sign=-1.0)
            elb_R, wr_R = solve_2bone_ik(sh_R, (wrist_springs[spk]["R"][0], wrist_springs[spk]["R"][2]), len1, len2, bend_sign=1.0)

            arm_tracks[spk].append(
                {
                    "show_L": show_L,
                    "show_R": show_R,
                    "instrument_dropped": instrument_dropped,
                    "sh_L": sh_L,
                    "elb_L": elb_L,
                    "wr_L": wr_L,
                    "hand_L": hand_L,
                    "sh_R": sh_R,
                    "elb_R": elb_R,
                    "wr_R": wr_R,
                    "hand_R": hand_R,
                    "scale": scale,
                }
            )

    return arm_tracks


def render_character_arms_layer(
    stage: Image.Image,
    spk: str,
    arm_state: Dict[str, Any],
    skin_rgb: Tuple[int, int, int],
    is_speaking: bool,
    layer_pass: str = "full",
) -> None:
    """
    Composite articulated 2-bone IK arms in true 2.5D depth:
    - layer_pass == 'upper': Upper-Arm sleeves drawn BEHIND the character's torso shoulder!
    - layer_pass == 'fore':  Forearms + Bold Expressive Cartoon Hands drawn IN FRONT of chest!
    """
    if not arm_state["show_L"] and not arm_state["show_R"]:
        return

    style = SLEEVE_STYLES.get(spk, SLEEVE_STYLES["JAX"])
    sc = float(arm_state["scale"]) * (1.0 if is_speaking else 0.96)
    fab = style["fabric_rgb"]
    shad = style["shadow_rgb"]
    if not is_speaking:
        fab = tuple(int(c * 0.84) for c in fab)
        shad = tuple(int(c * 0.84) for c in shad)

    uw = style["upper_w"] * sc
    fw = style["fore_w"] * sc

    for side in ("L", "R"):
        if not arm_state[f"show_{side}"]:
            continue
        sh = arm_state[f"sh_{side}"]
        elb = arm_state[f"elb_{side}"]
        wr = arm_state[f"wr_{side}"]
        h_pose = arm_state[f"hand_{side}"]

        if layer_pass in {"full", "upper"}:
            # 1. Upper arm (Shoulder -> Elbow) tucked cleanly behind character shoulder!
            _draw_thick_cel_limb_segment(
                stage,
                sh,
                elb,
                uw,
                fw * 1.06,
                fabric_rgb=fab,
                shadow_rgb=shad,
                cuff_rgb=None,
                stripe_rgb=style["stripe_rgb"],
            )

        if layer_pass in {"full", "fore"}:
            # 2. Forearm (Elbow -> Wrist) swinging in front of torso
            _draw_thick_cel_limb_segment(
                stage,
                elb,
                wr,
                fw * 1.04,
                fw * 0.84,
                fabric_rgb=fab,
                shadow_rgb=shad,
                cuff_rgb=style["cuff_rgb"],
                stripe_rgb=style["stripe_rgb"],
            )

            # 3. Bold, Expressive Rotated Cel-Shaded Cartoon Hand (proportioned to match character head!)
            ang_rad = math.atan2(wr[1] - elb[1], wr[0] - elb[0])
            ang_deg = -math.degrees(ang_rad)
            flip_hand = math.cos(ang_rad) < -0.15
            hand_base = _build_supersampled_hand(h_pose, skin_rgb, flip_x=flip_hand)
            h_sz = max(32, int(round(126 * sc)))
            hand_scaled = hand_base.resize((h_sz, h_sz), Image.Resampling.BILINEAR)
            hand_rot = hand_scaled.rotate(ang_deg, resample=Image.Resampling.BILINEAR, expand=True)

            hx = int(round(wr[0] + math.cos(ang_rad) * (15.0 * sc) - hand_rot.width * 0.5))
            hy = int(round(wr[1] + math.sin(ang_rad) * (15.0 * sc) - hand_rot.height * 0.5))
            stage.alpha_composite(hand_rot, dest=(hx, hy))
