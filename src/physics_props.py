"""
Pymunk 2D Rigid-Body Slapstick Prop, Couch-Slam & Rockstar Guitar/Mic-Drop Physics Engine.

Powered by `pymunk` (Chipmunk2D) at 120 Hz sub-stepping:
1. Context-aware 2x-supersampled cel-shaded 2D props:
   - EXPLORER_GUITAR (Jax's signature angular crimson electric guitar with polygon hull!)
   - GOLD_VINTAGE_MIC (Zoe's retro gold ribbon microphone for literal mic drops!)
   - ENERGY_CAN ('300MG' neon lime tallboy), SMARTPHONE (cracked -99% red chart),
     COFFEE_MUG (late-night ceramic mug), PIZZA_SLICE (3AM pepperoni slice)
2. Real 2D Studio & Concert Stage Collision Environments:
   - Studio: Bouncy plush couch cushions, left/right sofa bolsters, RØDE podcast mic boom,
     hardwood floor, foreground coffee table, AND 3 moving kinematic character head/shoulder colliders!
   - Concert Stage: Hardwood stage deck + left/right angled wedge stage monitors!
3. Two-Way Physical Slapstick Coupling:
   - Ballistic overhand THROWs bounce off the target friend's head collider, triggering an instant
     2.5D head-knockback recoil + comic 'BONK!' starburst & motion arcs!
   - Jax's FIST_SLAM smashes the couch cushion, launching resting couch props skyward with spin!
   - Climax GUITAR_DROP & MIC_DROP detach the instrument under gravity to bounce & spark across the stage!
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pymunk
from PIL import Image, ImageDraw

from .config import CAST

COLLTYPE_PROP = 1
COLLTYPE_SURFACE = 2
COLLTYPE_CHAR_BASE = 10  # 10=JAX, 11=MILO, 12=ZOE
CHAR_ORDER = ("JAX", "MILO", "ZOE")

CAT_SURFACE = 0b00001
CAT_PROP = 0b00010
CAT_CHAR = {"JAX": 0b00100, "MILO": 0b01000, "ZOE": 0b10000}
CAT_ALL_CHARS = 0b11100


def choose_contextual_props(candidate: Dict[str, Any]) -> Tuple[str, str]:
    """Select primary thrown prop and secondary resting couch prop matching the Short's topic!"""
    blob = f"{candidate.get('title', '')} {candidate.get('topic', '')} {candidate.get('genre', '')}".lower()
    if any(k in blob for k in ("energy", "drink", "coffee", "caffeine", "straw", "peasant")):
        return "ENERGY_CAN", "COFFEE_MUG"
    if any(k in blob for k in ("crypto", "bank", "rent", "math", "billionaire", "ai", "toaster", "tech", "app")):
        return "SMARTPHONE", "ENERGY_CAN"
    if any(k in blob for k in ("food", "dinner", "diet", "pizza", "biology", "sea", "fish")):
        return "PIZZA_SLICE", "COFFEE_MUG"
    return "ENERGY_CAN", "PIZZA_SLICE"


@lru_cache(maxsize=16)
def build_cel_prop_sprite(prop_kind: str) -> Tuple[Image.Image, List[Tuple[float, float]], float, float]:
    """
    Build a razor-sharp 2x-supersampled cel-shaded prop RGBA sprite + local Pymunk collision hull vertices,
    mass, and elasticity. Coordinates of hull vertices are centered around (0, 0).
    """
    SS = 2
    ink = (10, 10, 14, 255)
    sw = 4 * SS

    if prop_kind == "EXPLORER_GUITAR":
        W_p, H_p = 250, 136
        im = Image.new("RGBA", (W_p * SS, H_p * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        # Iconic angular Crimson Explorer body + mahogany neck & headstock matching jax_band.png!
        neck_pts = [(118 * SS, 58 * SS), (222 * SS, 26 * SS), (226 * SS, 40 * SS), (122 * SS, 74 * SS)]
        d.polygon(neck_pts, fill=(74, 45, 31, 255), outline=ink)
        for i in range(4):
            d.line([neck_pts[i], neck_pts[(i + 1) % 4]], fill=ink, width=sw)
        # Fret dots & fret lines
        for t_f in (0.2, 0.38, 0.56, 0.74, 0.88):
            fx = int((122 + (220 - 122) * t_f) * SS)
            fy = int((65 + (33 - 65) * t_f) * SS)
            d.ellipse([fx - 3 * SS, fy - 3 * SS, fx + 3 * SS, fy + 3 * SS], fill=(235, 232, 225, 255))
        # Angular Crimson Explorer headstock
        head_pts = [(218 * SS, 24 * SS), (246 * SS, 10 * SS), (242 * SS, 32 * SS), (222 * SS, 42 * SS)]
        d.polygon(head_pts, fill=(154, 32, 36, 255))
        for i in range(4):
            d.line([head_pts[i], head_pts[(i + 1) % 4]], fill=ink, width=sw)
        # Angular Crimson Explorer body
        body_pts = [
            (12 * SS, 78 * SS),
            (92 * SS, 42 * SS),
            (142 * SS, 56 * SS),
            (154 * SS, 82 * SS),
            (96 * SS, 94 * SS),
            (72 * SS, 128 * SS),
            (46 * SS, 92 * SS),
        ]
        d.polygon(body_pts, fill=(162, 34, 38, 255))
        # Matte black angular pickguard
        pg_pts = [(68 * SS, 58 * SS), (132 * SS, 62 * SS), (140 * SS, 80 * SS), (84 * SS, 92 * SS)]
        d.polygon(pg_pts, fill=(28, 29, 34, 255), outline=ink)
        for i in range(len(body_pts)):
            d.line([body_pts[i], body_pts[(i + 1) % len(body_pts)]], fill=ink, width=sw)
        # Chrome humbucker pickup & Tune-O-Matic bridge
        d.rounded_rectangle([94 * SS, 58 * SS, 116 * SS, 78 * SS], radius=4 * SS, fill=(195, 202, 212, 255), outline=ink, width=3 * SS)
        d.line([(62 * SS, 72 * SS), (72 * SS, 92 * SS)], fill=(215, 220, 228, 255), width=5 * SS)
        out = im.resize((W_p, H_p), Image.Resampling.LANCZOS)
        hull = [(-110, 10), (-30, -28), (112, -52), (114, -26), (26, 20), (-50, 56)]
        return out, hull, 3.6, 0.56

    if prop_kind == "GOLD_VINTAGE_MIC":
        W_p, H_p = 56, 108
        im = Image.new("RGBA", (W_p * SS, H_p * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        # Dark steel handle
        d.rounded_rectangle([20 * SS, 52 * SS, 36 * SS, 102 * SS], radius=6 * SS, fill=(48, 52, 60, 255), outline=ink, width=sw)
        # Brushed gold vintage Shure capsule matching zoe_band.png!
        d.rounded_rectangle([10 * SS, 8 * SS, 46 * SS, 58 * SS], radius=16 * SS, fill=(216, 168, 72, 255), outline=ink, width=sw)
        for gy in range(18, 50, 7):
            d.line([(15 * SS, gy * SS), (41 * SS, gy * SS)], fill=(58, 40, 16, 255), width=3 * SS)
        d.line([(28 * SS, 10 * SS), (28 * SS, 56 * SS)], fill=(250, 224, 138, 240), width=3 * SS)
        out = im.resize((W_p, H_p), Image.Resampling.LANCZOS)
        hull = [(-18, -46), (18, -46), (12, 48), (-12, 48)]
        return out, hull, 1.35, 0.66

    if prop_kind == "SMARTPHONE":
        W_p, H_p = 54, 92
        im = Image.new("RGBA", (W_p * SS, H_p * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([6 * SS, 6 * SS, 48 * SS, 86 * SS], radius=9 * SS, fill=(24, 26, 36, 255), outline=ink, width=sw)
        d.rounded_rectangle([11 * SS, 13 * SS, 43 * SS, 78 * SS], radius=5 * SS, fill=(14, 18, 28, 255))
        # Glowing red -99% crash chart + white crack lines!
        d.line([(14 * SS, 26 * SS), (23 * SS, 34 * SS), (30 * SS, 29 * SS), (40 * SS, 64 * SS)], fill=(255, 59, 92, 255), width=4 * SS)
        d.line([(13 * SS, 18 * SS), (32 * SS, 44 * SS), (42 * SS, 40 * SS)], fill=(220, 235, 255, 190), width=2 * SS)
        out = im.resize((W_p, H_p), Image.Resampling.LANCZOS)
        hull = [(-21, -40), (21, -40), (21, 40), (-21, 40)]
        return out, hull, 0.95, 0.65

    if prop_kind == "COFFEE_MUG":
        W_p, H_p = 76, 74
        im = Image.new("RGBA", (W_p * SS, H_p * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        # Mug handle
        d.arc([44 * SS, 20 * SS, 70 * SS, 56 * SS], start=-70, end=75, fill=(78, 126, 146, 255), width=8 * SS)
        d.arc([44 * SS, 20 * SS, 70 * SS, 56 * SS], start=-70, end=75, fill=ink, width=3 * SS)
        # Ceramic body matching foreground mug in studio_bg.png
        d.rounded_rectangle([10 * SS, 12 * SS, 56 * SS, 66 * SS], radius=10 * SS, fill=(72, 118, 138, 255), outline=ink, width=sw)
        d.ellipse([12 * SS, 10 * SS, 54 * SS, 24 * SS], fill=(52, 32, 20, 255), outline=ink, width=3 * SS)
        out = im.resize((W_p, H_p), Image.Resampling.LANCZOS)
        hull = [(-26, -28), (24, -28), (24, 28), (-26, 28)]
        return out, hull, 1.25, 0.56

    if prop_kind == "PIZZA_SLICE":
        W_p, H_p = 86, 82
        im = Image.new("RGBA", (W_p * SS, H_p * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        crust = [(10 * SS, 18 * SS), (74 * SS, 12 * SS), (76 * SS, 26 * SS), (12 * SS, 32 * SS)]
        cheese = [(14 * SS, 28 * SS), (72 * SS, 23 * SS), (44 * SS, 74 * SS)]
        d.polygon(cheese, fill=(246, 194, 68, 255))
        for px_c, py_c in [(34, 38), (52, 36), (43, 53)]:
            d.ellipse([(px_c - 7) * SS, (py_c - 7) * SS, (px_c + 7) * SS, (py_c + 7) * SS], fill=(192, 44, 48, 255), outline=ink, width=2 * SS)
        d.line([cheese[0], cheese[2], cheese[1]], fill=ink, width=sw)
        d.polygon(crust, fill=(204, 132, 58, 255))
        for i in range(4):
            d.line([crust[i], crust[(i + 1) % 4]], fill=ink, width=sw)
        out = im.resize((W_p, H_p), Image.Resampling.LANCZOS)
        hull = [(-32, -26), (32, -30), (2, 32)]
        return out, hull, 0.75, 0.45

    # Default: ENERGY_CAN ('300MG VOID FUEL' neon green/amber tallboy!)
    W_p, H_p = 52, 92
    im = Image.new("RGBA", (W_p * SS, H_p * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([8 * SS, 10 * SS, 44 * SS, 84 * SS], radius=8 * SS, fill=(24, 28, 34, 255), outline=ink, width=sw)
    # Neon green lightning stripe
    bolt = [(28 * SS, 22 * SS), (16 * SS, 48 * SS), (26 * SS, 48 * SS), (20 * SS, 72 * SS), (36 * SS, 42 * SS), (26 * SS, 42 * SS)]
    d.polygon(bolt, fill=(132, 255, 68, 255))
    # Silver aluminum top & bottom rims
    d.ellipse([9 * SS, 7 * SS, 43 * SS, 17 * SS], fill=(205, 212, 222, 255), outline=ink, width=3 * SS)
    d.arc([9 * SS, 74 * SS, 43 * SS, 86 * SS], start=0, end=180, fill=(190, 198, 210, 255), width=3 * SS)
    out = im.resize((W_p, H_p), Image.Resampling.LANCZOS)
    hull = [(-18, -38), (18, -38), (18, 38), (-18, 38)]
    return out, hull, 0.85, 0.78


def build_instrumentless_band_sprite(
    band_sprite: Image.Image,
    couch_sprite: Image.Image,
    spk: str,
) -> Image.Image:
    """
    Create a seamless instrument-free rockstar sprite for the exact moment JAX drops his guitar
    or ZOE drops her gold vintage microphone — keeping head, hair, face & jacket 100% pixel-identical!
    """
    w, h = band_sprite.size
    arr = np.array(band_sprite, dtype=np.uint8).copy()

    if spk == "ZOE":
        # In zoe_band.png, her raised right forearm + gold vintage mic occupy x < 0.335, y < 0.76
        x_cut = int(w * 0.335)
        y_cut = int(h * 0.76)
        arr[:y_cut, :x_cut, 3] = 0
        return Image.fromarray(arr, mode="RGBA")

    if spk == "JAX":
        # Keep Jax's exact head, hair, neck & upper denim vest chest (y < 0.55, 0.24 <= x <= 0.62),
        # remove protruding guitar neck/strumming arms, and draw a seamless cel-shaded dark hoodie torso waist!
        arr[:, : int(w * 0.24), 3] = 0
        arr[:, int(w * 0.62) :, 3] = 0

        base = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        bd = ImageDraw.Draw(base)
        ink = (12, 12, 16, 255)
        # Tapered dark charcoal hoodie + open denim vest panels connecting seamlessly behind y=0.42..0.84
        torso_pts = [
            (int(w * 0.255), int(h * 0.42)),
            (int(w * 0.615), int(h * 0.42)),
            (int(w * 0.595), int(h * 0.84)),
            (int(w * 0.275), int(h * 0.84)),
        ]
        bd.polygon(torso_pts, fill=(35, 33, 30, 255))
        # Center dark hoodie panel + denim vest vertical seams & ink outlines
        bd.polygon(
            [
                (int(w * 0.36), int(h * 0.42)),
                (int(w * 0.51), int(h * 0.42)),
                (int(w * 0.50), int(h * 0.84)),
                (int(w * 0.37), int(h * 0.84)),
            ],
            fill=(27, 26, 24, 255),
        )
        bd.line([torso_pts[0], torso_pts[3]], fill=ink, width=5)
        bd.line([torso_pts[1], torso_pts[2]], fill=ink, width=5)
        bd.line([(int(w * 0.36), int(h * 0.44)), (int(w * 0.37), int(h * 0.83))], fill=ink, width=3)
        bd.line([(int(w * 0.51), int(h * 0.44)), (int(w * 0.50), int(h * 0.83))], fill=ink, width=3)

        # Fade out lower guitar body region on band_sprite (y: 0.48 -> 0.56) over the solid waist
        fade_y0, fade_y1 = int(h * 0.48), int(h * 0.56)
        for y in range(fade_y0, h):
            mult = max(0.0, 1.0 - (y - fade_y0) / float(max(1, fade_y1 - fade_y0)))
            arr[y, :, 3] = (arr[y, :, 3].astype(np.float32) * mult).astype(np.uint8)

        base.alpha_composite(Image.fromarray(arr, mode="RGBA"), dest=(0, 0))
        # Gentle bottom bust fade (y: 0.76 -> 0.85) matching milo_band & zoe_band
        b_arr = np.array(base, dtype=np.float32)
        f0, f1 = int(h * 0.75), int(h * 0.85)
        for y in range(f0, h):
            b_arr[y, :, 3] *= max(0.0, 1.0 - (y - f0) / float(max(1, f1 - f0)))
        return Image.fromarray(b_arr.astype(np.uint8), mode="RGBA")

    return band_sprite


def plan_physics_cues(
    candidate: Dict[str, Any],
    placed_lines: List[Dict[str, Any]],
    sfx_events: List[Dict[str, Any]],
    seat_centers: Dict[str, Tuple[int, int]],
    total_dur: float,
    is_band_gig: bool = False,
) -> List[Dict[str, Any]]:
    """
    Choreograph hilarious, punchline-timed physical stunts for the episode:
    1. First honors explicit script `"action"` stage directions written on the joke line
       (`slam_couch`, `throw_at_jax|milo|zoe`, `guitar_drop`, `mic_drop`).
    2. Supplements automatically if needed so every Couch Short & Band Gig has punchy physical comedy!
    """
    primary_prop, secondary_prop = choose_contextual_props(candidate)
    cues: List[Dict[str, Any]] = []
    if not placed_lines:
        return cues

    has_explicit_slam = False
    has_explicit_throw = False
    has_explicit_drop = False

    for ln in placed_lines:
        act = str(ln.get("action") or "none").lower().strip()
        spk = str(ln.get("speaker") or "JAX").upper()
        actor = spk if spk in CAST else "JAX"
        t_base = round(min(float(ln["end"]) - 0.16, float(ln["start"]) + 0.42), 3)

        if act == "slam_couch" and not is_band_gig:
            cues.append({"type": "COUCH_SLAM", "actor": actor, "prop": secondary_prop, "time": max(0.4, t_base)})
            has_explicit_slam = True
        elif act.startswith("throw_at_"):
            tgt = act.replace("throw_at_", "").upper()
            if tgt in CAST and tgt != actor:
                cues.append(
                    {
                        "type": "THROW",
                        "actor": actor,
                        "target_char": tgt,
                        "target_x": seat_centers[tgt][0],
                        "target_y": seat_centers[tgt][1] - (95 if is_band_gig else 105),
                        "prop": primary_prop,
                        "time": max(0.45, t_base),
                    }
                )
                has_explicit_throw = True
        elif act == "guitar_drop" and is_band_gig:
            drop_t = max(1.5, min(total_dur - 1.5, float(ln["end"]) - 0.80))
            cues.append({"type": "GUITAR_DROP", "actor": "JAX", "prop": "EXPLORER_GUITAR", "time": round(drop_t, 3)})
            has_explicit_drop = True
        elif act == "mic_drop" and is_band_gig:
            drop_t = max(1.5, min(total_dur - 1.5, float(ln["end"]) - 0.80))
            cues.append({"type": "MIC_DROP", "actor": "ZOE", "prop": "GOLD_VINTAGE_MIC", "time": round(drop_t, 3)})
            has_explicit_drop = True

    if is_band_gig:
        if not has_explicit_throw:
            mid_line = placed_lines[min(len(placed_lines) - 1, len(placed_lines) // 2)]
            thrower = "JAX" if mid_line.get("speaker") != "ZOE" else "ZOE"
            target_char = "MILO" if thrower == "JAX" else "JAX"
            cues.append(
                {
                    "type": "THROW",
                    "actor": thrower,
                    "target_char": target_char,
                    "target_x": seat_centers[target_char][0],
                    "target_y": seat_centers[target_char][1] - 95,
                    "prop": primary_prop,
                    "time": round(float(mid_line["start"]) + 0.35, 3),
                }
            )

        if not has_explicit_drop:
            gig_style = candidate.get("gig_style") or "punk_garage"
            last_ln = placed_lines[-1]
            drop_t = max(1.5, min(total_dur - 1.55, float(last_ln["end"]) - 0.85))
            if gig_style == "rooftop_cypher":
                cues.append({"type": "MIC_DROP", "actor": "ZOE", "prop": "GOLD_VINTAGE_MIC", "time": round(drop_t, 3)})
            else:
                cues.append({"type": "GUITAR_DROP", "actor": "JAX", "prop": "EXPLORER_GUITAR", "time": round(drop_t, 3)})
        return sorted(cues, key=lambda c: c["time"])

    # Couch Banter automatic supplement when script didn't specify explicit stunts:
    slam_time = next((c["time"] for c in cues if c["type"] == "COUCH_SLAM"), -10.0)
    if not has_explicit_slam:
        jax_lines = [ln for ln in placed_lines if ln["speaker"] == "JAX"]
        if jax_lines:
            best_slam = max(
                jax_lines,
                key=lambda ln: (2.0 if ln.get("sfx") in {"boom", "sting"} else 0.0)
                + (1.5 if ln.get("emotion") in {"angry", "unhinged", "shocked"} else 0.0)
                + float(ln["index"]) * 0.1,
            )
            slam_time = round(min(float(best_slam["end"]) - 0.18, float(best_slam["start"]) + 0.55), 3)
            cues.append({"type": "COUCH_SLAM", "actor": "JAX", "prop": secondary_prop, "time": max(0.45, slam_time)})

    if not has_explicit_throw:
        throw_candidates = [
            ln
            for ln in placed_lines
            if ln["speaker"] in {"JAX", "ZOE"}
            and abs((float(ln["start"]) + 0.45) - slam_time) >= 2.1
        ]
        if throw_candidates:
            best_throw = max(
                throw_candidates,
                key=lambda ln: (1.8 if ln.get("emotion") in {"angry", "unhinged", "smug", "shocked"} else 0.5)
                + (1.0 if ln.get("interrupt") else 0.0),
            )
            actor = best_throw["speaker"]
            idx_ln = best_throw["index"]
            if idx_ln > 0 and placed_lines[idx_ln - 1]["speaker"] in CAST and placed_lines[idx_ln - 1]["speaker"] != actor:
                target_char = placed_lines[idx_ln - 1]["speaker"]
            else:
                target_char = "MILO" if actor == "JAX" else "JAX"
            cues.append(
                {
                    "type": "THROW",
                    "actor": actor,
                    "target_char": target_char,
                    "target_x": seat_centers[target_char][0],
                    "target_y": seat_centers[target_char][1] - 105,
                    "prop": primary_prop,
                    "time": round(float(best_throw["start"]) + 0.42, 3),
                }
            )

    return sorted(cues, key=lambda c: c["time"])


def simulate_pymunk_props(
    candidate: Dict[str, Any],
    physics_cues: List[Dict[str, Any]],
    cast_trajectories: Dict[str, List[Dict[str, Any]]],
    arm_tracks: Dict[str, List[Dict[str, Any]]],
    seat_centers: Dict[str, Tuple[int, int]],
    total_frames: int,
    fps: int,
    is_band_gig: bool = False,
) -> Dict[str, Any]:
    """
    Run deterministic 120 Hz Pymunk 2D rigid-body physics across the entire Short:
    - Builds real couch/armrest/boom-mic/table/floor or stage-deck/wedge-monitor static colliders
    - Updates kinematic character head/shoulder colliders every frame
    - Spawns resting couch props, executes COUCH_SLAM shockwaves, ballistic THROWs,
      GUITAR_DROPs & MIC_DROPs
    - Injects physical head-knockback impulses directly back into `cast_trajectories` on impact!
    """
    space = pymunk.Space()
    space.gravity = (0.0, 1820.0)
    space.damping = 0.985

    def add_seg(p0: Tuple[float, float], p1: Tuple[float, float], radius: float, elast: float, fric: float) -> None:
        seg = pymunk.Segment(space.static_body, p0, p1, radius)
        seg.elasticity = elast
        seg.friction = fric
        seg.collision_type = COLLTYPE_SURFACE
        seg.filter = pymunk.ShapeFilter(categories=CAT_SURFACE, mask=CAT_PROP)
        space.add(seg)

    if is_band_gig:
        # Stage deck floor + left & right angled concert wedge monitors + side amp walls
        add_seg((-80, 1445), (1160, 1445), 10.0, elast=0.62, fric=0.60)
        add_seg((-20, 1255), (190, 1445), 8.0, elast=0.72, fric=0.50)   # Left wedge monitor
        add_seg((890, 1445), (1100, 1255), 8.0, elast=0.72, fric=0.50)  # Right wedge monitor
        add_seg((-40, 200), (-40, 1600), 12.0, elast=0.70, fric=0.40)
        add_seg((1120, 200), (1120, 1600), 12.0, elast=0.70, fric=0.40)
    else:
        # Living room couch cushions (y=1232 sits right on the purple sofa seat below character busts!),
        # rounded bolsters, RØDE boom arm, hardwood floor & coffee table!
        add_seg((145, 1232), (935, 1232), 10.0, elast=0.74, fric=0.58)  # Plush bouncy sofa cushions
        add_seg((20, 1095), (150, 1232), 14.0, elast=0.80, fric=0.50)   # Left sofa bolster armrest
        add_seg((930, 1232), (1060, 1095), 14.0, elast=0.80, fric=0.50) # Right sofa bolster armrest
        add_seg((585, 1515), (1075, 1295), 9.0, elast=0.68, fric=0.45)  # RØDE podcast mic boom arm!
        add_seg((-80, 1585), (1160, 1585), 10.0, elast=0.54, fric=0.68) # Hardwood living room floor
        add_seg((190, 1745), (1060, 1745), 10.0, elast=0.58, fric=0.65) # Foreground coffee table
        add_seg((-35, 200), (-35, 1850), 12.0, elast=0.72, fric=0.40)
        add_seg((1115, 200), (1115, 1850), 12.0, elast=0.72, fric=0.40)

    # Kinematic character head colliders (only active against airborne thrown/bouncing props!)
    char_bodies: Dict[str, pymunk.Body] = {}
    for idx_c, spk in enumerate(CHAR_ORDER):
        kb = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        cx, cy = seat_centers[spk]
        kb.position = (cx, cy - 115.0)
        head_c = pymunk.Circle(kb, 62.0 if not is_band_gig else 48.0)
        head_c.elasticity = 0.76
        head_c.friction = 0.35
        head_c.collision_type = COLLTYPE_CHAR_BASE + idx_c
        head_c.filter = pymunk.ShapeFilter(categories=CAT_CHAR[spk], mask=CAT_PROP)
        space.add(kb, head_c)
        char_bodies[spk] = kb

    impact_fx_events: List[Dict[str, Any]] = []
    current_frame_ref = [0]
    last_char_hit_frame: Dict[str, int] = {k: -30 for k in CHAR_ORDER}
    last_surf_hit_frame: List[int] = [-20]

    # Register character head hit callbacks -> physical knockback + comic 'BONK!' starburst!
    for idx_c, spk in enumerate(CHAR_ORDER):
        def _make_char_hit_cb(target_spk: str):
            def _on_char_hit(arbiter: pymunk.Arbiter, _space: pymunk.Space, _data: Any) -> None:
                f_now = current_frame_ref[0]
                imp = arbiter.total_impulse.length
                if imp < 150.0:
                    return
                if f_now - last_char_hit_frame[target_spk] < 10:
                    return
                last_char_hit_frame[target_spk] = f_now

                pt = arbiter.contact_point_set.points[0].point_a if arbiter.contact_point_set.points else char_bodies[target_spk].position
                impact_fx_events.append(
                    {
                        "kind": "CHAR_BONK",
                        "target": target_spk,
                        "frame": f_now,
                        "x": float(pt.x),
                        "y": float(pt.y),
                        "strength": min(1.6, imp / 420.0),
                    }
                )
                # Inject real physical knockback recoil over next 14 frames into target character's 2.5D trajectory!
                dir_knock = 1.0 if float(pt.x) < seat_centers[target_spk][0] else -1.0
                mag = min(24.0, max(11.0, imp / 32.0))
                for df in range(14):
                    ff = f_now + df
                    if ff >= total_frames:
                        break
                    env_k = math.sin((df / 14.0) * math.pi) * ((1.0 - df / 14.0) ** 0.5)
                    p_dst = cast_trajectories[target_spk][ff]
                    p_dst["lean_x"] += dir_knock * mag * env_k
                    p_dst["tilt_deg"] = max(-15.0, min(15.0, p_dst["tilt_deg"] + dir_knock * (mag * 0.55) * env_k))
                    p_dst["nod_px"] += 8.0 * env_k
                    if df < 8 and not p_dst["is_speaking"]:
                        p_dst["viseme"] = "GASP"
                        p_dst["brow_mood"] = "shocked"

            return _on_char_hit

        space.on_collision(COLLTYPE_PROP, COLLTYPE_CHAR_BASE + idx_c, post_solve=_make_char_hit_cb(spk))

    def _on_surface_hit(arbiter: pymunk.Arbiter, _space: pymunk.Space, _data: Any) -> None:
        f_now = current_frame_ref[0]
        imp = arbiter.total_impulse.length
        if imp < 320.0 or (f_now - last_surf_hit_frame[0]) < 6:
            return
        last_surf_hit_frame[0] = f_now
        pt = arbiter.contact_point_set.points[0].point_a if arbiter.contact_point_set.points else (540.0, 1300.0)
        impact_fx_events.append(
            {
                "kind": "SURFACE_SPARK" if is_band_gig else "CUSHION_PUFF",
                "frame": f_now,
                "x": float(pt[0]),
                "y": float(pt[1]),
                "strength": min(1.5, imp / 550.0),
            }
        )

    space.on_collision(COLLTYPE_PROP, COLLTYPE_SURFACE, post_solve=_on_surface_hit)

    active_props: List[Dict[str, Any]] = []

    def spawn_prop(
        kind: str,
        pos_xy: Tuple[float, float],
        vel_xy: Tuple[float, float],
        ang_vel: float,
        frame_idx: int,
        thrower_ignore: Optional[str] = None,
        intended_target: Optional[str] = None,
        angle_rad: float = 0.0,
    ) -> Dict[str, Any]:
        sprite, hull, mass, elast = build_cel_prop_sprite(kind)
        moment = pymunk.moment_for_poly(mass, hull)
        body = pymunk.Body(mass, moment)
        body.position = pos_xy
        body.angle = angle_rad
        body.velocity = vel_xy
        body.angular_velocity = ang_vel

        shape = pymunk.Poly(body, hull)
        shape.elasticity = elast
        shape.friction = 0.56
        shape.collision_type = COLLTYPE_PROP
        if intended_target in CAT_CHAR:
            char_mask = CAT_CHAR[intended_target]
        elif thrower_ignore in CAT_CHAR:
            char_mask = CAT_ALL_CHARS & (~CAT_CHAR[thrower_ignore])
        else:
            char_mask = CAT_ALL_CHARS
        shape.filter = pymunk.ShapeFilter(categories=CAT_PROP, mask=CAT_SURFACE | CAT_PROP | char_mask)
        space.add(body, shape)

        rec = {"kind": kind, "body": body, "shape": shape, "frames": {}}
        active_props.append(rec)
        return rec

    # Place 1 clean lived-in resting prop low on the foreground sofa cushion gap (never overlapping collars/chests!)
    _, rest_prop_kind = choose_contextual_props(candidate)
    if not is_band_gig:
        spawn_prop(rest_prop_kind, (365.0, 1218.0), (0.0, 0.0), 0.0, frame_idx=0, angle_rad=0.06)

    # Index scheduled cues by exact trigger frame
    cues_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for cue in physics_cues:
        cf = max(1, min(total_frames - 2, int(round(cue["time"] * fps))))
        cues_by_frame.setdefault(cf, []).append(cue)

    substeps = 4
    sub_dt = (1.0 / float(fps)) / float(substeps)

    for f in range(total_frames):
        current_frame_ref[0] = f

        # Update kinematic character head colliders to follow live 2.5D lean!
        for spk in CHAR_ORDER:
            cx, cy = seat_centers[spk]
            lean_x = float(cast_trajectories[spk][f]["lean_x"])
            target_pos = (cx + lean_x, cy - (135.0 if is_band_gig else 115.0))
            prev_pos = char_bodies[spk].position
            char_bodies[spk].velocity = ((target_pos[0] - prev_pos.x) * fps, (target_pos[1] - prev_pos.y) * fps)
            char_bodies[spk].position = target_pos

        # Trigger scheduled stunts at this exact frame!
        for cue in cues_by_frame.get(f, []):
            ctype = cue["type"]
            actor = cue["actor"]
            arm_st = arm_tracks[actor][f]

            if ctype == "THROW":
                dir_x = 1.0 if cue["target_x"] >= seat_centers[actor][0] else -1.0
                wr = arm_st["wr_R"] if dir_x >= 0 else arm_st["wr_L"]
                sx, sy = float(wr[0]), float(wr[1] - 18.0)
                dx = float(cue["target_x"]) - sx
                dy = float(cue["target_y"]) - sy
                # Loft high parabolic arc (0.56s) when throwing across the middle friend so it clears their head!
                flight_t = 0.56 if abs(dx) > 440.0 else max(0.30, min(0.44, abs(dx) / 920.0))
                vx = (dx / flight_t) * 1.035
                # Ballistic arc equation compensating for gravity = 1820 px/s^2 & slight air damping!
                vy = ((dy - 0.5 * 1820.0 * (flight_t ** 2)) / flight_t) * 1.02
                rec = spawn_prop(
                    cue["prop"],
                    (sx, sy),
                    (vx, vy),
                    ang_vel=dir_x * 13.5,
                    frame_idx=f,
                    thrower_ignore=actor,
                    intended_target=cue.get("target_char"),
                )
                # Back-fill 7 windup frames in the thrower's hand so viewer sees them grab & cock back the prop!
                for wf in range(max(0, f - 7), f):
                    w_arm = arm_tracks[actor][wf]
                    w_wr = w_arm["wr_R"] if dir_x >= 0 else w_arm["wr_L"]
                    rec["frames"][wf] = (round(float(w_wr[0]), 2), round(float(w_wr[1] - 14.0), 2), -dir_x * 0.35, 0.0, 0.0)

            elif ctype == "COUCH_SLAM":
                wr = arm_st["wr_R"]
                impact_fx_events.append(
                    {
                        "kind": "SLAM_SHOCKWAVE",
                        "frame": f,
                        "x": float(wr[0]),
                        "y": float(seat_centers[actor][1] + 185.0),
                        "strength": 1.45,
                    }
                )
                # Launch every resting couch prop upward with hilarious tumbling impulse!
                for rec in active_props:
                    b = rec["body"]
                    dist_x = float(b.position.x) - float(wr[0])
                    away = 1.0 if dist_x >= 0 else -1.0
                    b.velocity = (away * (210.0 + abs(dist_x) * 0.35), -880.0)
                    b.angular_velocity = away * 15.0

            elif ctype == "GUITAR_DROP":
                cx, cy = seat_centers[actor]
                # Spawn Jax's Explorer Guitar right at its exact waist-strap angle (-28 deg) and let gravity take over!
                spawn_prop(
                    "EXPLORER_GUITAR",
                    (cx + 12.0, cy + 52.0),
                    (95.0, -140.0),
                    ang_vel=4.8,
                    frame_idx=f,
                    thrower_ignore=actor,
                    angle_rad=-0.46,
                )

            elif ctype == "MIC_DROP":
                wr = arm_st["wr_L"]
                spawn_prop(
                    "GOLD_VINTAGE_MIC",
                    (float(wr[0]) - 14.0, float(wr[1])),
                    (-45.0, 40.0),
                    ang_vel=-5.6,
                    frame_idx=f,
                    thrower_ignore=actor,
                    angle_rad=0.25,
                )

        for _ in range(substeps):
            space.step(sub_dt)

        # Record per-frame transform of every active prop in visible screen bounds
        for rec in active_props:
            b = rec["body"]
            if -220 <= b.position.x <= 1300 and -220 <= b.position.y <= 2050:
                rec["frames"][f] = (
                    round(float(b.position.x), 2),
                    round(float(b.position.y), 2),
                    round(float(b.angle), 4),
                    round(float(b.velocity.x), 1),
                    round(float(b.velocity.y), 1),
                )

    return {
        "props": active_props,
        "impact_fx": impact_fx_events,
    }


@lru_cache(maxsize=256)
def _get_rotated_prop_cached(prop_kind: str, deg_bucket: int) -> Image.Image:
    sprite, _, _, _ = build_cel_prop_sprite(prop_kind)
    return sprite.rotate(float(deg_bucket), resample=Image.Resampling.BILINEAR, expand=True)


@lru_cache(maxsize=256)
def _get_rotated_prop_premul_cached(prop_kind: str, deg_bucket: int) -> Tuple[int, int, Any]:
    from .character_animator import prepare_premul_overlay

    rot_sp = _get_rotated_prop_cached(prop_kind, deg_bucket)
    return rot_sp.width, rot_sp.height, prepare_premul_overlay(np.asarray(rot_sp, dtype=np.uint8))


def render_physics_props_onto_rgb_np(
    stage_rgb: np.ndarray,
    sim_data: Dict[str, Any],
    frame_idx: int,
    font_fx: Any,
) -> None:
    """
    Ultra-fast zero-PIL-copy Pymunk prop & impact renderer directly onto stage_rgb (~0.15 ms vs 10.8 ms!):
    Blends cached premultiplied prop sprites in OpenCV C++, only using a small local PIL patch during impact bursts!
    """
    from .character_animator import _blend_rgba_onto_rgb_inplace, blend_premul_overlay_inplace

    try:
        import cv2
    except Exception:
        cv2 = None

    for rec in sim_data.get("props", []):
        st = rec["frames"].get(frame_idx)
        if st is None:
            continue
        px, py, ang_rad, vx, vy = st
        speed = math.hypot(vx, vy)
        if speed > 420.0 and cv2 is not None:
            ux, uy = -vx / speed, -vy / speed
            nx_v, ny_v = -uy, ux
            trail_len = min(75.0, speed * 0.055)
            for off in (-14.0, 0.0, 14.0):
                x0 = int(round(px + nx_v * off + ux * 18.0))
                y0 = int(round(py + ny_v * off + uy * 18.0))
                x1 = int(round(x0 + ux * trail_len))
                y1 = int(round(y0 + uy * trail_len))
                cv2.line(stage_rgb, (x0, y0), (x1, y1), (255, 250, 230), 4 if off == 0 else 3, lineType=cv2.LINE_AA)

        deg_bucket = int(round(-math.degrees(ang_rad) / 3.0) * 3)
        rw, rh, premul = _get_rotated_prop_premul_cached(rec["kind"], deg_bucket)
        blend_premul_overlay_inplace(stage_rgb, premul, int(round(px - rw * 0.5)), int(round(py - rh * 0.5)))

    # Only allocate a compact local RGBA patch if a BONK! / shockwave / spark burst is actively firing on this frame!
    active_impacts = [ev for ev in sim_data.get("impact_fx", []) if 0 <= (frame_idx - ev["frame"]) <= 11]
    if active_impacts:
        dh, dw = stage_rgb.shape[:2]
        for ev in active_impacts:
            ex, ey = int(round(ev["x"])), int(round(ev["y"]))
            pad = 210
            bx0 = max(0, ex - pad)
            by0 = max(0, ey - pad)
            bx1 = min(dw, ex + pad)
            by1 = min(dh, ey + pad)
            if bx1 <= bx0 or by1 <= by0:
                continue
            patch = Image.new("RGBA", (bx1 - bx0, by1 - by0), (0, 0, 0, 0))
            shifted_ev = dict(ev)
            shifted_ev["x"] = ev["x"] - bx0
            shifted_ev["y"] = ev["y"] - by0
            render_physics_props_and_impacts(patch, {"props": [], "impact_fx": [shifted_ev]}, frame_idx, font_fx)
            _blend_rgba_onto_rgb_inplace(stage_rgb, np.asarray(patch, dtype=np.uint8), bx0, by0)


def render_physics_props_and_impacts(
    stage: Image.Image,
    sim_data: Dict[str, Any],
    frame_idx: int,
    font_fx: Any,
) -> None:
    """Render airborne/bouncing Pymunk cel-shaded props, motion speed trails, cushion shockwaves & BONK bursts!"""
    d = ImageDraw.Draw(stage, "RGBA")

    # 1. Draw active 2D rigid-body props + dynamic comic motion-blur speed trails when flying fast!
    for rec in sim_data.get("props", []):
        st = rec["frames"].get(frame_idx)
        if st is None:
            continue
        px, py, ang_rad, vx, vy = st
        speed = math.hypot(vx, vy)
        sprite, _, _, _ = build_cel_prop_sprite(rec["kind"])

        if speed > 420.0:
            # Crisp comic motion whoosh lines trailing behind fast-thrown props!
            ux, uy = -vx / speed, -vy / speed
            nx_v, ny_v = -uy, ux
            trail_len = min(75.0, speed * 0.055)
            for off in (-14.0, 0.0, 14.0):
                x0 = px + nx_v * off + ux * 18.0
                y0 = py + ny_v * off + uy * 18.0
                x1 = x0 + ux * trail_len
                y1 = y0 + uy * trail_len
                d.line([(x0, y0), (x1, y1)], fill=(255, 250, 230, 155), width=4 if off == 0 else 3)

        # Pillow rotates counter-clockwise in degrees while Pymunk angle is clockwise in screen-down Y
        deg_bucket = int(round(-math.degrees(ang_rad) / 3.0) * 3)
        rot_sp = _get_rotated_prop_cached(rec["kind"], deg_bucket)
        dest = (int(round(px - rot_sp.width * 0.5)), int(round(py - rot_sp.height * 0.5)))
        if stage.mode == "RGB":
            stage.paste(rot_sp, dest, rot_sp)
        else:
            stage.alpha_composite(rot_sp, dest=dest)

    # 2. Draw collision starbursts, BONK! comic callouts, couch-slam dust rings & stage sparks!
    for ev in sim_data.get("impact_fx", []):
        age = frame_idx - ev["frame"]
        if age < 0 or age > 11:
            continue
        prog = age / 11.0
        alpha = int(245 * (1.0 - prog))
        ex, ey = ev["x"], ev["y"]
        kind = ev["kind"]

        if kind == "CHAR_BONK":
            # Classic Adult-Swim / Scott Pilgrim comic 8-point impact starburst + 'BONK!' pop text!
            r_out = (34.0 + prog * 36.0) * ev["strength"]
            r_in = r_out * 0.45
            pts = []
            for i in range(16):
                ang = i * (math.pi / 8.0) + prog * 0.5
                rr = r_out if i % 2 == 0 else r_in
                pts.append((ex + math.cos(ang) * rr, ey + math.sin(ang) * rr))
            d.polygon(pts, fill=(255, 224, 72, alpha), outline=(12, 12, 16, alpha))
            if font_fx is not None and age <= 8:
                d.text(
                    (int(ex), int(ey - 44 - prog * 24)),
                    "BONK!",
                    font=font_fx,
                    fill=(255, 92, 112, alpha),
                    anchor="mm",
                    stroke_width=5,
                    stroke_fill=(10, 10, 14, alpha),
                )

        elif kind == "SLAM_SHOCKWAVE":
            # Couch fist-slam expanding shock ring + cushion dust puffs!
            rx = int(45 + prog * 135)
            ry = int(14 + prog * 32)
            d.ellipse([ex - rx, ey - ry, ex + rx, ey + ry], outline=(255, 196, 92, alpha), width=max(2, int(6 * (1.0 - prog))))
            for side_s in (-1, 1):
                px_d = ex + side_s * (30 + prog * 95)
                py_d = ey - prog * 42
                pr = int(18 * (1.0 - prog * 0.5))
                d.ellipse([px_d - pr, py_d - pr, px_d + pr, py_d + pr], fill=(215, 205, 195, int(alpha * 0.75)))

        else:
            # Stage spark ticks (guitar/mic hitting hardwood stage) or couch puff
            col = (255, 215, 85, alpha) if kind == "SURFACE_SPARK" else (225, 220, 215, int(alpha * 0.75))
            for k in range(6):
                ang = -math.pi * (0.12 + 0.76 * (k / 5.0))
                r0 = 10.0 + prog * 28.0
                r1 = r0 + 18.0 * (1.0 - prog * 0.4)
                d.line(
                    [(ex + math.cos(ang) * r0, ey + math.sin(ang) * r0), (ex + math.cos(ang) * r1, ey + math.sin(ang) * r1)],
                    fill=col,
                    width=4,
                )
