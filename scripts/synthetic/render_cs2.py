"""Generate original, game-like training scenes and exact visible YOLO boxes.

Usage: python render_cs2.py OUTPUT_DIRECTORY [--count 4857] [--seed 61302]
Dependencies: NumPy and Pillow. Scene geometry is created from scratch.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 640, 384
SCENES = ("courtyard", "industrial", "alley", "interior")
CLASSES = ("Counter terrorist", "T")
MATERIALS = {
    "courtyard": ((190, 163, 123), (152, 135, 105), (125, 166, 192)),
    "industrial": ((132, 142, 145), (101, 105, 101), (144, 160, 171)),
    "alley": ((171, 134, 105), (127, 108, 89), (142, 178, 190)),
    "interior": ((139, 134, 120), (110, 102, 92), (88, 101, 109)),
}


def shade(color, factor):
    return tuple(max(0, min(255, round(channel * factor))) for channel in color)


def project(x, y, z, camera):
    distance, horizon, yaw, focal = camera
    return (int(W / 2 + focal * (x - yaw * z) / z),
            int(horizon + focal * (distance - y) / z))


def quad(draw, points, camera, color):
    draw.polygon([project(*p, camera) for p in points], fill=color)


def prop(draw, camera, x, z, width, depth, height, color, light, style):
    x0,x1,z0,z1=x-width/2,x+width/2,z,z+depth
    quad(draw, [(x0,height,z0),(x1,height,z0),(x1,height,z1),(x0,height,z1)],
         camera, shade(color,light*1.17))
    side=x1 if x<0 else x0
    quad(draw, [(side,0,z0),(side,0,z1),(side,height,z1),(side,height,z0)],
         camera, shade(color,light*.72))
    quad(draw, [(x0,0,z0),(x1,0,z0),(x1,height,z0),(x0,height,z0)],
         camera, shade(color,light*.94))
    if style!="pillar":
        for k in range(1,5):
            u=x0+k*width/5
            quad(draw, [(u,0,z0),(u+.013,0,z0),(u+.013,height,z0),(u,height,z0)],
                 camera, shade(color,light*.77))
        for y in (height*.12,height*.84):
            quad(draw, [(x0,y,z0),(x1,y,z0),(x1,y+.08,z0),(x0,y+.08,z0)],
                 camera, shade(color,light*1.24))
        if style=="metal":
            for y in (height*.38,height*.64):
                quad(draw,[(x0,y,z0),(x1,y,z0),(x1,y+.06,z0),(x0,y+.06,z0)],
                     camera, shade(color,light*.62))

def backdrop(seed, scene, light):
    rng = random.Random(seed)
    stone, ground, sky = MATERIALS[scene]
    camera = (rng.uniform(1.35, 1.70), rng.uniform(143, 211),
              rng.uniform(-0.12, 0.12), rng.uniform(396, 478))
    horizon = int(camera[1])
    img = Image.new("RGB", (W, H), shade(sky, min(1.2, light + .09)))
    paint = ImageDraw.Draw(img)
    paint.rectangle((0, horizon, W, H), fill=shade(ground, light * .9))

    # Paving with projected seams and alternating slab tones.
    for zi in range(37, 0, -1):
        z1, z2 = 1.5 + .74 * zi, 2.24 + .74 * zi
        for xi in range(-9, 9):
            x1 = xi * 1.1 + (zi % 2) * .55
            x2 = x1 + 1.085
            quad(paint, [(x1, 0, z1), (x2, 0, z1), (x2, 0, z2), (x1, 0, z2)],
                 camera, shade(ground, rng.uniform(.85, 1.12) * light))

    width = rng.uniform(3.25, 5.4)
    distant = rng.uniform(18, 27)
    wall_height = rng.uniform(3.8, 6.6)
    # The solid end wall contains a recessed doorway and optional upper openings.
    quad(paint, [(-width, 0, distant), (width, 0, distant),
                 (width, wall_height, distant), (-width, wall_height, distant)],
         camera, shade(stone, light * .88))
    door = rng.uniform(-width * .45, width * .45)
    dw = rng.uniform(.44, 1.05)
    quad(paint, [(door-dw, 0, distant), (door+dw, 0, distant),
                 (door+dw, 2.4, distant), (door-dw, 2.4, distant)],
         camera, shade((57, 53, 49), light))
    for side in ((-1,) if scene == "courtyard" else (-1, 1)):
        x = side * width
        for floor in range(11):
            y1 = floor * wall_height / 11
            y2 = (floor + 1) * wall_height / 11
            for j in range(14, 0, -1):
                z1 = max(1.9, 1.5 * j + .75 * (floor % 2))
                z2 = z1 + 1.46
                quad(paint, [(x, y1, z1), (x, y1, z2), (x, y2-.024, z2), (x, y2-.024, z1)],
                     camera, shade(stone, light * rng.uniform(.89, 1.13) * (1.09 if side == 1 else .78)))
        for z in (7.5, 11.5, 15.5, 19.5):
            if rng.random() < .28:
                continue
            sill = rng.uniform(2.0, 3.1)
            quad(paint, [(x, sill, z), (x, sill+1.02, z),
                         (x, sill+1.02, z+1.05), (x, sill, z+1.05)],
                 camera, shade((62, 60, 56), light))
            quad(paint, [(x, sill, z), (x, sill+.09, z),
                         (x, sill+.09, z+1.05), (x, sill, z+1.05)],
                 camera, shade(stone, light * .7))

    if scene == "interior":
        quad(paint, [(-width, 3.4, 1.0), (width, 3.4, 1.0),
                     (width, 3.4, distant), (-width, 3.4, distant)],
             camera, shade(stone, light * .72))
    if scene == "courtyard":
        # Stepped facades beyond the open side and a curved arch at the far end.
        for k in range(4):
            x0 = width + k*1.6
            z = 22 + rng.uniform(-1.5,3)
            top = rng.uniform(3,7)
            quad(paint, [(x0,0,z),(x0+1.7,0,z),(x0+1.7,top,z),(x0,top,z)],
                 camera,shade(stone,light*rng.uniform(.73,1)))
            for y in (1.5,3.1):
                quad(paint,[(x0+.5,y,z),(x0+1.14,y,z),(x0+1.14,y+.8,z),(x0+.5,y+.8,z)],
                     camera,shade((74,73,64),light))
    if scene in {"courtyard","alley"}:
        arch=[(door-dw,0,distant-.1),(door+dw,0,distant-.1)]
        arch += [(door+dw*math.cos(t),1.72+dw*math.sin(t),distant-.1)
                 for t in np.linspace(0,math.pi,14)]
        quad(paint,arch,camera,shade((47,42,40),light))
    if scene == "industrial":
        for y in (2.58,3.57):
            quad(paint,[(-width,y,distant-.1),(width,y,distant-.1),
                        (width,y+.13,distant-.1),(-width,y+.13,distant-.1)],
                 camera,shade((62,69,69),light))
    if scene == "interior":
        for z in (5.0,8.0,11.0,15.0):
            quad(paint,[(-.72,3.39,z),(.72,3.39,z),(.72,3.39,z+.35),(-.72,3.39,z+.35)],
                 camera,shade((229,221,198),light+.32))

    props=[]
    for side in (-1,1):
        for j in range(rng.randint(2,4)):
            z=rng.uniform(6,21)
            x=side*(width-rng.uniform(.23,.7))
            kind=rng.choice(("pillar","crate","metal")) if scene=="industrial" else rng.choice(("crate","pillar"))
            h=rng.uniform(1.95,4.4) if kind=="pillar" else rng.uniform(.6,1.45)
            color=stone if kind=="pillar" else rng.choice(((112,84,61),(131,108,83),(104,104,92),(94,106,106)))
            props.append((z,x,h,color,kind))
    for z,x,h,c,kind in sorted(props,reverse=True):
        prop(paint,camera,x,z,rng.uniform(.45,1.3),rng.uniform(.6,1.4),h,c,light,kind)
    if scene in {"courtyard","alley"}:
        # A shadow crosses the pavement while leaving the original render geometry intact.
        overlay=Image.new("RGBA",(W,H))
        d=ImageDraw.Draw(overlay)
        shadow_side=rng.choice((-1,1))
        d.polygon([project(*p,camera) for p in
                   [(shadow_side*width,0,2.0),(shadow_side*width,0,21.0),
                    (shadow_side*width*.38,0,21.0),(shadow_side*width*.69,0,2.0)]],
                  fill=(25,30,39,48))
        img=Image.alpha_composite(img.convert("RGBA"),overlay).convert("RGB")
        paint=ImageDraw.Draw(img)
    for _ in range(36):
        x, y = rng.randrange(W), rng.randrange(horizon, H)
        scale = max(2, int((y-horizon)*.03))
        paint.line((x, y, x+scale*2, y+1), fill=shade(ground, light*.72), width=1)
    return img, camera, width


def actor_layers(x, foot, size, facing, phase, pose, cls, seed, light):
    """Draw an articulated original character and a separate instance ID mask."""
    r = random.Random(seed)
    cloth = r.choice(((54, 66, 72), (69, 78, 86), (58, 67, 57), (78, 85, 87))) if cls == 0 else r.choice(
        ((137, 109, 79), (151, 128, 99), (103, 103, 89), (124, 95, 81)))
    vest = r.choice(((65, 63, 52), (82, 77, 56), (66, 70, 58))) if cls == 0 else r.choice(
        ((133, 119, 87), (111, 109, 79), (148, 128, 100)))
    pants = r.choice(((69, 69, 59), (51, 57, 57), (79, 76, 61)))
    boots = (52, 48, 43)
    skin = r.choice(((160, 124, 98), (189, 151, 122), (122, 92, 69)))
    height = size * (0.79 if pose == "crouch" else 1.0)
    lean = (.075 if pose == "run" else .025) * facing
    dx = math.sin(phase) * (.18 if pose == "run" else .085)
    yaw = r.uniform(.66, 1.02)
    parts = []

    def point(p):
        return (int(round(x + p[0] * height)), int(round(foot - p[1] * height)))

    def poly(points, color, value=1):
        parts.append(("polygon", [point(p) for p in points], shade(color, value*light)))

    def oval(cx, cy, rx, ry, color, value=1):
        parts.append(("ellipse", (point((cx-rx, cy+ry)), point((cx+rx, cy-ry))),
                      shade(color, value*light)))

    def limb(a, b, wa, wb, color, intensity):
        ax, ay = a
        bx, by = b
        d = math.hypot(bx-ax, by-ay)
        nx, ny = -(by-ay)/d, (bx-ax)/d
        poly([(ax+nx*wa, ay+ny*wa), (bx+nx*wb, by+ny*wb),
              (bx-nx*wb, by-ny*wb), (ax-nx*wa, ay-ny*wa)], color, intensity)
        poly([(ax, ay), (bx, by), (bx-nx*wb, by-ny*wb), (ax-nx*wa, ay-ny*wa)],
             color, intensity*.82)

    for i in (-1, 1):
        hip = (lean + i*.085*yaw, .48)
        knee = (i*(.09 + dx*.53) + (facing*.08 if pose == "crouch" else 0), .25)
        heel = (i*(.11 + dx), .055 + max(0, i*dx)*.24)
        limb(hip, knee, .082, .057, pants, .87 if i == -1 else 1.05)
        limb(knee, heel, .057, .042, pants, .91 if i == -1 else 1.06)
        oval(*knee, .046, .056, vest, .69)
        poly([(heel[0]-.05, heel[1]+.044), (heel[0]+.069, heel[1]+.027),
              (heel[0]+.082, heel[1]-.024), (heel[0]-.054, heel[1]-.028)], boots)

    for side in (-1, 1):
        shoulder = (lean+side*.145*yaw, .735)
        elbow = (lean+side*.19*yaw, .56 + side*dx*.28)
        hand = (elbow[0]+facing*.075, .61 + side*dx*.54)
        limb(shoulder, elbow, .055, .043, cloth, .89 if side == -1 else 1.08)
        limb(elbow, hand, .039, .028, skin if cls == 1 else cloth, .93 if side == -1 else 1.08)
        oval(*hand, .034, .037, boots, .97)

    poly([(lean-.15*yaw,.755),(lean-.12*yaw,.55),(lean-.096*yaw,.46),
          (lean+.093*yaw,.46),(lean+.135*yaw,.61),(lean+.15*yaw,.755),
          (lean+.071,.81),(lean-.083,.81)], cloth)
    poly([(lean-.116*yaw,.73),(lean+.119*yaw,.73),(lean+.107*yaw,.507),
          (lean-.106*yaw,.507)], vest, 1.05)
    poly([(lean-.11*yaw,.73),(lean-.056,.71),(lean-.049,.52),(lean-.105*yaw,.51)],
         vest, .75)
    for k in (-1,0,1):
        mid = lean + k*.065
        poly([(mid-.032,.625),(mid+.029,.62),(mid+.031,.543),(mid-.031,.543)],vest,.82)
        poly([(mid-.032,.625),(mid+.03,.625),(mid+.03,.604),(mid-.032,.604)],vest,1.15)
    limb((lean-.105,.497),(lean+.105,.497),.024,.022,boots,1)
    oval(lean, .807, .05, .054, skin, .82)
    oval(lean+facing*.014,.894,.073,.101,skin,.98)
    if cls == 0:
        oval(lean,.929,.084,.082,cloth,.95)
        poly([(lean-.084,.916),(lean+.088,.916),(lean+.087,.867),(lean-.066,.869)],
             boots,.82)
        poly([(lean-.067,.908),(lean+.078,.901),(lean+.077,.880),(lean-.062,.886)],
             (74,79,73),.94)
        poly([(lean-.059,.859),(lean+.060,.856),(lean+.045,.814),(lean-.046,.815)], cloth,.78)
    else:
        oval(lean,.937,.073,.074,vest,.72)
        poly([(lean-.066,.889),(lean+.077,.883),(lean+.061,.821),(lean-.052,.818)],cloth,.78)
        poly([(lean-.051,.911),(lean+.058,.912),(lean+.063,.896),(lean-.052,.895)],boots,.72)
    return parts


def apply_parts(drawing, parts, mask=False):
    for shape, coords, color in parts:
        getattr(drawing, shape)(coords, fill=255 if mask else color)


def render(seed, classes, index):
    rng = random.Random(seed)
    scene = rng.choice(SCENES)
    condition = rng.choices(("normal", "dim", "hard_light", "long_range", "partial"),
                            (57, 12, 9, 14, 8))[0]
    light = (rng.uniform(.54,.73) if condition == "dim" else
             rng.uniform(1.12,1.29) if condition == "hard_light" else rng.uniform(.83,1.09))
    img, camera, corridor = backdrop(seed + 3, scene, light)
    draw = ImageDraw.Draw(img)
    actors = []
    for actor_number, cls in enumerate(classes):
        for _ in range(30):
            z = rng.uniform(11, 23) if condition == "long_range" else rng.uniform(4.4, 16)
            x, y = project(rng.uniform(-.58* corridor, .58*corridor), 0, z, camera)
            size = camera[3] * rng.uniform(1.64, 1.94) / z
            if (20 < x < W-20 and y < H-9 and
                all(abs(x-other[1]) > .11 * (size+other[3]) + 10 for other in actors)):
                actors.append((z, x, y, size, cls, actor_number))
                break
        else:
            return None
    masks = []
    for z, x, y, size, cls, number in sorted(actors, reverse=True):
        shadow = shade(MATERIALS[scene][1], light*.65)
        draw.ellipse((x-size*.19, y-size*.054, x+size*.29, y+size*.052), fill=shadow)
        parts = actor_layers(x,y,size,rng.choice((-1,1)),rng.uniform(0, math.tau),
                             rng.choices(("idle","run","crouch"),(4,4,2))[0], cls, seed+number+21, light)
        apply_parts(draw, parts)
        mask = Image.new("L", (W,H))
        apply_parts(ImageDraw.Draw(mask), parts, True)
        for _, previous in masks:
            previous.paste(0, mask=mask)
        masks.append((cls, mask))
    if condition == "partial":
        _, x, y, size, _, _ = min(actors)
        center = int(x + rng.choice((-1,1))*size*.16)
        coords = (center-int(size*.12), int(y-size*.48), center+int(size*.17), min(H-1, int(y+11)))
        draw.rectangle(coords, fill=shade(MATERIALS[scene][0], light*.73))
        draw.line((coords[0], coords[1], coords[2], coords[1]), fill=shade(MATERIALS[scene][0], light*1.12), width=3)
        for _, mask in masks:
            ImageDraw.Draw(mask).rectangle(coords, fill=0)
    labels = []
    for cls, mask in masks:
        bounds = mask.getbbox()
        if bounds is None:
            return None
        x0,y0,x1,y1 = bounds
        if x1-x0 < 7 or y1-y0 < 15 or mask.histogram()[255] < 85:
            return None
        labels.append((cls, x0,y0,x1,y1))
    noise_rng = np.random.default_rng(seed)
    texture = noise_rng.normal(0, 2.8, (H,W,1))
    rgb = np.clip(np.asarray(img).astype(np.float32)+texture,0,255).astype(np.uint8)
    image = Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(rng.uniform(0,.42)))
    return image, labels, scene, condition


def create(output, count, seed):
    for directory in ("images", "labels"):
        (output/directory).mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    manifest = output/"manifest.jsonl"
    counts = Counter()
    boxes = Counter()
    seen = set()
    rejected = 0
    with manifest.open("w", encoding="utf-8") as stream:
        for index in range(count):
            n = rng.choices((1,2,3),(77,20,3))[0]
            classes = [index % 2] + [rng.randrange(2) for _ in range(n-1)]
            while True:
                case_seed = rng.getrandbits(60)
                result = render(case_seed, classes, index)
                if result is not None:
                    image, labels, scene, condition = result
                    signature = hashlib.sha256(image.tobytes()).hexdigest()
                    if signature not in seen:
                        break
                rejected += 1
            seen.add(signature)
            stem = f"CS2-SYN-{index+1:05d}"
            image.save(output/"images"/f"{stem}.jpg", quality=89)
            lines = []
            for cls, x0,y0,x1,y1 in labels:
                lines.append(f"{cls} {(x0+x1)/(2*W):.8f} {(y0+y1)/(2*H):.8f} {(x1-x0)/W:.8f} {(y1-y0)/H:.8f}")
                boxes[CLASSES[cls]] += 1
            (output/"labels"/f"{stem}.txt").write_text("\n".join(lines)+"\n")
            counts[f"{scene}/{condition}"] += 1
            stream.write(json.dumps({"id":stem, "seed":case_seed, "scene":scene,
                         "condition":condition, "source_group":f"procedural:{case_seed}",
                         "method":"procedural_render", "augmentation_of_real":False,
                         "boxes_xyxy":labels})+"\n")
            if (index+1) % 500 == 0:
                print(index+1, "accepted", flush=True)
    (output/"classes.txt").write_text("\n".join(CLASSES)+"\n")
    (output/"qa_generation.json").write_text(json.dumps({
        "accepted":count, "rejected_attempts":rejected, "augmentation_count":0,
        "class_counts":dict(boxes), "scenarios":dict(counts), "seed":seed,
        "native_image_size":[W,H]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=4857)
    parser.add_argument("--seed", type=int, default=61302)
    args = parser.parse_args()
    create(args.output, args.count, args.seed)
