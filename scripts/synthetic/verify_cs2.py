"""Validate rendered images, manifest and YOLO boxes, then make a review gallery."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw


def verify(source, gallery):
    manifest = [json.loads(line) for line in (source/"manifest.jsonl").read_text().splitlines()]
    ids = [r["id"] for r in manifest]
    assert len(ids) == len(set(ids))
    assert {x.stem for x in (source/"images").glob("*.jpg")} == set(ids)
    assert {x.stem for x in (source/"labels").glob("*.txt")} == set(ids)
    count_by_class = Counter()
    scene_class = Counter()
    scenarios = set()
    augmentation_count = 0
    hashes = set()
    perceptual_hashes = Counter()
    area = []
    for row in manifest:
        path = source/"images"/f"{row['id']}.jpg"
        digest = hashlib.sha256(path.read_bytes()).digest()
        assert digest not in hashes, row["id"]
        hashes.add(digest)
        with Image.open(path) as image:
            assert image.mode == "RGB" and image.format == "JPEG"
            image.load()
            width,height=image.size
            pixels=np.asarray(image.convert("L").resize((9,8),Image.Resampling.LANCZOS))
            visual_signature=np.packbits((pixels[:,1:]>pixels[:,:-1]).ravel()).tobytes()
            perceptual_hashes[visual_signature] += 1
        current = (source/"labels"/f"{row['id']}.txt").read_text().splitlines()
        assert current and len(current)==len(row["boxes_xyxy"])
        augmentation_count += int(row["augmentation_of_real"])
        scenarios.add((row["scene"],row["condition"]))
        for line, (cid, x0, y0, x1, y1) in zip(current,row["boxes_xyxy"]):
            label, x,y,w,h = line.split()
            assert label in {"0","1"} and int(label)==cid
            x,y,w,h = map(float,(x,y,w,h))
            assert all(math.isfinite(v) for v in (x,y,w,h)) and w>0 and h>0
            expected = (x0,y0,x1,y1)
            converted = ((x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height)
            assert all(abs(a-b)<.0001 for a,b in zip(expected,converted))
            assert 0<=x0<x1<=width and 0<=y0<y1<=height
            count_by_class[label]+=1
            scene_class[(row['scene'],label)]+=1
            area.append(w*h*100)
    assert 4*augmentation_count <= len(manifest)
    assert all(scene_class[(scene,c)]>0 for scene,condition in scenarios for c in ("0","1"))
    selected=[]
    rng=random.Random(61302)
    for key in sorted(scenarios):
        selected.append(rng.choice([r for r in manifest if (r["scene"],r["condition"])==key]))
    board=Image.new("RGB",(4*320,math.ceil(len(selected)/4)*215),(23,25,29))
    caption=ImageDraw.Draw(board)
    for i,row in enumerate(selected):
        p=source/"images"/f"{row['id']}.jpg"
        with Image.open(p) as png:
            draw=ImageDraw.Draw(png)
            for cid,x0,y0,x1,y1 in row["boxes_xyxy"]:
                draw.rectangle((x0,y0,x1-1,y1-1),outline=("#42baff" if cid==0 else "#ff7359"),width=2)
            png.thumbnail((320,192))
            x,y=(i%4)*320,(i//4)*215
            board.paste(png,(x,y))
            caption.text((x+7,y+194),f"{row['id']}   {row['scene']} / {row['condition']}",fill="white")
    board.save(gallery,quality=93)
    result={
        "validated_image_label_pairs":len(manifest),"box_counts":dict(count_by_class),
        "bbox_area_frame_pct_quantiles":dict(zip(("p10","p50","p90"),np.quantile(area,[.1,.5,.9]).tolist())),
        "class_counts_by_environment":{f"{scene}/{name}":v for (scene,name),v in sorted(scene_class.items())},
        "augmentation_count":augmentation_count,"augmentation_pct":augmentation_count*100/len(manifest),
        "exact_image_duplicate_count":len(manifest)-len(hashes),
        "identical_dhash_excess_count":len(manifest)-len(perceptual_hashes),
        "identical_dhash_groups":sum(n>1 for n in perceptual_hashes.values()),
        "note":"dHash collisions highlight visual similarity; they do not establish duplicate images.",
    }
    (source/"qa_validation.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("gallery",type=Path)
    args=parser.parse_args()
    verify(args.source,args.gallery)
