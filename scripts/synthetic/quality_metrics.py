"""Exploratory FID (51+51) or corpus perplexity (256+256). No training."""
import argparse
import csv
import html
import io
import json
import math
from pathlib import Path
import random
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch


def fid(real_zip, synthetic, seed, feature_output=None):
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    torch.set_num_threads(4)
    model = FeatureExtractorInceptionV3("inception-v3-compat",["2048"],verbose=False).eval()
    rng = random.Random(seed)

    def activations(images):
        result=[]
        with torch.inference_mode():
            for img in images:
                prepared=img.convert("RGB").resize((384,384),Image.Resampling.BILINEAR)
                tensor=torch.from_numpy(np.asarray(prepared).copy()).permute(2,0,1)[None]
                result.append(model(tensor)[0][0].cpu().numpy())
        return np.asarray(result,dtype=np.float64)

    with ZipFile(real_zip) as archive:
        files=sorted(n for n in archive.namelist() if n.lower().endswith(".jpg"))
        real=activations(Image.open(io.BytesIO(archive.read(n))) for n in files)
    candidates=sorted(synthetic.glob("*.jpg"))
    chosen=rng.sample(candidates,len(files))
    generated=activations(Image.open(path) for path in chosen)
    if feature_output is not None:
        np.savez_compressed(feature_output, real=real, synthetic=generated)
    a=(real-real.mean(axis=0))/math.sqrt(len(real)-1)
    b=(generated-generated.mean(axis=0))/math.sqrt(len(generated)-1)
    # The nonzero eigenvalues of sqrt(Ca @ Cb) equal the singular values of A @ B.T.
    value=((real.mean(axis=0)-generated.mean(axis=0))**2).sum()+(a*a).sum()+(b*b).sum()
    value-=2*np.linalg.svd(a @ b.T,compute_uv=False).sum()
    return {"fid":float(value),"n_per_group":len(real),"extractor":"torch-fidelity inception-v3-compat 2048",
            "resize":"384x384 before model's own preprocessing","sample_seed":seed,
            "synthetic_ids":[p.stem for p in chosen],"scope":"exploratory against 51 real manual frames from three demos"}


def perplexity(real_csv, synth_csv, seed):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(4)
    checkpoint="openai-community/gpt2"
    tokenizer=AutoTokenizer.from_pretrained(checkpoint)
    tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(checkpoint).eval()
    device="mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)

    def evaluate(path):
        rows=list(csv.DictReader(path.open(encoding="utf-8-sig")))
        rng=random.Random(seed)
        picked=[]
        for label in ("negative","positive"):
            picked.extend(rng.sample([r for r in rows if r["sentiment"]==label],128))
        logloss=tokens=0
        with torch.inference_mode():
            for first in range(0,len(picked),8):
                review=[html.unescape(re.sub(r"<[^>]*>"," ",r["review"])).strip() for r in picked[first:first+8]]
                batch=tokenizer(review,padding=True,truncation=True,max_length=256,return_tensors="pt").to(device)
                labels=batch["input_ids"].masked_fill(batch["attention_mask"]==0,-100)
                usable=int((labels[:,1:]!=-100).sum().item())
                logloss+=float(model(**batch,labels=labels).loss.item())*usable
                tokens+=usable
        return {"perplexity":math.exp(logloss/tokens),"texts":len(picked),"tokens":tokens}
    return {"model":checkpoint,"max_tokens_per_review":256,"sample_seed":seed,"device":device,
            "real":evaluate(real_csv),"synthetic":evaluate(synth_csv)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("fid","ppl"))
    parser.add_argument("real",type=Path)
    parser.add_argument("synthetic",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--features",type=Path,help="Optional path for the Inception vectors")
    args=parser.parse_args()
    if args.mode=="fid":
        result=fid(args.real,args.synthetic,61303,args.features)
    else:
        result=perplexity(args.real,args.synthetic,61303)
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
