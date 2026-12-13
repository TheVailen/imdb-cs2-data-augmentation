"""Plot t-SNE for joint real/synthetic samples with fixed inputs and seed."""
import argparse
import csv
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE

SEED = 61303


def texts(path):
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    rng = random.Random(SEED)
    return [r["review"] for label in ("negative", "positive")
            for r in rng.sample([r for r in rows if r["sentiment"] == label],128)]


def visualise(real_texts, synthetic_texts, cs2_vectors, output):
    left, right = texts(real_texts), texts(synthetic_texts)
    matrix = TfidfVectorizer(ngram_range=(1,2),min_df=2,stop_words="english").fit_transform(left+right)
    text_vectors = TruncatedSVD(n_components=40,random_state=SEED).fit_transform(matrix)
    with np.load(cs2_vectors) as cs2:
        image_vectors = PCA(n_components=40,random_state=SEED).fit_transform(
            np.concatenate([cs2["real"],cs2["synthetic"]]))
    plots = ((text_vectors,len(left),30,"IMDb: TF-IDF features","256 real + 256 synthetic reviews"),
             (image_vectors,len(image_vectors)//2,15,"CS2: Inception features","51 manual game frames + 51 synthetic scenes"))
    figure, axes = plt.subplots(1,2,figsize=(10,4.6),layout="constrained")
    for axis,(features,n,perplexity,title,count) in zip(axes,plots):
        coords = TSNE(n_components=2,perplexity=perplexity,init="pca",random_state=SEED).fit_transform(features)
        for points,label,color in ((coords[:n],"Real","#2677ab"),(coords[n:],"Synthetic","#bd5829")):
            axis.scatter(points[:,0],points[:,1],s=19,alpha=.72,label=label,c=color,linewidths=0)
        axis.set_title(title,loc="left",fontweight="bold",pad=14)
        axis.set_xlabel(count)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.legend(frameon=False,loc="best")
        for side in axis.spines.values():
            side.set_color("#d5d9df")
    figure.suptitle("Real and synthetic data in t-SNE",fontsize=15,fontweight="bold")
    figure.savefig(output,dpi=165)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("real_imdb","synthetic_imdb","cs2_vectors","output"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    visualise(args.real_imdb,args.synthetic_imdb,args.cs2_vectors,args.output)
