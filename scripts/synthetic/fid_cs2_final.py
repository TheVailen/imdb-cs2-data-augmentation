"""FID for the actual 3000-frame CS2 base and all 3000 copy-paste frames."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric
from importlib.metadata import version


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def extract(model, archive_path, members, target, batch_size):
    state_file = target.with_suffix('.state.json')
    signature = hashlib.sha256('\n'.join(members).encode()).hexdigest()
    start = 0
    if target.exists() and state_file.exists():
        state = json.loads(state_file.read_text())
        if state['members_sha256'] != signature:
            raise ValueError('Feature cache belongs to a different selection')
        start = state['completed']
        features = np.lib.format.open_memmap(target, mode='r+')
    else:
        features = np.lib.format.open_memmap(target, mode='w+', dtype=np.float32, shape=(len(members), 2048))
    beginning = time.perf_counter()
    with ZipFile(archive_path) as archive, torch.inference_mode():
        for first in range(start, len(members), batch_size):
            batch = []
            for member in members[first:first + batch_size]:
                with Image.open(io.BytesIO(archive.read(member))) as image:
                    batch.append(torch.from_numpy(np.array(image.convert('RGB'), copy=True)).permute(2, 0, 1))
            buckets = {}
            for index, tensor in enumerate(batch):
                buckets.setdefault(tuple(tensor.shape), []).append(index)
            values = np.empty((len(batch), 2048), dtype=np.float32)
            for indices in buckets.values():
                tensors = torch.stack([batch[index] for index in indices]).to(next(model.parameters()).device)
                values[indices] = model(tensors)[0].cpu().numpy()
            completed = first + len(batch)
            features[first:completed] = values
            features.flush()
            state_file.write_text(json.dumps({'members_sha256': signature, 'completed': completed}))
            if completed % 128 == 0 or completed == len(members):
                print(f'{target.stem}: {completed}/{len(members)}, {time.perf_counter() - beginning:.1f}s', flush=True)
    return torch.from_numpy(np.asarray(features))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real', type=Path, required=True)
    parser.add_argument('--synthetic', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.real) as archive:
        candidates = sorted(n for n in archive.namelist() if n.lower().endswith('.jpg') and '/images/' in n)
    assert len(candidates) == 4857
    real = sorted(random.Random(61313).sample(candidates, 3000))
    with ZipFile(args.synthetic) as archive:
        synthetic = sorted(n for n in archive.namelist() if n.startswith('cs2_copy_3000/images/') and n.endswith('.jpg'))
    assert len(synthetic) == 3000
    with (args.output / 'image_selection.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['set', 'archive_member'])
        writer.writerows(('real', n) for n in real)
        writer.writerows(('synthetic', n) for n in synthetic)
    model = FeatureExtractorInceptionV3('inception-v3-compat', ['2048'], verbose=False,
                                      feature_extractor_weights_path=str(args.weights) if args.weights else None).to(args.device).eval()
    weights_path = args.weights or Path(torch.hub.get_dir()) / 'checkpoints/weights-inception-2015-12-05-6726825d.pth'
    t0 = time.perf_counter()
    a = extract(model, args.real, real, args.output / 'real_features.npy', args.batch_size)
    b = extract(model, args.synthetic, synthetic, args.output / 'synthetic_features.npy', args.batch_size)
    print('Computing 2048-dimensional FID...', flush=True)
    sa, sb = fid_features_to_statistics(a), fid_features_to_statistics(b)
    metric = fid_statistics_to_metric(sa, sb, verbose=True)
    result = {
        'fid': metric['frechet_inception_distance'],
        'n_real': len(real), 'n_synthetic': len(synthetic),
        'real_selection_seed': 61313, 'real_archive_count': len(candidates),
        'extractor': 'torch-fidelity inception-v3-compat', 'feature_dimension': 2048,
        'preprocessing': 'RGB uint8, native image dimensions; extractor TensorFlow-compatible bilinear resize to 299x299; (x-128)/128',
        'device': args.device, 'batch_size': args.batch_size,
        'inputs': {args.real.name: digest(args.real), args.synthetic.name: digest(args.synthetic)},
        'extractor_weights_sha256': digest(weights_path),
        'selection_file': 'image_selection.csv',
        'versions': {n: version(n) for n in ['torch', 'torch-fidelity', 'numpy', 'Pillow']},
        'elapsed_seconds_this_invocation': time.perf_counter() - t0,
    }
    (args.output / 'fid_cs2_copy_3000.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
