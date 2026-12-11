"""Train the spatial evidence model and select a checkpoint by three-window coverage."""

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.legacy.dynamic_windows import CrackEvidence, FIXED, SHIFTED, evidence_mass, select_windows, window_scores
from src.core.experiment import configure_training, save_checkpoint, write_json

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed/TACK_Tunnel_B/full_frames'


def persist(writer, path, value):
    for attempt in range(5):
        try:
            writer(path, value)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.2 * (attempt + 1))


def dataset(records):
    for record in records:
        with Image.open(DATA / record['image']) as image, Image.open(DATA / record['mask']) as mask:
            frame = torch.from_numpy(np.array(image.convert('RGB'))).permute(2, 0, 1)
            count = torch.from_numpy((np.array(mask) == 40).reshape(384, 4, 512, 4).sum((1, 3)).astype('uint8'))
        yield frame, count


def candidate_loss(mass, count, coordinates, epoch, direct=False):
    # A small occupancy term rewards diffuse, thin evidence alongside pixel mass.
    utility = count + (count > 0).float()
    remaining = torch.ones_like(count)
    losses = []
    for step in range(3):
        target = window_scores(utility * remaining, coordinates).clamp_min(0)
        if float(target.sum()) == 0:
            break
        scores = window_scores(mass * remaining, coordinates).clamp_min(0)
        if direct:
            relative = target / target.max()
            logits = (scores / scores.detach().mean().clamp_min(1e-6)).log1p() * 4
            losses.append((logits.softmax(0) * (1 - relative)).sum())
        else:
            distribution = target.sqrt() / target.sqrt().sum()
            losses.append(-(distribution * F.log_softmax(scores.log1p() * 2, dim=0)).sum())
        index = (scores.detach() if (epoch + step) % 2 else target).argmax()
        x, y = (coordinates[index] // 4).tolist()
        remaining = remaining.clone()
        remaining[y:y+128, x:x+128] = 0
    return sum(losses) / max(1, len(losses))


@torch.no_grad()
def evaluate(model, samples, coordinates):
    ratios = []
    covered = total = 0
    for frame, count in samples:
        if not int(count.sum()):
            continue
        with torch.autocast('cuda', dtype=torch.bfloat16):
            mass = evidence_mass(model(frame[None].cuda()))[0]
        boxes = select_windows(mass, coordinates, 3)
        hit = sum(int(count[y//4:y//4+128, x//4:x//4+128].sum()) for x, y in (FIXED[i] for i in boxes))
        pixels = int(count.sum())
        covered += hit
        total += pixels
        ratios.append(hit / pixels)
    return {'coverage': covered / total, 'macro': float(np.mean(ratios)),
            'worst': min(ratios), 'misses': ratios.count(0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--context', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    configure_training()
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    records = json.loads((DATA / 'manifest.json').read_text())['records']
    train = [r for r in records if r['split'] == 'train']
    rng = random.Random(42)
    rng.shuffle(train)
    heldout = [r for r in train if r['positive']][:20] + [r for r in train if not r['positive']][:4]
    fit = [r for r in train if r not in heldout]
    groups = [r['group'] for r in fit]
    validation = list(dataset([r for r in records if r['split'] == 'val']))
    training = list(dataset(fit))
    shifted = torch.tensor(SHIFTED, device='cuda')
    fixed = torch.tensor(FIXED, device='cuda')
    model = CrackEvidence(pretrained=True, context=args.context).cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0001)
    history = []
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(training)
        batch_losses = []
        for frame, count in training:
            if rng.random() < 0.5:
                frame, count = frame.flip(-1), count.flip(-1)
            frame = frame[None].cuda().contiguous(memory_format=torch.channels_last)
            count = count.cuda().float()
            positive = count > 0
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(frame)
            presence, density = logits[0]
            pixel_loss = F.binary_cross_entropy_with_logits(presence, positive.float(), reduction='none')
            loss = pixel_loss[~positive].mean() + (pixel_loss * positive).sum() / positive.sum().clamp_min(1)
            loss += 0.5 * (F.smooth_l1_loss(density, count.log1p(), reduction='none')
                           * positive).sum() / positive.sum().clamp_min(1)
            mass = evidence_mass(logits)[0]
            if args.context:
                loss += 0.4 * (candidate_loss(mass, count, fixed, epoch, direct=True)
                               + candidate_loss(mass, count, shifted, epoch + 1, direct=True))
            else:
                loss += 0.2 * candidate_loss(mass, count, shifted if epoch % 2 else fixed, epoch)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach()))
        if args.context:
            scheduler.step()
        model.eval()
        result = {'epoch': epoch, 'loss': float(np.mean(batch_losses)), **evaluate(model, validation, fixed)}
        history.append(result)
        score = (-result['misses'], (result['macro'] + result['coverage']) / 2)
        if best is None or score > best:
            best = score
            persist(save_checkpoint, args.output / 'best.pt', {
                'model': model.state_dict(), 'train_groups': groups, 'initialization': 'imagenet',
                'context': args.context,
                'epoch': epoch, 'validation': result})
        persist(write_json, args.output / 'history.json', history)
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
