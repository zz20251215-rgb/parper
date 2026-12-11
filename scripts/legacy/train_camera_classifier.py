"""Train and calibrate an independent Tunnel B camera classifier for a fixed epoch budget."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.cascade.benchmark_camera_cascade import MANIFEST, SOURCE
from scripts.legacy.train_dynamic_windows import persist
from src.legacy.camera_classifier import CameraClassifier
from src.core.experiment import configure_training, save_checkpoint, write_json
from src.core.tile_geometry import ORDER


def partitions(records):
    train = [r for r in records if r['split'] == 'train']
    random.Random(42).shuffle(train)
    calibration = [r for r in train if r['positive']][:16] + [r for r in train if not r['positive']][:4]
    return { 'fit': [r for r in train if r not in calibration], 'calibration': calibration,
             **{split: [r for r in records if r['split'] == split] for split in ('val', 'test')}}


def load_images(records, device):
    images = np.empty((12 * len(records), 512, 512, 3), dtype=np.uint8)
    for index, route in enumerate(route for row in records for route in (row['tiles'][c] for c in ORDER)):
        with Image.open(SOURCE / '3_img' / (route['key'] + '.png')) as image:
            images[index] = np.asarray(image.convert('RGB'))
    return torch.from_numpy(images).to(device).permute(0, 3, 1, 2)


def counts(records):
    return np.array([[r['tiles'][c]['crack_pixels'] for c in ORDER] for r in records])


def load_local_labels(records, device):
    masks = np.empty((12 * len(records), 128, 128), dtype=bool)
    for i, record in enumerate(records):
        for j, camera in enumerate(ORDER):
            path = SOURCE / '3_mask' / f"{record['group']}_fuse_{camera}_1band.png"
            with Image.open(path) as source:
                truth = np.array(source) == 40
            masks[12 * i + j] = truth.reshape(128, 4, 128, 4).any(axis=(1, 3))
    return torch.from_numpy(masks[:, None]).to(device, dtype=torch.float32)


def local_loss(maps, labels):
    losses = []
    for evidence in maps:
        target = F.adaptive_max_pool2d(labels, evidence.shape[-2:])
        bce = F.binary_cross_entropy_with_logits(evidence.float(), target, reduction='none')
        losses.append((bce * target).sum() / target.sum().clamp_min(1)
                      + (bce * (1 - target)).sum() / (1 - target).sum().clamp_min(1))
    return torch.stack(losses).mean()


def quality(scores, pixels, threshold):
    sent = scores >= threshold
    pos = pixels > 0
    frames = pos.any(1)
    hit = (sent & pos).any(1)
    area = pixels.sum(1)
    covered = (sent * pixels).sum(1)
    weak = pos & (pixels <= 512)
    single = pos.sum(1) == 1
    routes = sent.sum(1)
    negative = ~pos
    return dict(threshold=float(threshold), cameras=float(routes.mean()), p95=float(np.percentile(routes, 95)),
                recall=int((sent & pos).sum()) / int(pos.sum()),
                positive_hits=int((sent & pos).sum()), positives=int(pos.sum()),
                negative_sent=int((sent & negative).sum()), negatives=int(negative.sum()),
                weak_hits=int((sent & weak).sum()), weak_total=int(weak.sum()),
                missed=int((frames & ~hit).sum()), single_missed=int((single & ~hit).sum()),
                single_total=int(single.sum()), zero_frames=int((routes == 0).sum()),
                pixel_coverage=float(covered.sum() / area.sum()),
                macro_coverage=float(np.mean(covered[frames] / area[frames])),
                worst_coverage=float(np.min(covered[frames] / area[frames])),
                histogram=np.bincount(routes, minlength=13).tolist())


def operating_points(scores, pixels):
    positive_scores = np.sort(scores[pixels > 0])[::-1]
    return {str(target): float(positive_scores[int(np.ceil(target * len(positive_scores))) - 1])
            for target in (.90, .95, 1.)}


def average_precision(scores, pixels):
    scores = scores.ravel()
    labels = (pixels > 0).ravel()
    order = np.argsort(-scores, kind='stable')
    sorted_scores = scores[order]
    end = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(scores) - 1]
    hit = np.cumsum(labels[order])[end]
    return float(np.dot(np.diff(hit, prepend=0) / hit[-1], hit / (end + 1)))


@torch.inference_mode()
def predict(model, images):
    model.eval()
    return torch.cat([model(batch.float() / 255) for batch in images.split(12)]).cpu().numpy().reshape(-1, 12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--architecture', choices=('mobile', 'mobile_shallow', 'shuffle', 'local'), required=True)
    parser.add_argument('--size', type=int, choices=(256, 384, 512), default=512)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--local-supervision', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    if args.local_supervision and (args.architecture != 'local' or args.size != 512):
        parser.error('local supervision requires the local architecture at 512')
    args.output.mkdir(parents=True, exist_ok=False)
    configure_training(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    device = torch.device('cuda')
    records = partitions(json.loads(MANIFEST.read_text())['records'])
    pixels = {name: counts(rows) for name, rows in records.items()}
    images = {name: load_images(records[name], device) for name in ('fit', 'calibration', 'val')}
    labels = torch.from_numpy((pixels['fit'] > 0).ravel()).to(device).float()
    local_labels = load_local_labels(records['fit'], device) if args.local_supervision else None
    positive_weight = (1 - labels).sum() / labels.sum()
    model = CameraClassifier(args.architecture, args.size, pretrained=True).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, fused=True)
    warm = min(5, args.epochs)
    def lr(epoch):
        if epoch < warm:
            return (epoch + 1) / warm
        return .05 + .95 * (1 + np.cos(np.pi * (epoch-warm) / max(1, args.epochs-warm-1))) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr)
    history = []
    best = None
    groups = {name: [r['group'] for r in rows] for name, rows in records.items()}
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(labels), device=device)
        losses = []
        for index in order.split(24):
            batch = images['fit'][index].float().div_(255)
            flip = torch.rand((len(batch), 1, 1, 1), device=device) < .5
            batch = torch.where(flip, batch.flip(-1), batch)
            gain = torch.rand((len(batch), 1, 1, 1), device=device) * .2 + .9
            bias = torch.rand_like(gain) * .08 - .04
            batch = (batch * gain + bias).clamp_(0, 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if local_labels is None:
                    logits = model(batch)
                else:
                    logits, maps = model.model.logits_and_maps(model.prepare(batch))
                    logits = logits.float()
            loss = F.binary_cross_entropy_with_logits(logits, labels[index], pos_weight=positive_weight)
            if local_labels is not None:
                target = local_labels[index]
                loss = loss + 0.4 * local_loss(maps, torch.where(flip, target.flip(-1), target))
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        scheduler.step()
        calibration = predict(model, images['calibration'])
        validation = predict(model, images['val'])
        thresholds = operating_points(calibration, pixels['calibration'])
        metrics = {target: quality(validation, pixels['val'], threshold) for target, threshold in thresholds.items()}
        point = metrics['0.95']
        ap = average_precision(validation, pixels['val'])
        row = dict(epoch=epoch, loss=float(torch.stack(losses).mean()), ap=ap, points=metrics)
        history.append(row)
        # Compare recall before cost when calibration drifts below the validation target.
        score = (-point['missed'], min(point['recall'], .95), -point['cameras'], point['pixel_coverage'], ap)
        state = dict(model=model.state_dict(), epoch=epoch, architecture=args.architecture,
                     size=args.size, seed=args.seed, groups=groups, thresholds=thresholds,
                     local_supervision=args.local_supervision)
        if best is None or score > best:
            best = score
            persist(save_checkpoint, args.output / 'best.pt', state)
        persist(write_json, args.output / 'history.json', history)
        if epoch in (1, args.epochs) or epoch % 5 == 0:
            print(args.architecture, args.size, args.seed, epoch, round(row['loss'], 4),
                  round(ap, 4), point['missed'], round(point['cameras'], 2), flush=True)
    persist(save_checkpoint, args.output / 'last.pt', state)
    results = {}
    for name in ('best', 'last'):
        path = args.output / f'{name}.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'])
        summary = {}
        for split in ('calibration', 'val'):
            scores = predict(model, images[split])
            summary[split] = dict(ap=average_precision(scores, pixels[split]), scores=scores.tolist(),
                points={target: quality(scores, pixels[split], threshold)
                        for target, threshold in checkpoint['thresholds'].items()})
        results[name] = dict(epoch=checkpoint['epoch'], checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             splits=summary)
    persist(write_json, args.output / 'results.json', dict(groups=groups, epochs=args.epochs, checkpoints=results))


if __name__ == '__main__':
    main()
