import json
import random

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from src.core.tile_geometry import mask_to_box


class CrackDataset(Dataset):
    def __init__(self, root, split_root, split, augment=False, *,
                 return_aux_masks=False, rotation_augment=True, photometric_augment=False,
                 preload=False):
        self.root = root
        self.ids = (split_root / 'splits' / f'{split}.txt').read_text().split()
        samples = json.loads((split_root / 'manifest.json').read_text())['samples']
        self.positive = [samples[k]['has_crack'] for k in self.ids]
        self.groups = [k.rsplit('_', 1)[0] for k in self.ids]
        self.augment = augment
        self.return_aux_masks = return_aux_masks
        self.rotation_augment = rotation_augment
        self.photometric_augment = photometric_augment
        self._cache = None
        if preload:
            self._cache = []
            for key in self.ids:
                group, tile = key.rsplit('_', 1)
                with Image.open(self.root / '3_img' / f'{key}.png') as im:
                    img_arr = np.array(im.convert('RGB'), copy=True)
                with Image.open(self.root / '3_mask' / f'{group}_fuse_{tile}_1band.png') as im:
                    mask_arr = np.array(im, copy=True)
                self._cache.append((img_arr, mask_arr))

    def scan_distractors(self):
        """Return per-tile (water_160_px, leach_200_px) counts for sampler weighting."""
        if self._cache is not None:
            return [(int((m == 160).sum()), int((m == 200).sum())) for _, m in self._cache]
        counts = []
        for key in self.ids:
            group, tile = key.rsplit('_', 1)
            with Image.open(self.root / '3_mask' / f'{group}_fuse_{tile}_1band.png') as im:
                arr = np.asarray(im)
            counts.append((int((arr == 160).sum()), int((arr == 200).sum())))
        return counts

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        key = self.ids[index]
        if self._cache is not None:
            img_arr, mask_raw = self._cache[index]
            image = Image.fromarray(img_arr)
            mask = Image.fromarray(mask_raw)
        else:
            group, tile = key.rsplit('_', 1)
            with Image.open(self.root / '3_img' / f'{key}.png') as im:
                image = im.convert('RGB')
            with Image.open(self.root / '3_mask' / f'{group}_fuse_{tile}_1band.png') as im:
                mask = im.copy()
        if self.augment:
            if random.random() < 0.5:
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
            if self.rotation_augment:
                rotation = random.choice([None, Image.Transpose.ROTATE_90,
                                          Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270])
                if rotation is not None:
                    image, mask = image.transpose(rotation), mask.transpose(rotation)
        x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        if self.augment and self.photometric_augment:
            # Match Tunnel B grayscale illumination/contrast span (mean 40..205, std 13..52).
            if random.random() < 0.8:
                gamma = random.uniform(0.75, 1.30)
                contrast = random.uniform(0.80, 1.25)
                brightness = random.uniform(-0.12, 0.12)
                x = x.clamp(1e-4, 1.0).pow(gamma)
                mean = x.mean(dim=(1, 2), keepdim=True)
                x = ((x - mean) * contrast + mean + brightness).clamp(0.0, 1.0)
        mask_arr = np.array(mask)
        # Water (160) and leaching (200) are background for the binary crack task.
        y = torch.from_numpy((mask_arr == 40).astype(np.float32))[None]
        if self.return_aux_masks:
            water = (mask_arr == 160).astype(np.float32)
            leach = (mask_arr == 200).astype(np.float32)
            distractor = torch.from_numpy(np.stack([water, leach], axis=0))
            return x, y, distractor, key
        return x, y, key


class RecognizerDataset(Dataset):
    """Low-resolution preview dataset for the first-stage cascade gate."""

    def __init__(self, root, split_root, split, size=256):
        self.root = root
        self.size = size
        self.ids = (split_root / 'splits' / f'{split}.txt').read_text().split()
        samples = json.loads((split_root / 'manifest.json').read_text())['samples']
        self.positive = [bool(samples[k]['has_crack']) for k in self.ids]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        key = self.ids[index]
        group, tile = key.rsplit('_', 1)
        with Image.open(self.root / '3_img' / f'{key}.png') as im:
            image = im.convert('RGB').resize((self.size, self.size), Image.Resampling.BILINEAR)
        with Image.open(self.root / '3_mask' / f'{group}_fuse_{tile}_1band.png') as im:
            mask = im.resize((self.size, self.size), Image.Resampling.NEAREST)
        x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        y = torch.from_numpy((np.array(mask) == 40).astype(np.float32))[None]
        present = y.flatten().any()
        return x, present, mask_to_box(y), key


class FullFrameRecognizerDataset(Dataset):
    """Recognizer previews built from the confirmed 2048x1536 frames."""

    def __init__(self, frame_root, split, preview_size=(512, 384)):
        self.frame_root = frame_root
        self.preview_size = tuple(preview_size)
        manifest = json.loads((frame_root / 'manifest.json').read_text())
        self.records = [r for r in manifest['records'] if r['split'] == split]
        self.positive = [bool(r['positive']) for r in self.records]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.frame_root / record['image']) as im:
            image = im.convert('RGB').resize(self.preview_size, Image.Resampling.BILINEAR)
        with Image.open(self.frame_root / record['mask']) as im:
            mask = np.asarray(im)
        y = torch.from_numpy((mask == 40).astype(np.float32))[None]
        x = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255
        present = bool(record['positive'])
        return x, torch.tensor(present), mask_to_box(y), record['group']


class FullFrameCoarseDataset(Dataset):
    """Full-frame previews and coarse masks for the first-stage pixel gate."""

    def __init__(self, frame_root, split, preview_size=(512, 384)):
        self.frame_root = frame_root
        self.preview_size = tuple(preview_size)
        manifest = json.loads((frame_root / 'manifest.json').read_text())
        self.records = [r for r in manifest['records'] if r['split'] == split]
        self.positive = [bool(r['positive']) for r in self.records]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.frame_root / record['image']) as im:
            image = im.convert('RGB').resize(self.preview_size, Image.Resampling.BILINEAR)
        with Image.open(self.frame_root / record['mask']) as im:
            mask = im.resize(self.preview_size, Image.Resampling.NEAREST)
        x = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255
        y = torch.from_numpy((np.array(mask) == 40).astype(np.float32))[None]
        return x, y, record['group']
