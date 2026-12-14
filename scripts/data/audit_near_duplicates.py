import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HASH_SIZE = 8
GRID = 64
TOP_K = 15
CAMERA_PATTERN = re.compile(r'^(TB_Camera\d+)_(\d+)$')


def load_features(path, size=GRID):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB'), dtype=np.uint8)
        hash_image = np.asarray(image.convert('L').resize((HASH_SIZE + 1, HASH_SIZE), Image.Resampling.LANCZOS), dtype=np.float64)
        small = np.asarray(image.convert('RGB').resize((size, size), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0
    bits = (hash_image[:, 1:] > hash_image[:, :-1]).ravel()
    dhash = sum(int(bit) << index for index, bit in enumerate(bits))
    vector = small.ravel()
    vector = (vector - vector.mean()) / max(vector.std(), 1e-8)
    exact = hashlib.sha256(rgb.tobytes()).hexdigest()
    return dhash, vector / max(np.linalg.norm(vector), 1e-8), exact


def split_scene(group):
    match = CAMERA_PATTERN.match(group)
    return (match.group(1), int(match.group(2))) if match else (group, 0)


def top_pairs(records, features, dhashes, left_split, right_split):
    left = [row for row in records if row['split'] == left_split]
    right = [row for row in records if row['split'] == right_split]
    right_features = np.stack([features[row['group']] for row in right])
    pairs = []
    for row in left:
        similarities = right_features.dot(features[row['group']])
        for index in np.argsort(similarities)[::-1][:TOP_K]:
            other = right[int(index)]
            pairs.append({'left': row['group'], 'right': other['group'], 'cosine': float(similarities[int(index)]),
                          'dhash_distance': (dhashes[row['group']] ^ dhashes[other['group']]).bit_count()})
    return sorted(pairs, key=lambda row: (-row['cosine'], row['dhash_distance'], row['left'], row['right']))[:TOP_K]


def all_nearest(records, features, dhashes, left_split, right_split):
    left = [row for row in records if row['split'] == left_split]
    right = [row for row in records if row['split'] == right_split]
    matrix = np.stack([features[row['group']] for row in right])
    rows = []
    for row in left:
        similarities = matrix.dot(features[row['group']])
        index = int(np.argmax(similarities))
        other = right[index]
        rows.append({'group': row['group'], 'nearest': other['group'], 'cosine': float(similarities[index]),
                     'dhash_distance': (dhashes[row['group']] ^ dhashes[other['group']]).bit_count()})
    return rows


def sequence_gaps(records):
    by_camera = defaultdict(list)
    for row in records:
        camera, index = split_scene(row['group'])
        by_camera[camera].append((index, row['group'], row['split']))
    rows = []
    for camera, values in sorted(by_camera.items()):
        values.sort()
        for left, right in zip(values, values[1:]):
            rows.append({'camera': camera, 'left': left[1], 'right': right[1], 'index_gap': right[0] - left[0],
                         'left_split': left[2], 'right_split': right[2]})
    return rows


def distribution(rows, key):
    values = np.asarray([row[key] for row in rows], dtype=np.float64)
    if not len(values):
        return {'count': 0}
    return {'count': len(values), 'min': float(values.min()), 'mean': float(values.mean()),
            'median': float(np.median(values)), 'p90': float(np.quantile(values, .9)), 'max': float(values.max())}


def strict_exact_pairs(records, pixel_hashes):
    pairs = []
    for index, left in enumerate(records):
        for right in records[index + 1:]:
            if pixel_hashes[left['group']] == pixel_hashes[right['group']]:
                pairs.append({'left': left['group'], 'right': right['group']})
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--tunnel-b-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    records = sorted(manifest['records'], key=lambda row: row['group'])
    dhashes, features, pixel_hashes = {}, {}, {}
    for row in records:
        dhashes[row['group']], features[row['group']], pixel_hashes[row['group']] = load_features(args.manifest.parent / row['image'])
    pair_rows = {}
    nearest_rows = {}
    for left, right in (('val', 'train'), ('test', 'train'), ('val', 'test')):
        pair_rows[f'{left}_{right}'] = top_pairs(records, features, dhashes, left, right)
        nearest_rows[f'{left}_{right}'] = all_nearest(records, features, dhashes, left, right)
    sequence = sequence_gaps(records)
    same_scene = [row for row in sequence if row['left_split'] != row['right_split']]
    exact = strict_exact_pairs(records, pixel_hashes)
    report = {'manifest': str(args.manifest), 'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              'records': len(records), 'splits': manifest['splits'],
              'features': {'grid': GRID, 'dhash_bits': 64, 'cosine_dimensions': GRID * GRID * 3,
                           'cosine_definition': 'standardized RGB downsample vectors normalized to unit length; cosine equals 1 - squared euclidean / 2',
                           'dhash_definition': 'horizontal adjacent-pixel comparisons on 9x8 grayscale downsample',
                           'exact_duplicate_definition': 'identical full-resolution RGB pixel bytes'},
              'cross_split_nearest': nearest_rows, 'top_cross_split_pairs': pair_rows,
              'sequence': {'pairs': sequence, 'same_scene_cross_split_pairs': same_scene,
                           'index_gap': distribution(sequence, 'index_gap'),
                           'same_scene_cross_split_index_gap': distribution(same_scene, 'index_gap'),
                           'same_scene_cross_split_gap_le_2': sum(row['index_gap'] <= 2 for row in same_scene)},
              'exact_duplicate_pairs': exact,
              'summary': {'cross_split_top15_min_cosine': {name: min(row['cosine'] for row in rows) for name, rows in pair_rows.items() if rows},
                          'cross_split_top15_min_dhash_distance': {name: min(row['dhash_distance'] for row in rows) for name, rows in pair_rows.items() if rows},
                          'cross_split_top15_pair_count': {name: len(rows) for name, rows in pair_rows.items()},
                          'exact_duplicate_count': len(exact), 'same_scene_cross_split_count': len(same_scene)}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'records': len(records), 'exact_duplicates': len(exact), 'same_scene_cross_split': len(same_scene),
                      'same_scene_cross_split_gap_le_2': report['sequence']['same_scene_cross_split_gap_le_2'],
                      'top15_min_cosine': report['summary']['cross_split_top15_min_cosine'],
                      'top15_min_dhash_distance': report['summary']['cross_split_top15_min_dhash_distance']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()