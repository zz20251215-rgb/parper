import argparse
import concurrent.futures
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

DATASET = 'TACK-project/TACK_Tunnel_Data'
REVISION = '352da6d82b7d2fb2097ffb93baab2ddbdce820b8'
HOST = 'https://huggingface.co'
TILE_ORDER = tuple('ABCDEFGHILMN')
LAYOUT = ('ABCD', 'EFGH', 'ILMN')
TILE_SIZE = 512
FRAME_SIZE = (2048, 1536)
MASK_VALUES = {0, 40, 160, 200}
CRACK_VALUE = 40
IMAGE_PATTERN = re.compile(r'^3_img/((TA|TC)_.+)_([ABCDEFGHILMN])\.png$')
USER_AGENT = 'Q2-TACK-external-audit/1.0'


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(content)
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def api_response(url, attempts=5):
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read(), response.headers.get('Link', '')
        except (OSError, urllib.error.HTTPError, TimeoutError):
            if attempt + 1 == attempts:
                raise
            time.sleep(1 + 2 * attempt)


def list_tree(folder):
    rows = []
    cursor = None
    while True:
        url = f'{HOST}/api/datasets/{DATASET}/tree/{REVISION}/{folder}?expand=false&recursive=false&limit=1000'
        if cursor:
            url += '&cursor=' + urllib.parse.quote(cursor)
        content, link = api_response(url)
        rows.extend(json.loads(content))
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        if not match:
            return rows
        cursor = urllib.parse.parse_qs(urllib.parse.urlparse(match.group(1)).query).get('cursor', [None])[0]
        if not cursor:
            raise ValueError(f'Missing pagination cursor: {url}')


def download(row, output_root, attempts=6):
    source_path = row['path']
    output = output_root / source_path
    expected = row['lfs']['oid'] if row.get('lfs') else row['oid']
    if output.exists() and sha256_file(output) == expected:
        return 'cached'
    url = f'{HOST}/datasets/{DATASET}/resolve/{REVISION}/{source_path}'
    for attempt in range(attempts):
        try:
            content, _ = api_response(url, attempts=1)
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f'File hash mismatch: {source_path}')
            atomic_write(output, content)
            return 'downloaded'
        except (OSError, urllib.error.HTTPError, TimeoutError, ValueError):
            if attempt + 1 == attempts:
                raise
            time.sleep(1 + 2 * attempt)


def mask_array(path):
    with Image.open(path) as image:
        mode = image.mode
        if image.size != (TILE_SIZE, TILE_SIZE):
            raise ValueError(f'Invalid mask dimensions: {path} {image.size}')
        values = np.asarray(image)
    if values.shape != (TILE_SIZE, TILE_SIZE) or values.dtype != np.uint8:
        raise ValueError(f'Invalid one-band mask: {path} {values.shape} {values.dtype}')
    return values, mode


def analyze_tile(image_root, group, camera):
    image_path = image_root / '3_img' / f'{group}_{camera}.png'
    mask_path = image_root / '3_mask' / f'{group}_fuse_{camera}_1band.png'
    with Image.open(image_path) as image:
        if image.size != (TILE_SIZE, TILE_SIZE):
            raise ValueError(f'Invalid image dimensions: {image_path} {image.size}')
        rgb = np.asarray(image.convert('RGB'), dtype=np.uint8)
    gray = np.asarray(Image.fromarray(rgb).convert('L'), dtype=np.float64)
    mask, mode = mask_array(mask_path)
    values = {int(value) for value in np.unique(mask)}
    if not values <= MASK_VALUES:
        raise ValueError(f'Unexpected mask values: {mask_path} {sorted(values)}')
    classes = {str(value): int((mask == value).sum()) for value in sorted(MASK_VALUES)}
    return {
        'group': group, 'camera': camera, 'mask_mode': mode,
        'image_sha256': sha256_file(image_path),
        'mask_sha256': sha256_file(mask_path),
        'image_pixels_sha256': hashlib.sha256(rgb.tobytes()).hexdigest(),
        'mask_pixels_sha256': hashlib.sha256(mask.tobytes()).hexdigest(),
        'crack_pixels': classes['40'], 'class_pixels': classes,
        'gray_mean': float(gray.mean()), 'gray_std': float(gray.std()),
        'gray_min': float(gray.min()), 'gray_p25': float(np.quantile(gray, .25)),
        'gray_median': float(np.median(gray)), 'gray_p75': float(np.quantile(gray, .75)),
        'gray_p90': float(np.quantile(gray, .90)), 'gray_p99': float(np.quantile(gray, .99)),
        'gray_max': float(gray.max()), 'image_path': f'3_img/{group}_{camera}.png',
        'mask_path': f'3_mask/{group}_fuse_{camera}_1band.png',
    }


def analyze_worker(arguments):
    image_root, group, camera, cache_root = arguments
    image_root, cache_root = Path(image_root), Path(cache_root)
    path = cache_root / '.audit_tiles' / f'{group}_{camera}.json'
    if path.exists():
        payload = json.loads(path.read_text(encoding='utf-8'))
        if payload['image_sha256'] == sha256_file(image_root / payload['image_path']) and payload['mask_sha256'] == sha256_file(image_root / payload['mask_path']):
            return payload
    payload = analyze_tile(image_root, group, camera)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding='utf-8')
    return payload


def frame_worker(arguments):
    output_root, group = arguments
    path = Path(output_root) / '.audit_frames' / f'{group}.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    output_root = Path(output_root)
    masks = [mask_array(output_root / '3_mask' / f'{group}_fuse_{camera}_1band.png')[0]
             for camera in TILE_ORDER]
    frame = np.concatenate(masks, axis=0)
    payload = {'group': group,
               'mask_pixels_sha256': hashlib.sha256(frame.tobytes()).hexdigest(),
               'class_pixels': {str(value): int((frame == value).sum()) for value in sorted(MASK_VALUES)},
               'has_160': any((mask == 160).any() for mask in masks),
               'has_200': any((mask == 200).any() for mask in masks)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding='utf-8')
    return payload


def distribution(values):
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return {'count': 0}
    quantiles = np.quantile(array, [.25, .5, .75, .9, .99])
    return {'count': len(array), 'mean': float(array.mean()), 'std': float(array.std()),
            'min': float(array.min()), 'p25': float(quantiles[0]), 'median': float(quantiles[1]),
            'p75': float(quantiles[2]), 'p90': float(quantiles[3]), 'p99': float(quantiles[4]),
            'max': float(array.max())}


def split_name(group):
    return 'tunnel_a' if group.startswith('TA_') else 'tunnel_c'


def build_manifest(complete_groups, tile_rows):
    by_key = {(row['group'], row['camera']): row for row in tile_rows}
    records = []
    for group in sorted(complete_groups):
        tiles = {}
        crack_pixels = 0
        for camera in TILE_ORDER:
            row = by_key[(group, camera)]
            tile = {'key': f'{group}_{camera}', 'has_crack': bool(row['crack_pixels']),
                    'crack_pixels': row['crack_pixels'],
                    'xy': [TILE_ORDER.index(camera) % 4 * TILE_SIZE, TILE_ORDER.index(camera) // 4 * TILE_SIZE]}
            tiles[camera] = tile
            crack_pixels += row['crack_pixels']
        records.append({'group': group, 'split': split_name(group),
                        'image': f'3_img/{group}.png', 'mask': f'3_mask/{group}.png',
                        'width': TILE_SIZE, 'height': TILE_SIZE,
                        'tile_size': TILE_SIZE, 'tile_order': list(TILE_ORDER),
                        'positive': bool(crack_pixels), 'crack_pixels': crack_pixels,
                        'positive_tiles': [camera for camera in TILE_ORDER if tiles[camera]['has_crack']],
                        'tiles': tiles})
    return {'layout': list(LAYOUT), 'tile_size': TILE_SIZE, 'frame_size': list(FRAME_SIZE),
            'source': f'{HOST}/datasets/{DATASET}@{REVISION}',
            'splits': {'tunnel_a': sum(r['split'] == 'tunnel_a' for r in records),
                       'tunnel_c': sum(r['split'] == 'tunnel_c' for r in records),
                       'all': len(records)},
            'positive_frames': sum(r['positive'] for r in records),
            'negative_frames': sum(not r['positive'] for r in records),
            'records': records}


def domain_statistics(frame_rows, tile_rows):
    crack_pixels = sum(row['crack_pixels'] for row in tile_rows)
    total_pixels = len(tile_rows) * TILE_SIZE * TILE_SIZE
    return {
        'groups': len(frame_rows),
        'positive_frames': sum(row['class_pixels']['40'] > 0 for row in frame_rows),
        'negative_frames': sum(row['class_pixels']['40'] == 0 for row in frame_rows),
        'tiles': len(tile_rows),
        'positive_tiles': sum(row['crack_pixels'] > 0 for row in tile_rows),
        'crack_pixels': crack_pixels,
        'total_pixels': total_pixels,
        'crack_pixel_ratio': crack_pixels / total_pixels,
        'positive_cameras': {camera: sum(row['crack_pixels'] > 0 for row in tile_rows if row['camera'] == camera)
                             for camera in TILE_ORDER},
        'brightness_gray_mean': distribution([row['gray_mean'] for row in tile_rows]),
        'brightness_gray_std': distribution([row['gray_std'] for row in tile_rows]),
        'mask_modes': dict(Counter(row['mask_mode'] for row in tile_rows)),
    }


def tunnel_b_tile_arguments(tunnel_b_root):
    rows = []
    for path in sorted((Path(tunnel_b_root) / '3_img').glob('TB_*.png')):
        group, camera = path.stem.rsplit('_', 1)
        if camera not in TILE_ORDER:
            raise ValueError(f'Unexpected Tunnel B camera suffix: {path.name}')
        rows.append((Path(tunnel_b_root), group, camera))
    return rows


def analyze_tunnel_b(tunnel_b_root, cache_root, workers):
    arguments = [(*row, Path(cache_root)) for row in tunnel_b_tile_arguments(tunnel_b_root)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(analyze_worker, arguments))


def build_audit(complete_groups, excluded, tile_rows, frame_rows, tunnel_b_rows):
    frame_by_group = {row['group']: row for row in frame_rows}
    tunnel_b_groups = sorted({row['group'] for row in tunnel_b_rows})
    tunnel_b_frames = [{
        'group': group,
        'class_pixels': {'40': sum(row['crack_pixels'] for row in tunnel_b_rows if row['group'] == group)},
        'has_160': any(row['class_pixels']['160'] > 0 for row in tunnel_b_rows if row['group'] == group),
        'has_200': any(row['class_pixels']['200'] > 0 for row in tunnel_b_rows if row['group'] == group),
    } for group in tunnel_b_groups]
    negative_groups = {group for group, row in frame_by_group.items() if not row['class_pixels']['40']}
    domain_frames = defaultdict(list)
    domain_tiles = defaultdict(list)
    for row in frame_rows:
        domain_frames[split_name(row['group'])].append(row)
    for row in tile_rows:
        domain_tiles[split_name(row['group'])].append(row)
    domains = {
        'tunnel_b': domain_statistics(tunnel_b_frames, tunnel_b_rows),
        'tunnel_a': domain_statistics(domain_frames['tunnel_a'], domain_tiles['tunnel_a']),
        'tunnel_c': domain_statistics(domain_frames['tunnel_c'], domain_tiles['tunnel_c']),
        'all': domain_statistics(frame_rows, tile_rows),
    }
    distractors = {}
    negative_tiles = [row for row in tile_rows if row['group'] in negative_groups]
    for value in ('160', '200'):
        groups = sorted(group for group in negative_groups if frame_by_group[group][f'has_{value}'])
        distractors[value] = {
            'negative_frames_with_class': len(groups),
            'negative_groups': groups,
            'negative_tiles_with_class': sum(row['class_pixels'][value] > 0 for row in negative_tiles),
            'negative_pixels': sum(row['class_pixels'][value] for row in negative_tiles),
            'negative_tile_area_ratios': distribution(
                [row['class_pixels'][value] / (TILE_SIZE * TILE_SIZE)
                 for row in negative_tiles if row['class_pixels'][value]]),
        }
    groups_160 = set(distractors['160']['negative_groups'])
    groups_200 = set(distractors['200']['negative_groups'])
    any_distractor = sorted(groups_160 | groups_200)
    both_distractors = sorted(groups_160 & groups_200)
    return {
        'dataset': DATASET, 'revision': REVISION, 'tile_order': list(TILE_ORDER),
        'layout': list(LAYOUT), 'tile_size': TILE_SIZE, 'frame_size': list(FRAME_SIZE),
        'mask_values': sorted(MASK_VALUES), 'crack_value': CRACK_VALUE,
        'domains': domains,
        'groups': {'complete': len(complete_groups),
                   'tunnel_a': sum(group.startswith('TA_') for group in complete_groups),
                   'tunnel_c': sum(group.startswith('TC_') for group in complete_groups),
                   'excluded': len(excluded)},
        'frames': {'positive': sum(row['class_pixels']['40'] > 0 for row in frame_rows),
                   'negative': sum(row['class_pixels']['40'] == 0 for row in frame_rows)},
        'excluded_groups': excluded,
        'positive_tiles_by_domain_camera': dict(Counter(
            f'{split_name(row["group"])}_{row["camera"]}' for row in tile_rows if row['crack_pixels'] > 0)),
        'distractors_in_negative_frames': distractors,
        'negative_frames_with_any_distractor': {
            'count': len(any_distractor), 'groups': any_distractor,
            'both_classes_count': len(both_distractors), 'both_classes_groups': both_distractors,
        },
        'file_count': {'images': len(tile_rows), 'masks': len(tile_rows)},
        'all_scope': 'Tunnel A + Tunnel C; tunnel_b is reported separately',
        'manifest_sha256': None,
    }


def tunnel_b_duplicates(output_root, tunnel_b_root):
    b_hashes = {}
    for path in (Path(tunnel_b_root) / '3_img').glob('TB_*.png'):
        with Image.open(path) as image:
            b_hashes[hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()] = path.name
    duplicates = []
    external_count = 0
    for group_root in sorted((Path(output_root) / '3_img').glob('T[AC]_*.png')):
        external_count += 1
        with Image.open(group_root) as image:
            digest = hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
        if digest in b_hashes:
            duplicates.append({'file': group_root.name, 'tunnel_b_file': b_hashes[digest]})
    return {'tunnel_b_image_count': len(b_hashes), 'external_image_count': external_count,
            'duplicate_count': len(duplicates), 'duplicates': duplicates}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--tunnel-b-root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    image_rows = list_tree('3_img')
    mask_rows = list_tree('3_mask')
    images = {row['path']: row for row in image_rows if IMAGE_PATTERN.match(row['path'])}
    masks = {row['path']: row for row in mask_rows}
    groups = defaultdict(dict)
    for path, row in images.items():
        match = IMAGE_PATTERN.match(path)
        groups[match.group(1)][match.group(3)] = row
    complete = {group: cameras for group, cameras in groups.items() if set(cameras) == set(TILE_ORDER)}
    excluded = {group: sorted(cameras) for group, cameras in groups.items() if set(cameras) != set(TILE_ORDER)}
    tasks = []
    for group, cameras in complete.items():
        for camera in TILE_ORDER:
            image_row = cameras[camera]
            mask_name = f'3_mask/{group}_fuse_{camera}_1band.png'
            if mask_name not in masks:
                raise FileNotFoundError(mask_name)
            tasks.append((group, camera, image_row, masks[mask_name]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(download, image_row, args.output_root) for _, _, image_row, _ in tasks]
        futures.extend(executor.submit(download, mask_row, args.output_root) for _, _, _, mask_row in tasks)
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if index % 200 == 0:
                print(f'downloaded {index}/{len(futures)}', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        tile_rows = list(executor.map(
            analyze_worker,
            [(args.output_root, group, camera, args.output_root) for group, camera, _, _ in tasks],
        ))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        frame_rows = list(executor.map(frame_worker, [(args.output_root, group) for group in complete]))
    manifest = build_manifest(complete, tile_rows)
    tunnel_b_rows = analyze_tunnel_b(args.tunnel_b_root, args.output_root, args.workers)
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + '\n'
    manifest_sha256 = hashlib.sha256(manifest_text.encode('utf-8')).hexdigest()
    audit = build_audit(complete, excluded, tile_rows, frame_rows, tunnel_b_rows)
    audit['duplicate_vs_tunnel_b'] = tunnel_b_duplicates(args.output_root, args.tunnel_b_root)
    audit['manifest_sha256'] = manifest_sha256
    atomic_write(args.output_root / 'manifest.json', manifest_text.encode('utf-8'))
    atomic_write(args.output_root / 'audit.json', (json.dumps(audit, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))
    print(json.dumps({'groups': audit['groups'], 'frames': audit['frames'],
                      'manifest_sha256': manifest_sha256,
                      'duplicates': audit['duplicate_vs_tunnel_b']['duplicate_count']},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()