import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.request

from PIL import Image

BASE = 'https://huggingface.co/datasets/TACK-project/TACK_Tunnel_Data'
REVISION = '352da6d82b7d2fb2097ffb93baab2ddbdce820b8'
ROOT = Path('tmp/dynamic_windows_external')
TILES = 'ABCDEFGHILMN'


def fetch(path):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(path, timeout=35) as response:
                return response.read()
        except (OSError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def load_tile(path, mode):
    with Image.open(io.BytesIO(fetch(f'{BASE}/resolve/{REVISION}/{path}'))) as tile:
        if tile.size != (512, 512) or (mode == 'L' and tile.mode not in ('L', 'P')):
            raise ValueError((path, tile.size, tile.mode))
        return tile.copy() if tile.mode == 'P' and mode == 'L' else tile.convert(mode)


def build(group):
    image_path = ROOT / 'images' / f'{group}.png'
    mask_path = ROOT / 'masks' / f'{group}.png'
    if image_path.exists() and mask_path.exists():
        return
    image = Image.new('RGB', (2048, 1536))
    mask = Image.new('L', (2048, 1536))
    for i, tile in enumerate(TILES):
        xy = (i % 4 * 512, i // 4 * 512)
        image.paste(load_tile(f'3_img/{group}_{tile}.png', 'RGB'), xy)
        source = load_tile(f'3_mask/{group}_fuse_{tile}_1band.png', 'L')
        source = Image.frombytes('L', source.size, source.tobytes())
        if not set(source.getdata()) <= {0, 40, 160, 200}:
            raise ValueError((group, tile, set(source.getdata())))
        mask.paste(source, xy)
    for frame, path in ((image, image_path), (mask, mask_path)):
        temporary = path.with_suffix('.tmp')
        frame.save(temporary, format='PNG', compress_level=1)
        temporary.replace(path)


def main():
    listing = json.loads(fetch(f'https://huggingface.co/api/datasets/TACK-project/TACK_Tunnel_Data/revision/{REVISION}'))
    names = {p['rfilename'] for p in listing['siblings']}
    prefixes = sorted({p.removeprefix('3_img/').rsplit('_', 1)[0] for p in names
                       if p.startswith(('3_img/TA_', '3_img/TC_')) and p.endswith('.png')})
    groups = [g for g in prefixes if all(f'3_img/{g}_{t}.png' in names and
              f'3_mask/{g}_fuse_{t}_1band.png' in names for t in TILES)]
    for kind in ('images', 'masks'):
        (ROOT / kind).mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as executor:
        futures = {executor.submit(build, group): group for group in groups}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                future.result()
            except Exception as error:
                print(futures[future], repr(error), flush=True)
            if i % 10 == 0:
                print(f'{i}/{len(groups)}', flush=True)
    missing = [g for g in groups if not all((ROOT / kind / f'{g}.png').exists() for kind in ('images', 'masks'))]
    if missing:
        raise RuntimeError(f'Missing {len(missing)} frames: {missing}')
    source = Path('data/processed/TACK_Tunnel_B/full_frames/images')
    def pixels_hash(path):
        with Image.open(path) as image:
            return hashlib.sha256(image.convert('RGB').tobytes()).digest()
    original = {pixels_hash(p) for p in source.glob('*.png')}
    for group in groups:
        if pixels_hash(ROOT / 'images' / f'{group}.png') in original:
            raise ValueError(f'Matches Tunnel B pixels: {group}')
    records = [dict(group=g, split='test', image=f'images/{g}.png', mask=f'masks/{g}.png') for g in groups]
    (ROOT / 'manifest.json').write_text(json.dumps(dict(revision=REVISION, source=BASE,
        excluded=sorted(set(prefixes)-set(groups)), records=records), indent=2), encoding='utf-8')
    print(f'Prepared {len(records)} complete frames', flush=True)


if __name__ == '__main__':
    main()
