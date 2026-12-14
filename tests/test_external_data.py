import json
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.data import audit_near_duplicates, prepare_tack_external

EXTERNAL = Path(r'D:\Desktop\Tunnel\writeparper\data\external\TACK_Tunnel_AC')
TUNNEL_B = Path(r'D:\Desktop\Tunnel\writeparper\data\TACK_Tunnel_Data')
B_MANIFEST = Path(r'D:\Desktop\Tunnel\writeparper\data\processed\TACK_Tunnel_B\full_frames\manifest.json')
NEAR_DUPLICATES = Path(r'D:\Desktop\Tunnel\writeparper\outputs\reports\data_audit\tunnel_b_near_duplicates.json')
TILE_ORDER = 'ABCDEFGHILMN'


class ExternalDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((EXTERNAL / 'manifest.json').read_text(encoding='utf-8'))
        cls.b_manifest = json.loads(B_MANIFEST.read_text(encoding='utf-8'))
        cls.audit = json.loads((EXTERNAL / 'audit.json').read_text(encoding='utf-8'))

    def test_schema_matches_tunnel_b(self):
        self.assertEqual(set(self.manifest), set(self.b_manifest))
        self.assertEqual(self.manifest['layout'], self.b_manifest['layout'])
        self.assertEqual(self.manifest['tile_size'], self.b_manifest['tile_size'])
        self.assertEqual(self.manifest['frame_size'], self.b_manifest['frame_size'])
        for record in self.manifest['records']:
            self.assertEqual(set(record), set(self.b_manifest['records'][0]))
            self.assertEqual(record['tile_order'], list(TILE_ORDER))
            self.assertEqual(tuple(record['tiles']), tuple(TILE_ORDER))
            for tile in record['tiles'].values():
                self.assertEqual(set(tile), {'key', 'has_crack', 'crack_pixels', 'xy'})

    def test_complete_groups_and_camera_order(self):
        self.assertEqual(self.manifest['splits'], {'tunnel_a': 37, 'tunnel_c': 63, 'all': 100})
        self.assertEqual(len(self.manifest['records']), 100)
        self.assertEqual(len({record['group'] for record in self.manifest['records']}), 100)
        self.assertEqual(self.manifest['positive_frames'], 81)
        self.assertEqual(self.manifest['negative_frames'], 19)
        self.assertEqual(self.b_manifest['layout'], self.manifest['layout'])

    def test_every_tile_and_mask(self):
        for record in self.manifest['records']:
            for camera in TILE_ORDER:
                image_path = EXTERNAL / '3_img' / f"{record['group']}_{camera}.png"
                mask_path = EXTERNAL / '3_mask' / f"{record['group']}_fuse_{camera}_1band.png"
                with Image.open(image_path) as image:
                    self.assertEqual(image.size, (512, 512))
                with Image.open(mask_path) as mask:
                    values = np.asarray(mask)
                self.assertEqual(values.shape, (512, 512))
                self.assertLessEqual(set(int(value) for value in np.unique(values)), {0, 40, 160, 200})
                tile = record['tiles'][camera]
                self.assertEqual(tile['crack_pixels'], int((values == 40).sum()))
                self.assertEqual(tile['has_crack'], bool(tile['crack_pixels']))

    def test_manifest_hash_and_audit_consistency(self):
        digest = prepare_tack_external.sha256_file(EXTERNAL / 'manifest.json')
        self.assertEqual(digest, self.audit['manifest_sha256'])
        self.assertEqual(self.audit['mask_values'], [0, 40, 160, 200])
        self.assertEqual(self.audit['domains']['all']['mask_modes'], {'L': 1200})
        self.assertEqual(self.audit['duplicate_vs_tunnel_b']['duplicate_count'], 0)
        self.assertEqual(self.audit['file_count'], {'images': 1200, 'masks': 1200})
        self.assertEqual(self.audit['groups'], {'complete': 100, 'tunnel_a': 37, 'tunnel_c': 63, 'excluded': 250})
        self.assertEqual(self.audit['frames'], {'positive': 81, 'negative': 19})
        self.assertEqual(self.audit['domains']['tunnel_b']['groups'], 128)
        self.assertEqual(self.audit['domains']['tunnel_b']['tiles'], 1536)
        self.assertEqual(self.audit['distractors_in_negative_frames']['160']['negative_frames_with_class'], 10)
        self.assertEqual(self.audit['distractors_in_negative_frames']['200']['negative_frames_with_class'], 6)
        self.assertEqual(self.audit['negative_frames_with_any_distractor']['count'], 15)

    def test_no_pixel_duplicate_with_tunnel_b(self):
        b_hashes = set()
        for path in (TUNNEL_B / '3_img').glob('TB_*.png'):
            with Image.open(path) as image:
                b_hashes.add(prepare_tack_external.hashlib.sha256(image.convert('RGB').tobytes()).hexdigest())
        for record in self.manifest['records']:
            for camera in TILE_ORDER:
                with Image.open(EXTERNAL / '3_img' / f"{record['group']}_{camera}.png") as image:
                    digest = prepare_tack_external.hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
                self.assertNotIn(digest, b_hashes)

    def test_near_duplicate_report_uses_real_manifest(self):
        report = json.loads(NEAR_DUPLICATES.read_text(encoding='utf-8'))
        self.assertEqual(report['manifest_sha256'], prepare_tack_external.sha256_file(B_MANIFEST))
        self.assertEqual(report['summary']['exact_duplicate_count'], 0)
        self.assertEqual(report['summary']['same_scene_cross_split_count'], 61)
        self.assertEqual(report['sequence']['same_scene_cross_split_gap_le_2'], 9)
        self.assertEqual(report['features']['dhash_bits'], 64)
        self.assertEqual(len(report['top_cross_split_pairs']['val_train']), 15)
        dhash, _, _ = audit_near_duplicates.load_features(B_MANIFEST.parent / self.b_manifest['records'][0]['image'])
        self.assertEqual(dhash.bit_length() <= 64, True)


if __name__ == '__main__':
    unittest.main()