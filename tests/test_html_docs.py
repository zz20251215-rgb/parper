import json
import re
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / 'docs' / 'html'
CHART_DIR = DOCS_DIR / 'assets' / 'charts'
IMAGE_DIR = DOCS_DIR / 'assets' / 'images'
README = ROOT / 'README.md'
EXPECTED_PAGES = (
    'camera_cascade_results.html',
    'camera_classifier_plan.html',
    'camera_classifier_results.html',
    'camera_selection_round1.html',
    'cross_camera_v10_technical_report.html',
    'cross_camera_v11_technical_report.html',
    'dynamic_window_plan.html',
    'dynamic_window_results.html',
    'experiment_log.html',
    'index.html',
    'iteration_plan.html',
    'project_status.html',
    'segmentation_roadmap.html',
    'stage1_feishu_guide.html',
    'stage2_crack_hybrid_technical_report.html',
)
EXPECTED_CHARTS = (
    'cascade_latency_breakdown.svg',
    'difficulty_set_v3_distribution.svg',
    'dynamic_windows_cross_tunnel.svg',
    'stage1_routes_comparison.svg',
    'stage1_v1_v11_evolution.svg',
    'stage2_v1_v4_and_cascade.svg',
    'v10_v11_pareto_tradeoff.svg',
    'v9_v11_gating_comparison.svg',
)
EXPECTED_IMAGES = (
    'cascade_audit_v2_architecture.png',
    'cross_camera_ranker_v10_architecture.png',
)
BANNED_PHRASES = re.compile(
    r'不是.*而是|不仅仅.*更|值得注意的是|综上所述|总而言之|全面赋能|无缝衔接|里程碑式|显而易见|不难发现'
)
JSON_PATHS = (
    'outputs/runs/cross_camera_ranker_v10_oof/comparison.json',
    'outputs/runs/cross_camera_ranker_v11_large_p9_oof/comparison.json',
    'outputs/runs/cross_camera_ranker_v11_small_p9_oof/comparison.json',
    'outputs/runs/cross_camera_ranker_v11_shufflenet_x1_0_oof/comparison.json',
    'outputs/reports/camera_cascade_v11_large_p9_oof.json',
    'outputs/reports/camera_cascade_v11_small_p9_oof.json',
    'outputs/reports/camera_cascade_v11_shufflenet_x1_0_oof.json',
    'outputs/reports/cascade_latency_v10_p030_stage2_v4_20261208_preloaded.json',
)
LOCAL_SCHEMES = ('http://', 'https://', 'mailto:', '#')
REQUIRED_TAGS = ('html', 'head', 'body', 'main', 'nav', 'h1', 'title')


def load_json(relative_path):
    path = ROOT / relative_path
    return json.loads(path.read_text(encoding='utf-8'))


def pct(value, digits=2):
    return f'{value * 100:.{digits}f}%'


def mean_ms(value):
    return f'{value:.2f}'


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags = set()
        self.links = []
        self.sidebar_links = []
        self.in_sidebar = False
        self.sidebar_current = []
        self.stylesheets = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        self.tags.add(tag)
        if tag == 'aside' and 'sidebar' in attributes.get('class', '').split():
            self.in_sidebar = True
        if tag == 'link' and attributes.get('rel') == 'stylesheet':
            self.stylesheets.append(attributes.get('href'))
        if tag in ('a', 'link', 'img', 'script', 'source'):
            reference = attributes.get('href') or attributes.get('src')
            if reference:
                self.links.append((tag, reference))
        if tag == 'a' and self.in_sidebar:
            self.sidebar_links.append(attributes.get('href'))
            if attributes.get('aria-current') == 'page':
                self.sidebar_current.append(attributes.get('href'))

    def handle_endtag(self, tag):
        if tag == 'aside' and self.in_sidebar:
            self.in_sidebar = False


def parse_page(path):
    parser = PageParser()
    parser.feed(path.read_text(encoding='utf-8'))
    return parser


class HtmlDocsIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = tuple(sorted(DOCS_DIR.glob('*.html')))
        cls.page_names = tuple(path.name for path in cls.pages)
        assert cls.page_names == EXPECTED_PAGES
        assert all(chart.is_file() for chart in CHART_DIR.glob('*.svg'))
        assert all(image.is_file() for image in IMAGE_DIR.glob('*.png'))

    def test_generation_script_runs_and_rebuilds_all_charts(self):
        before = {
            path: path.read_bytes()
            for path in (
                *(CHART_DIR / name for name in EXPECTED_CHARTS),
                *(IMAGE_DIR / name for name in EXPECTED_IMAGES),
            )
        }
        result = subprocess.run(
            [sys.executable, str(ROOT / 'scripts' / 'generate_stage1_charts.py')],
            cwd=ROOT,
            check=False,
            capture_output=True,
            encoding='utf-8',
            errors='replace',
            timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stdout + '\n' + result.stderr)
        self.assertIn('Generated 8 SVG charts:', result.stdout)
        for name in EXPECTED_CHARTS:
            path = CHART_DIR / name
            self.assertTrue(path.is_file(), name)
            self.assertGreater(path.stat().st_size, 0, name)
            self.assertEqual(before[path], path.read_bytes(), name)
        for name in EXPECTED_IMAGES:
            path = IMAGE_DIR / name
            self.assertTrue(path.is_file(), name)
            self.assertGreater(path.stat().st_size, 0, name)
            self.assertEqual(before[path], path.read_bytes(), name)

    def test_chart_and_image_assets_exist_nonempty_and_parse(self):
        charts = tuple(sorted(CHART_DIR.glob('*.svg')))
        images = tuple(sorted(IMAGE_DIR.glob('*.png')))
        self.assertEqual(tuple(path.name for path in charts), EXPECTED_CHARTS)
        self.assertEqual(tuple(path.name for path in images), EXPECTED_IMAGES)
        for path in charts:
            self.assertGreater(path.stat().st_size, 0, path.name)
            payload = path.read_text(encoding='utf-8')
            self.assertNotIn('NaN', payload, path.name)
            self.assertNotIn('None', payload, path.name)
            root = ET.parse(path).getroot()
            self.assertTrue(root.tag.endswith('svg'), path.name)
        repeated_percent_labels = {
            chart.name: count
            for chart in charts
            if (count := chart.read_text(encoding='utf-8').count('class="small" text-anchor="end">1%<')) > 1
        }
        self.assertEqual(
            repeated_percent_labels,
            {},
            f'Y-axis percentage labels collapse to repeated 1%: {repeated_percent_labels}',
        )
        for path in images:
            self.assertGreater(path.stat().st_size, 0, path.name)
            self.assertEqual(path.read_bytes()[:8], b'\x89PNG\r\n\x1a\n', path.name)

    def test_pages_are_utf8_complete_and_have_one_active_navigation_item(self):
        all_pages = {path.name for path in self.pages}
        for path in self.pages:
            with self.subTest(page=path.name):
                source = path.read_bytes().decode('utf-8')
                self.assertTrue(source.lstrip().lower().startswith('<!doctype html>'), path.name)
                self.assertIn('<meta charset="UTF-8">', source, path.name)
                parser = parse_page(path)
                for tag in REQUIRED_TAGS:
                    self.assertIn(tag, parser.tags, f'{path.name} missing <{tag}>')
                self.assertIn('assets/style.css', parser.stylesheets, path.name)
                sidebar_pages = {
                    Path(unquote(href)).name
                    for href in parser.sidebar_links
                    if href and not href.startswith(LOCAL_SCHEMES) and href.endswith('.html')
                }
                self.assertEqual(sidebar_pages, all_pages, path.name)
                self.assertEqual(len(parser.sidebar_current), 1, path.name)
                self.assertEqual(Path(parser.sidebar_current[0]).name, path.name, path.name)

    def test_all_local_references_resolve(self):
        for path in self.pages:
            parser = parse_page(path)
            for tag, reference in parser.links:
                with self.subTest(page=path.name, tag=tag, reference=reference):
                    if reference.startswith(LOCAL_SCHEMES):
                        continue
                    parts = urlsplit(reference)
                    if parts.scheme or parts.netloc:
                        continue
                    relative = unquote(parts.path)
                    if not relative:
                        continue
                    target = (path.parent / relative).resolve()
                    self.assertTrue(target.is_file() or target.is_dir(), f'{path.name}: {reference}')

    def test_core_metrics_match_source_json(self):
        v10 = load_json(JSON_PATHS[0])['cross_camera']
        v11 = {
            name: load_json(JSON_PATHS[index])['cross_camera']
            for index, name in enumerate(('large', 'small', 'shufflenet'), start=1)
        }
        cascade_paths = {
            'large': 'outputs/reports/camera_cascade_v11_large_p9_oof.json',
            'small': 'outputs/reports/camera_cascade_v11_small_p9_oof.json',
            'shufflenet': 'outputs/reports/camera_cascade_v11_shufflenet_x1_0_oof.json',
        }
        cascade = {
            name: load_json(relative_path)
            for name, relative_path in cascade_paths.items()
        }
        latency = load_json(JSON_PATHS[7])
        index_text = (DOCS_DIR / 'index.html').read_text(encoding='utf-8')
        v11_text = (DOCS_DIR / 'cross_camera_v11_technical_report.html').read_text(encoding='utf-8')

        self.assertIn(pct(v10['test']['ranking']['pairwise_win_rate']), index_text)
        self.assertIn(pct(v10['test']['ranking']['pairwise_win_rate']), v11_text)
        for split in ('val', 'test'):
            saving = latency['splits'][split]['comparison']['mean_saving_pct']['total']
            self.assertIn(pct(saving / 100), index_text)
        for name in ('large', 'small', 'shufflenet'):
            data = v11[name]
            gate_item = data['test']['cascade_summary']['prob_03_gap']
            dice_item = cascade[name]['test']['prob_03_gap']
            self.assertAlmostEqual(
                gate_item['dice'], dice_item['dice'], places=12, msg=name
            )
            self.assertIn(pct(gate_item['dice']), index_text)
            self.assertIn(pct(gate_item['dice']), v11_text)
            self.assertIn(mean_ms(data['stage1_latency']['mean_ms']), index_text)
            self.assertIn(mean_ms(data['stage1_latency']['mean_ms']), v11_text)
            if name == 'large':
                self.assertIn(pct(gate_item['candidate_coverage']), index_text)
                self.assertIn(pct(gate_item['candidate_coverage']), v11_text)

    def test_core_metric_values_are_consistent_not_only_text_present(self):
        v10 = load_json(JSON_PATHS[0])['cross_camera']
        self.assertAlmostEqual(v10['test']['ranking']['pairwise_win_rate'], 0.9615, places=4)
        latency = load_json(JSON_PATHS[7])
        self.assertAlmostEqual(
            latency['splits']['val']['comparison']['mean_saving_pct']['total'], 24.09, places=2
        )
        self.assertAlmostEqual(
            latency['splits']['test']['comparison']['mean_saving_pct']['total'], 21.07, places=2
        )
        expected = {
            'large': (0.4911, 16.66),
            'small': (0.4078, 7.99),
            'shufflenet': (0.4853, 12.45),
        }
        for index, (name, (dice, latency_ms)) in enumerate(expected.items(), start=1):
            data = load_json(JSON_PATHS[index])['cross_camera']
            self.assertAlmostEqual(
                data['test']['cascade_summary']['prob_03_gap']['dice'], dice, places=4
            )
            self.assertAlmostEqual(data['stage1_latency']['mean_ms'], latency_ms, places=2)

    def test_no_ai_boilerplate_in_html_or_readme(self):
        for path in (*self.pages, README):
            with self.subTest(path=str(path.relative_to(ROOT))):
                text = path.read_text(encoding='utf-8')
                match = BANNED_PHRASES.search(text)
                self.assertIsNone(match, f'{path.name}: {match.group(0) if match else ""}')


if __name__ == '__main__':
    unittest.main()
