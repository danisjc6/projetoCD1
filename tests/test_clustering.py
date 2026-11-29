import hashlib
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from app import app, raw, clustering_analysis
from clustering import ALGORITHMS, FEATURES, SCOPES, ClusteringAnalysis, evaluate_labels


class ClusteringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.service = clustering_analysis

    def test_scopes_scaling_and_team_aggregation(self):
        expected = {'group': (150, 150, 2), 'games': (2238, 2238, 30), 'teams': (30, 2238, 30)}
        for scope, (n, games_count, teams_count) in expected.items():
            with self.subTest(scope=scope):
                frame, games, x, scaler, metadata = self.service.prepare(scope)
                self.assertEqual(len(frame), n)
                self.assertEqual(len(games), games_count)
                self.assertEqual(len(metadata['teams']), teams_count)
                np.testing.assert_allclose(x.mean(axis=0), 0, atol=1e-12)
                np.testing.assert_allclose(x.std(axis=0), 1, atol=1e-12)
                np.testing.assert_allclose(scaler.inverse_transform(x), frame[FEATURES])
        frame, _, _, _, _ = self.service.prepare('teams')
        expected_means = raw.groupby('TEAM_NAME')[FEATURES].mean()
        pd.testing.assert_frame_equal(frame.set_index('TEAM_NAME')[FEATURES], expected_means)

    def test_every_algorithm_scope_and_k(self):
        original = raw.copy(deep=True)
        path = Path(__file__).resolve().parents[1] / 'data' / 'stats_times_regular_final.csv'
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        for scope in SCOPES:
            for algorithm in ALGORITHMS:
                for k in ((3,) if algorithm == 'dbscan' else (2, 3, 4)):
                    with self.subTest(scope=scope, algorithm=algorithm, k=k):
                        response = self.client.get('/api/clustering', query_string={
                            'scope': scope, 'algorithm': algorithm, 'k': k})
                        self.assertEqual(response.status_code, 200)
                        result = response.get_json()
                        self.assertEqual(len(result['rows']), result['metadata']['observations'])
                        self.assertEqual(sum(p['size'] for p in result['profiles']), len(result['rows']))
                        self.assertEqual(sum(sum(t['distribution'].values()) for t in result['team_profiles']), len(result['rows']))
                        if algorithm != 'dbscan':
                            self.assertEqual(result['clusters'], k)
                            self.assertEqual(result['noise'], 0)
                            self.assertTrue(-1 <= result['silhouette'] <= 1)
                        if algorithm == 'gmm':
                            self.assertTrue(result['converged'])
                            self.assertTrue(all(1/k <= r['confidence'] <= 1 for r in result['rows']))
                        for metric, winners in result['highlights'].items():
                            valid = [p for p in result['profiles'] if p['cluster'] >= 0]
                            if valid:
                                best = max(p['means'][metric] for p in valid)
                                self.assertTrue(all(np.isclose(p['means'][metric], best) for p in valid if p['cluster'] in winners))
                        for profile in result['profiles']:
                            subset = [r for r in result['rows'] if r['cluster'] == profile['cluster']]
                            self.assertAlmostEqual(profile['means']['PTS'], np.mean([r['PTS'] for r in subset]))
        pd.testing.assert_frame_equal(raw, original)
        self.assertEqual(before, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_comparison_and_recommendations(self):
        for scope in SCOPES:
            with self.subTest(scope=scope):
                response = self.client.get('/api/clustering/comparison', query_string={'scope': scope})
                self.assertEqual(response.status_code, 200)
                result = response.get_json()
                self.assertEqual(len(result['configurations']), 15)
                self.assertEqual(len(result['recommendations']), 5)
                self.assertEqual(len(result['agreement']), 10)
                eligible = [r for r in result['configurations'] if r['silhouette'] is not None
                            and r['coverage'] == 1 and r['converged'] is not False and not r['warnings']]
                self.assertEqual(result['best']['silhouette'], max(r['silhouette'] for r in eligible))
                for method in ALGORITHMS:
                    configs = [r for r in result['configurations'] if r['algorithm'] == method]
                    if method != 'dbscan':
                        self.assertEqual({r['k'] for r in configs}, {2, 3, 4})

    def test_silhouette_noise_and_degenerate_cases(self):
        x = np.array([[0., 0.], [.1, 0.], [8., 8.], [8.1, 8.], [100., 100.]])
        labels = np.array([0, 0, 1, 1, -1])
        result = evaluate_labels(x, labels)
        self.assertAlmostEqual(result['silhouette'], silhouette_score(x[:4], labels[:4]))
        self.assertEqual(result['coverage'], .8)
        for labels in (np.full(5, -1), np.zeros(5), np.arange(5)):
            self.assertIsNone(evaluate_labels(x, labels)['silhouette'])
        for eps, expected_noise in ((.1, 150), (10, 0)):
            result = self.service.report('group', 'dbscan', eps=eps)
            self.assertEqual(result['noise'], expected_noise)
            self.assertIsNone(result['silhouette'])

    def test_team_timeline_uses_original_games(self):
        report = self.service.report('teams', 'kmeans')
        self.assertEqual(sum(r['games'] for r in report['timeline']), len(raw))
        for row in report['rows']:
            months = [r for r in report['timeline'] if r['team'] == row['team']]
            self.assertTrue(all(r['cluster'] == row['cluster'] for r in months))
            self.assertAlmostEqual(sum(r['PTS'] * r['games'] for r in months) / row['games'], row['PTS'])

    def test_seed_reproducibility(self):
        independent = ClusteringAnalysis(raw)
        for algorithm in ('kmeans', 'gmm', 'spectral'):
            np.testing.assert_array_equal(self.service.fit('group', algorithm)['labels'],
                                          independent.fit('group', algorithm)['labels'])

    def test_invalid_input_and_nonfinite_values(self):
        invalid = [{'scope': 'invalid'}, {'algorithm': 'invalid'}, {'k': '2.5'}, {'k': '1'},
                   {'eps': 'nan'}, {'eps': 'inf'}, {'eps': '0'}, {'eps': '11'},
                   {'min_samples': '1'}, {'min_samples': '3.5'}, {'min_samples': '51'}]
        for endpoint in ('/api/clustering', '/api/clustering/comparison'):
            for query in invalid:
                with self.subTest(endpoint=endpoint, query=query):
                    response = self.client.get(endpoint, query_string=query)
                    self.assertEqual(response.status_code, 400)
                    self.assertIn('error', response.get_json())
        bad = raw.astype({'PTS': float}).copy()
        bad.loc[0, 'PTS'] = np.inf
        service = ClusteringAnalysis(bad)
        frame, _, x, _, metadata = service.prepare('games')
        self.assertEqual(metadata['excluded'], 1)
        self.assertEqual(len(frame), len(raw) - 1)
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(np.isinf(bad.loc[0, 'PTS']))

    def test_original_page_preserves_sections_and_links_to_project_two(self):
        page = self.client.get('/').get_data(as_text=True)
        for anchor in ('base', 'estatisticas', 'graficos', 'anomalias', 'concordancia',
                       'critica', 'comparativos', 'sintese', 'metodologia'):
            self.assertIn(f'id="{anchor}"', page)
        self.assertIn('href="/projeto-2">Projeto 2</a>', page)
        self.assertNotIn('id="agrupamentos"', page)
        self.assertNotIn('function initClustering', page)
        self.assertIn('async function loadQuality', page)
        self.assertNotIn('{% include', page)

    def test_project_two_page_contains_only_its_analysis(self):
        response = self.client.get('/projeto-2')
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        for anchor in ('agrupamentos', 'comparacao-clusters', 'teoria-clusters',
                       'cl-scatter', 'cl-box', 'cl-radar', 'cl-hist', 'cl-line',
                       'cl-count', 'cl-k-chart'):
            self.assertIn(f'id="{anchor}"', page)
        for anchor in ('base', 'estatisticas', 'anomalias', 'sintese', 'metodologia'):
            self.assertNotIn(f'id="{anchor}"', page)
        self.assertIn('href="/projeto-2" aria-current="page">Projeto 2</a>', page)
        self.assertIn('href="/">Projeto 1</a>', page)
        self.assertIn('Partes do Projeto 2', page)
        for part in (1, 2, 3):
            self.assertIn(f'id="cl-part-{part}"', page)
        for title in ('Perfis e resultados', 'Comparação e conclusão', 'Fundamentos teóricos'):
            self.assertIn(title, page)
        self.assertNotIn('async function loadQuality', page)
        self.assertIn('function initClustering', page)
        self.assertNotIn('{% include', page)
        self.assertEqual(self.client.get('/api/clustering/options').status_code, 200)

    def test_navigation_targets_exist_on_each_page(self):
        from html.parser import HTMLParser

        class NavigationParser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.ids = []
                self.anchors = []

            def handle_starttag(self, tag, attrs):
                attrs = dict(attrs)
                if 'id' in attrs:
                    self.ids.append(attrs['id'])
                if tag == 'a' and attrs.get('href', '').startswith('#'):
                    self.anchors.append(attrs['href'][1:])

        for route in ('/', '/projeto-2'):
            with self.subTest(route=route):
                parser = NavigationParser()
                parser.feed(self.client.get(route).get_data(as_text=True))
                self.assertEqual(len(parser.ids), len(set(parser.ids)))
                self.assertTrue(set(parser.anchors).issubset(parser.ids))


if __name__ == '__main__':
    unittest.main()
