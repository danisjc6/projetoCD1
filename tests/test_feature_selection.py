"""Integration and contract tests for the Project 3 feature-selection flow."""
import math
import unittest

import pandas as pd

from app import app, raw
from feature_selection import METHODS, TARGETS, eligible_features


class FeatureSelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.raw_snapshot = raw.copy(deep=True)
        cls.team = 'Atlanta Hawks'

    def test_project_page_and_options_expose_the_interactive_contract(self):
        page = self.client.get('/projeto-3')
        options = self.client.get('/api/feature-selection/options')

        self.assertEqual(page.status_code, 200)
        for element_id in ('hybrid-method-options', 'ranking-chart', 'top5-chart',
                           'method-heatmap', 'stability-chart'):
            self.assertIn(element_id, page.get_data(as_text=True))
        self.assertEqual(options.status_code, 200)
        data = options.get_json()
        self.assertEqual(set(data['targets']), set(TARGETS))
        self.assertEqual({item['id'] for item in data['hybrid_methods']}, set(METHODS))
        self.assertIn(self.team, data['teams'])

    def test_report_contains_complete_rankings_tops_and_diagnostics(self):
        response = self.client.get('/api/feature-selection', query_string={
            'team': self.team, 'target': 'PTS',
        })

        self.assertEqual(response.status_code, 200)
        report = response.get_json()
        self.assertEqual(report['hybrid_methods'], list(METHODS))
        self.assertEqual(set(report['rankings']), {*METHODS, 'hybrid'})
        self.assertEqual(set(report['top']), {*METHODS, 'hybrid'})
        for method, rows in report['rankings'].items():
            with self.subTest(method=method):
                self.assertEqual([row['ranking'] for row in rows], list(range(1, len(rows) + 1)))
                self.assertEqual(set(report['top'][method]), {'3', '5', '10'})
                for size in (3, 5, 10):
                    self.assertEqual(report['top'][method][str(size)], rows[:size])
        self.assertTrue({'PTS', 'FGM', 'FG3M', 'FTM'}.isdisjoint(report['candidatas']))
        self.assertNotIn('TEAM_NAME', report['candidatas'])
        diagnostics = report['diagnostics']
        self.assertEqual(diagnostics['ausentes_no_alvo_excluidos'], 0)
        self.assertEqual(diagnostics['n_validos'], report['n'])
        self.assertIn('multicolinearidade', diagnostics)
        self.assertIn('outliers_tukey_por_variavel', diagnostics)
        self.assertIn('estabilidade_temporal', diagnostics)
        self.assertTrue(diagnostics['estabilidade_temporal']['available'])

    def test_custom_hybrid_uses_only_selected_methods_and_keeps_individual_rankings(self):
        methods = ('pearson', 'lasso')
        response = self.client.get('/api/feature-selection', query_string={
            'team': self.team, 'target': 'REB', 'hybrid_methods': ','.join(methods),
        })

        self.assertEqual(response.status_code, 200)
        report = response.get_json()
        self.assertEqual(report['hybrid_methods'], list(methods))
        self.assertNotIn('REB', report['candidatas'])
        self.assertTrue({'OREB', 'DREB'}.isdisjoint(report['candidatas']))
        ranks = {method: {row['variavel']: row['ranking']
                          for row in report['rankings'][method]} for method in methods}
        for row in report['rankings']['hybrid']:
            components = row['rankings_metodos']
            self.assertEqual(set(components), set(methods))
            self.assertEqual(row['score'], sum(components.values()) / len(methods))
            self.assertEqual(components, {method: ranks[method][row['variavel']] for method in methods})

    def test_invalid_team_target_and_hybrid_selection_return_client_errors(self):
        cases = (
            {'team': 'Equipe inexistente', 'target': 'PTS'},
            {'team': self.team, 'target': 'INVALID'},
            {'team': self.team, 'target': 'PTS', 'hybrid_methods': 'pearson,invalid'},
            {'team': self.team, 'target': 'PTS', 'hybrid_methods': ''},
        )
        for query in cases:
            with self.subTest(query=query):
                response = self.client.get('/api/feature-selection', query_string=query)
                self.assertEqual(response.status_code, 400)
                self.assertIn('error', response.get_json())

    def test_candidate_filter_excludes_identifiers_outcomes_and_target_leakage(self):
        columns = set(raw.columns)
        pts = set(eligible_features(columns, 'PTS'))
        reb = set(eligible_features(columns, 'REB'))
        self.assertTrue({'Team_ID', 'Game_ID', 'GAME_DATE', 'MATCHUP', 'TEAM_NAME',
                         'WL', 'W', 'L', 'W_PCT'}.isdisjoint(pts | reb))
        self.assertTrue({'PTS', 'FGM', 'FG3M', 'FTM'}.isdisjoint(pts))
        self.assertTrue({'REB', 'OREB', 'DREB'}.isdisjoint(reb))

    def test_analysis_does_not_mutate_the_shared_dataset(self):
        response = self.client.get('/api/feature-selection', query_string={
            'team': self.team, 'target': 'AST',
        })
        self.assertEqual(response.status_code, 200)
        pd.testing.assert_frame_equal(raw, self.raw_snapshot)


if __name__ == '__main__':
    unittest.main()
