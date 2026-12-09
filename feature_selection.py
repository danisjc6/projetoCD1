"""Feature ranking methods for the NBA dashboard's third project.

Every method is exposed independently so the web layer can request a report
without coupling the calculations to Flask or to the existing projects.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import f as f_distribution, pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.preprocessing import StandardScaler


TARGETS = ('PTS', 'REB', 'AST', 'STL', 'BLK', 'PF', 'FG3M')
TEAM_COLUMN = 'TEAM_NAME'
IDENTIFIER_COLUMNS = {'Team_ID', 'Game_ID', 'GAME_DATE', 'MATCHUP', TEAM_COLUMN}
OUTCOME_COLUMNS = {'WL', 'W', 'L', 'W_PCT'}
METRIC_COLUMNS = {'MIN', 'FGM', 'FGA', 'FG_PCT', 'FG3M', 'FG3A', 'FG3_PCT',
                  'FTM', 'FTA', 'FT_PCT', 'OREB', 'DREB', 'REB', 'AST',
                  'STL', 'BLK', 'TOV', 'PF', 'PTS'}
METHODS = ('pearson', 'spearman', 'significance', 'vif', 'mutual_information',
           'random_forest', 'lasso')
METHOD_LABELS = {
    'pearson': 'Correlação de Pearson', 'spearman': 'Correlação de Spearman',
    'significance': 'Significância estatística (OLS)', 'vif': 'VIF',
    'mutual_information': 'Informação mútua',
    'random_forest': 'Random Forest Feature Importance', 'lasso': 'LASSO (L1)',
}
CRITERIA = {
    'pearson': 'Ordena pelo valor absoluto de r; sinal e p-valor são exibidos. Mede associação linear.',
    'spearman': 'Ordena pelo valor absoluto de rho; sinal e p-valor são exibidos. Mede associação monotônica por postos.',
    'significance': 'Regressão OLS múltipla: ordena por p-valor t bilateral de cada coeficiente padronizado, condicionado às demais candidatas; considera evidência exploratória a 5%.',
    'vif': 'VIF = 1/(1-R²) ao explicar cada candidata pelas demais. Menor VIF tem melhor posição; VIF ≥ 5 é alerta e ≥ 10 é alto. Não mede relação com o alvo.',
    'mutual_information': 'Ordena pela estimativa não negativa de informação mútua; captura dependências não lineares, mas depende da amostra e do estimador.',
    'random_forest': 'Ordena por importância de impureza (redução de erro) de RandomForestRegressor. Importâncias somam 1 e podem favorecer variáveis correlacionadas.',
    'lasso': 'Ordena por |coeficiente| após padronização e seleção de alpha por validação cruzada. Coeficiente zero significa não selecionada neste ajuste.',
}


def eligible_features(columns, target):
    """Candidate box-score variables; omit IDs, outcomes, target and direct arithmetic leakage."""
    blocked = set(IDENTIFIER_COLUMNS) | set(OUTCOME_COLUMNS) | {target}
    # Exact score identities in this CSV make these post-game variables direct leakage.
    blocked.update({'FGM', 'FG3M', 'FTM'} if target == 'PTS' else ())
    blocked.update({'OREB', 'DREB'} if target == 'REB' else ())
    return sorted((set(columns) & METRIC_COLUMNS) - blocked)


def _safe_float(value):
    return float(value) if value is not None and np.isfinite(value) else None


class FeatureSelectionAnalysis:
    """Calculate method rankings and quality warnings for a team/target pair."""

    def __init__(self, raw):
        self.raw = raw.copy(deep=True)

    @lru_cache(maxsize=256)
    def report(self, team, target, hybrid_methods=None):
        if team not in set(self.raw[TEAM_COLUMN].dropna().astype(str)):
            raise ValueError('Time inválido.')
        if target not in TARGETS:
            raise ValueError('Alvo inválido.')
        requested_methods = METHODS if hybrid_methods is None else tuple(hybrid_methods)
        invalid_methods = set(requested_methods) - set(METHODS)
        if invalid_methods:
            raise ValueError('Há métodos inválidos para compor o ranking híbrido.')
        selected_hybrid_methods = tuple(method for method in METHODS if method in requested_methods)
        if not selected_hybrid_methods:
            raise ValueError('Selecione pelo menos um método para o ranking híbrido.')
        columns = eligible_features(self.raw.columns, target)
        frame = self.raw.loc[self.raw[TEAM_COLUMN].eq(team), [target, *columns]].copy()
        frame = frame.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
        missing_target = int(frame[target].isna().sum())
        frame = frame.dropna(subset=[target])
        # Impute candidate missing values with the team's median; retain an audit count.
        missing_by_feature = frame[columns].isna().sum().astype(int).to_dict()
        frame[columns] = frame[columns].fillna(frame[columns].median())
        frame = frame.loc[:, [target, *[c for c in columns if frame[c].nunique(dropna=True) > 1]]]
        features = [c for c in columns if c in frame.columns]
        if len(frame) < 5 or not features:
            raise ValueError('A amostra válida ou as variáveis independentes são insuficientes.')
        y = frame[target].to_numpy(dtype=float)
        x_frame = frame[features]
        x = x_frame.to_numpy(dtype=float)
        n = len(frame)

        pearson, spearman, significance = [], [], []
        # Partial OLS tests estimate each feature's contribution conditional on all
        # other candidates; this is distinct from Pearson's bivariate p-value.
        design = np.column_stack([np.ones(n), StandardScaler().fit_transform(x)])
        design_rank = int(np.linalg.matrix_rank(design))
        degrees_freedom = n - design_rank
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = y - design @ beta
        full_sse = float(residual @ residual)
        for name in features:
            values = x_frame[name].to_numpy(dtype=float)
            if np.std(values) == 0 or np.std(y) == 0:
                p_r = p_p = rho = p_s = None
            else:
                r, p_r = pearsonr(values, y)
                rho, p_s = spearmanr(values, y)
                p_r, p_s = _safe_float(p_r), _safe_float(p_s)
                r, rho = _safe_float(r), _safe_float(rho)
                p_p = p_r
            base = {'variavel': name, 'pearson_r': r if np.std(values) and np.std(y) else None,
                    'spearman_rho': rho if np.std(values) and np.std(y) else None,
                    'p_value_pearson': p_p, 'p_value_spearman': p_s}
            pearson.append({**base, 'score': abs(base['pearson_r']) if base['pearson_r'] is not None else 0})
            spearman.append({**base, 'score': abs(base['spearman_rho']) if base['spearman_rho'] is not None else 0})
            column_index = features.index(name) + 1
            reduced_features = [candidate for candidate in features if candidate != name]
            reduced_design = np.column_stack([np.ones(n), StandardScaler().fit_transform(x_frame[reduced_features])]) if reduced_features else np.ones((n, 1))
            reduced_rank = int(np.linalg.matrix_rank(reduced_design))
            added_df = design_rank - reduced_rank
            reduced_residual = y - reduced_design @ np.linalg.lstsq(reduced_design, y, rcond=None)[0]
            reduced_sse = float(reduced_residual @ reduced_residual)
            if added_df == 0:
                # A redundant variable contributes no independent dimension.
                partial_p = 1.0
                conditional_beta = None
            elif degrees_freedom > 0 and full_sse > 0:
                f_value = max(0.0, (reduced_sse - full_sse) / added_df) / (full_sse / degrees_freedom)
                partial_p = _safe_float(f_distribution.sf(f_value, added_df, degrees_freedom))
                conditional_beta = _safe_float(beta[column_index]) if added_df == 1 else None
            else:
                partial_p = None
                conditional_beta = None
            significance.append({**base, 'score': partial_p if partial_p is not None else 1.0,
                                 'beta_padronizado': conditional_beta,
                                 'p_value_condicional': partial_p,
                                 'significant': bool(partial_p is not None and partial_p < .05)})

        vif_rows = []
        for name in features:
            others = [c for c in features if c != name]
            if not others:
                vif = 1.0
            else:
                model = LinearRegression().fit(x_frame[others], x_frame[name])
                r2 = float(model.score(x_frame[others], x_frame[name]))
                vif = float('inf') if r2 >= 1 - 1e-12 else max(1.0, 1.0 / (1.0 - r2))
            vif_rows.append({'variavel': name, 'vif': _safe_float(vif),
                             'score': _safe_float(vif) if np.isfinite(vif) else 1e12,
                             'alerta': 'alto' if vif >= 10 else 'moderado' if vif >= 5 else 'baixo'})

        mi = mutual_info_regression(x, y, random_state=42)
        mi_rows = [{'variavel': name, 'score': float(score), 'informacao_mutua': float(score)}
                   for name, score in zip(features, mi)]
        forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                       random_state=42, n_jobs=1)
        forest.fit(x, y)
        rf_rows = [{'variavel': name, 'score': float(score), 'importancia': float(score)}
                   for name, score in zip(features, forest.feature_importances_)]
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x)
        centered_y = y - y.mean()
        alpha_max = float(np.max(np.abs(x_scaled.T @ centered_y)) / n)
        alpha_max = alpha_max if alpha_max > 0 else 1.0
        alpha_grid = np.geomspace(alpha_max, alpha_max * 1e-3, num=100)
        lasso = LassoCV(cv=min(5, n), random_state=42, max_iter=20000,
                        alphas=alpha_grid).fit(x_scaled, y)
        lasso_rows = [{'variavel': name, 'score': abs(float(coef)), 'coeficiente': float(coef),
                       'selecionada': bool(abs(coef) > 1e-10)}
                      for name, coef in zip(features, lasso.coef_)]

        ranked_vif = self._rank(vif_rows, 'score', reverse=False)
        for row in ranked_vif:
            row['score'] = row['vif']
        rankings = {
            'pearson': self._rank(pearson, 'score', reverse=True),
            'spearman': self._rank(spearman, 'score', reverse=True),
            'significance': self._rank(significance, 'score', reverse=False),
            'vif': ranked_vif,
            'mutual_information': self._rank(mi_rows, 'score', reverse=True),
            'random_forest': self._rank(rf_rows, 'score', reverse=True),
            'lasso': self._rank(lasso_rows, 'score', reverse=True),
        }
        # Borda mean rank: equal weight per method; VIF is explicitly a redundancy penalty.
        ranks = {method: {row['variavel']: row['ranking'] for row in rows}
                 for method, rows in rankings.items()}
        hybrid = []
        for name in features:
            component_ranks = {method: ranks[method][name] for method in selected_hybrid_methods}
            hybrid.append({'variavel': name, 'score': float(np.mean(list(component_ranks.values()))),
                           'rankings_metodos': component_ranks})
        rankings['hybrid'] = self._rank(hybrid, 'score', reverse=False)

        stats = self._diagnostics(frame, target, features, missing_by_feature, missing_target)
        stats['estabilidade_temporal'] = self._temporal_stability(team, target, columns)
        source_dates = pd.to_datetime(self.raw['GAME_DATE'], errors='coerce')
        team_game_counts = self.raw.groupby(TEAM_COLUMN)['Game_ID'].nunique()
        expected_games = 82
        return {
            'time': team, 'target': target, 'n': n, 'candidatas': features,
            'hybrid_methods': list(selected_hybrid_methods),
            'coverage': {
                'start': source_dates.min().date().isoformat() if source_dates.notna().any() else None,
                'end': source_dates.max().date().isoformat() if source_dates.notna().any() else None,
                'teams': int(team_game_counts.size), 'team_game_rows': int(len(self.raw)),
                'expected_team_game_rows': int(team_game_counts.size * expected_games),
                'missing_team_game_rows': int(max(0, team_game_counts.size * expected_games - len(self.raw))),
                'expected_games_per_team': expected_games,
                'games_for_selected_team': int(team_game_counts.get(team, 0)),
                'selected_team_game_min': int(team_game_counts.min()),
                'selected_team_game_max': int(team_game_counts.max()),
            },
            'methods': [{'id': method, 'nome': METHOD_LABELS[method], 'criterio': CRITERIA[method]}
                        for method in METHODS] + [{'id': 'hybrid', 'nome': 'Ranking híbrido',
                                                   'criterio': 'Média das posições (Borda), com peso igual para os métodos selecionados: ' + ', '.join(METHOD_LABELS[method] for method in selected_hybrid_methods) + '. VIF funciona como penalidade de redundância, não como associação com o alvo.'}],
            'rankings': rankings, 'top': {method: {str(k): rows[:k] for k in (3, 5, 10)}
                                          for method, rows in rankings.items()},
            'diagnostics': stats,
            'methodology': {
                'amostra': 'Registros completos do alvo para o time escolhido; candidatos ausentes são imputados pela mediana do próprio time e contados nos diagnósticos.',
                'interpretacao': 'As medidas são associações de estatísticas finais do mesmo jogo. Não demonstram informação disponível antes da partida nem desempenho preditivo fora da amostra.',
                'cv_lasso': f'{min(5, n)} folds; alpha escolhido pelo erro quadrático médio = {float(lasso.alpha_):.6g}; atributos padronizados; grade de 100 valores logarítmicos; seed 42.',
                'mi_rf': 'Informação mútua e Random Forest usam estimadores determinísticos com seed 42. Importância de floresta é impurity-based.',
                'p_values': 'Pearson e Spearman têm testes bivariados bilaterais. Significância usa teste t bilateral dos coeficientes de OLS múltipla, condicionados às demais candidatas. Não há ajuste por múltiplas comparações; p < 0,05 é exploratório.',
                'hybrid': 'Média dos ranks dos métodos selecionados (Borda); posições menores são melhores. Empates são resolvidos pelo nome da variável.',
                'selecao_versus_reducao': 'Esta entrega seleciona variáveis originais. PCA não é aplicada: ela transforma as variáveis em componentes e, portanto, realiza redução de dimensionalidade, não seleção direta das variáveis originais.',
            },
        }

    @staticmethod
    def _rank(rows, score_key, reverse):
        ordered = sorted(rows, key=lambda r: ((-r[score_key]) if reverse else r[score_key], r['variavel']))
        output = []
        for index, row in enumerate(ordered, start=1):
            output.append({**row, 'ranking': index})
        return output

    @staticmethod
    def _diagnostics(frame, target, features, missing_by_feature, missing_target):
        selected = frame[features]
        correlations = selected.corr().abs()
        redundant = []
        for i, left in enumerate(features):
            for right in features[i + 1:]:
                value = float(correlations.loc[left, right])
                if value >= .9:
                    redundant.append({'variavel_a': left, 'variavel_b': right, 'correlacao_absoluta': value})
        low_variance = []
        outliers = {}
        skewness = {}
        for name in features:
            values = selected[name]
            q1, q3 = values.quantile([.25, .75])
            iqr = q3 - q1
            count = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
            outliers[name] = count
            skewness[name] = _safe_float(values.skew())
            cv = float(values.std(ddof=1) / abs(values.mean())) if values.mean() else None
            if values.nunique() <= 2 or (cv is not None and cv < .05):
                low_variance.append({'variavel': name, 'cv': cv, 'valores_distintos': int(values.nunique())})
        return {
            'n_validos': len(frame), 'ausentes_no_alvo_excluidos': missing_target,
            'ausentes_imputados_por_variavel': {k: v for k, v in missing_by_feature.items() if v},
            'multicolinearidade': redundant, 'vif_thresholds': {'moderado': 5, 'alto': 10},
            'baixa_variabilidade': low_variance, 'outliers_tukey_por_variavel': outliers,
            'assimetria_por_variavel': skewness,
            'escalas_originais': {name: {'min': float(selected[name].min()),
                                         'max': float(selected[name].max()),
                                         'media': float(selected[name].mean()),
                                         'desvio': float(selected[name].std(ddof=1))}
                                  for name in features},
            'escala_metodos': 'Pearson, Spearman, VIF e Random Forest não exigem escala comum para seu critério. OLS e LASSO usam preditores padronizados; MI usa estimador contínuo sensível à amostra. Os limites originais estão nesta tabela para contextualizar unidades.',
            'variaveis_restritas': {
                'identificadores': sorted(IDENTIFIER_COLUMNS),
                'resultados_e_cumulativas': sorted(OUTCOME_COLUMNS),
                'motivo': 'IDs, datas, nomes, WL e estatísticas acumuladas W/L/W_PCT foram removidos dos preditores por não representarem atributos independentes disponíveis antes do jogo.',
                'alvo_pts': 'FGM, FG3M e FTM são excluídas quando PTS é o alvo por identidade aritmética: PTS = 2×FGM + FG3M + FTM.',
                'alvo_reb': 'OREB e DREB são excluídas quando REB é o alvo por identidade aritmética: REB = OREB + DREB.',
                'leakage_restante': 'As demais estatísticas ainda são coletadas ao fim do mesmo jogo; para previsão pré-jogo todas podem vazar informação futura. O conjunto não contém snapshots pré-jogo nem variáveis defasadas.',
                'tratamento': 'Atributos problemáticos são sinalizados e identidades diretas são excluídas; demais estatísticas finais são mantidas para a análise solicitada e interpretadas somente como associação exploratória.',
            },
            'limites': [
                'Amostra de uma temporada/recorte; rankings podem mudar em outra temporada ou com outros times.',
                'Correlação e p-values são bivariados; não estabelecem contribuição independente das demais variáveis.',
                'VIF descreve redundância entre candidatas, não força da associação com o alvo.',
                'Importância de Random Forest pode dividir importância entre atributos correlacionados e não implica causalidade.',
                'LASSO e MI dependem do tamanho da amostra, escala, ruído e configuração do estimador.',
                'Escolher as variáveis e avaliar sua associação na mesma amostra gera viés de seleção; as posições precisam ser reavaliadas em dados futuros.',
                'Outliers, assimetria e baixa variabilidade são relatados, não removidos automaticamente.',
                'Seleção feita na mesma amostra não mede generalização; seria necessária validação temporal e dados pré-jogo para afirmar capacidade preditiva.',
            ],
        }

    def _temporal_stability(self, team, target, candidates):
        """Compare absolute Pearson ranks across chronological halves for instability signals."""
        source = self.raw.loc[self.raw[TEAM_COLUMN].eq(team), ['GAME_DATE', target, *candidates]].copy()
        source['__date'] = pd.to_datetime(self.raw.loc[source.index, 'GAME_DATE'], errors='coerce')
        source[target] = pd.to_numeric(source[target], errors='coerce')
        source = source.dropna(subset=[target, '__date']).sort_values('__date')
        if len(source) < 10:
            return {'available': False, 'reason': 'Menos de dez observações datadas para formar dois períodos.'}
        halves = (source.iloc[:len(source)//2].copy(), source.iloc[len(source)//2:].copy())
        scores = []
        for half in halves:
            matrix = half[list(candidates)].apply(pd.to_numeric, errors='coerce')
            matrix = matrix.fillna(matrix.median())
            values = {}
            for name in candidates:
                if matrix[name].nunique() < 2 or half[target].nunique() < 2:
                    values[name] = 0.0
                else:
                    values[name] = abs(float(matrix[name].corr(half[target])))
            scores.append(values)
        ranked = [{name: index for index, (name, _) in enumerate(
            sorted(score.items(), key=lambda item: (-item[1], item[0])), start=1)} for score in scores]
        first_top = set(sorted(scores[0], key=lambda name: (-scores[0][name], name))[:5])
        second_top = set(sorted(scores[1], key=lambda name: (-scores[1][name], name))[:5])
        return {
            'available': True, 'method': 'Estabilidade temporal indicativa do ranking de Pearson absoluto',
            'periods': [
                {'start': half['__date'].min().date().isoformat(),
                 'end': half['__date'].max().date().isoformat(), 'n': len(half)}
                for half in halves
            ],
            'spearman_between_ranks': _safe_float(spearmanr(
                [ranked[0][name] for name in candidates],
                [ranked[1][name] for name in candidates]).statistic),
            'top5_overlap': len(first_top & second_top),
            'top5_first': sorted(first_top), 'top5_second': sorted(second_top),
            'by_feature': [
                {'variavel': name, 'pearson_abs_first': scores[0][name],
                 'pearson_abs_second': scores[1][name],
                 'rank_first': ranked[0][name], 'rank_second': ranked[1][name],
                 'rank_change': abs(ranked[0][name] - ranked[1][name])}
                for name in sorted(candidates, key=lambda name: (ranked[0][name], name))
            ],
            'caution': 'Divisão cronológica em duas metades como diagnóstico descritivo; cada metade é pequena e usa resultados pós-jogo. Não substitui validação preditiva temporal.',
        }
