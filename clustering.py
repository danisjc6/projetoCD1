"""Agrupamentos reproduzíveis sobre o CSV original, sem alterar seus registros."""
from functools import lru_cache
from threading import RLock
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analytics import METRICS, TEAMS

ALGORITHMS = {
    'kmeans': 'K-Means', 'hierarchical': 'Hierárquico (Ward)',
    'dbscan': 'DBSCAN', 'gmm': 'Gaussian Mixture Model',
    'spectral': 'Spectral Clustering',
}
SCOPES = {
    'group': 'Partidas · Lakers e Nuggets',
    'games': 'Partidas · todas as equipes',
    'teams': 'Perfis médios · todas as equipes',
}
FEATURES = list(METRICS)
SEED = 42


def evaluate_labels(x, labels):
    """Ruído não é um cluster; silhueta usa apenas observações atribuídas."""
    assigned = labels >= 0
    count = int(assigned.sum())
    n_clusters = len(np.unique(labels[assigned]))
    reason = None
    if n_clusters < 2:
        reason = 'Silhueta indefinida: são necessários pelo menos dois clusters sem contar o ruído.'
    elif n_clusters >= count:
        reason = 'Silhueta indefinida: cada observação atribuída forma seu próprio cluster.'
    score = float(silhouette_score(x[assigned], labels[assigned])) if reason is None else None
    return {'silhouette': score, 'silhouette_reason': reason, 'clusters': n_clusters,
            'assigned': count, 'noise': int(len(labels) - count), 'coverage': count / len(labels)}


def summary_stats(frame):
    result = {}
    for metric in FEATURES:
        x = frame[metric]
        q1, q3 = x.quantile([.25, .75])
        result[metric] = {'mean': float(x.mean()), 'median': float(x.median()),
                          'std': float(x.std(ddof=1)) if len(x) > 1 else None,
                          'q1': float(q1), 'q3': float(q3), 'iqr': float(q3 - q1),
                          'min': float(x.min()), 'max': float(x.max())}
    return result


class ClusteringAnalysis:
    def __init__(self, raw):
        self.raw = raw.copy(deep=True)
        self.lock = RLock()

    @lru_cache(maxsize=3)
    def prepare(self, scope):
        if scope not in SCOPES:
            raise ValueError('Escopo inválido.')
        source = self.raw
        if scope == 'group':
            source = source.loc[source.TEAM_NAME.isin(TEAMS)]
        frame = source.copy()
        frame[FEATURES] = frame[FEATURES].apply(pd.to_numeric, errors='coerce')
        valid = np.isfinite(frame[FEATURES]).all(axis=1) & frame.TEAM_NAME.notna()
        excluded = int((~valid).sum())
        frame = frame.loc[valid].copy()
        frame['GAME_DATE'] = pd.to_datetime(frame.GAME_DATE, errors='coerce')
        games = frame.sort_values(['GAME_DATE', 'TEAM_NAME', 'Game_ID']).reset_index(drop=True)
        if scope == 'teams':
            frame = games.groupby('TEAM_NAME', sort=True)[FEATURES].mean().reset_index()
            frame['games'] = frame.TEAM_NAME.map(games.groupby('TEAM_NAME').size())
        else:
            frame = games.copy()
            frame['games'] = 1
        if len(frame) < 5:
            raise ValueError('São necessárias pelo menos cinco observações válidas para comparar K = 2, 3 e 4.')
        scaler = StandardScaler()
        x = scaler.fit_transform(frame[FEATURES])
        if np.unique(x, axis=0).shape[0] < 4:
            raise ValueError('São necessários pelo menos quatro perfis distintos nas sete variáveis.')
        return frame, games, x, scaler, {
            'scope': scope, 'scope_label': SCOPES[scope], 'observations': len(frame),
            'games': len(games), 'teams': sorted(games.TEAM_NAME.unique().tolist()),
            'unit': 'equipes' if scope == 'teams' else 'registros de equipe por jogo',
            'excluded': excluded, 'invalid_dates': int(games.GAME_DATE.isna().sum()),
            'start': games.GAME_DATE.min(), 'end': games.GAME_DATE.max(),
            'means': dict(zip(FEATURES, scaler.mean_)),
            'scales': dict(zip(FEATURES, scaler.scale_)),
        }

    def fit(self, scope, algorithm, k=3, eps=1.5, min_samples=5):
        # Evita refazer o mesmo modelo ao mudar apenas os gráficos/filtros.
        if scope not in SCOPES or algorithm not in ALGORITHMS:
            raise ValueError('Escopo ou algoritmo inválido.')
        if k not in (2, 3, 4):
            raise ValueError('K deve ser 2, 3 ou 4.')
        if not np.isfinite(eps) or not .1 <= eps <= 10:
            raise ValueError('eps deve estar entre 0,1 e 10.')
        if not 2 <= min_samples <= 50:
            raise ValueError('min_samples deve estar entre 2 e 50.')
        with self.lock, threadpool_limits(limits=1):
            return self._fit(scope, algorithm, 0 if algorithm == 'dbscan' else k,
                             float(eps) if algorithm == 'dbscan' else 0.,
                             min_samples if algorithm == 'dbscan' else 0)

    @lru_cache(maxsize=64)
    def _fit(self, scope, algorithm, k, eps, min_samples):
        _, _, x, _, _ = self.prepare(scope)
        if algorithm == 'kmeans':
            params = dict(n_clusters=k, init='k-means++', n_init=20,
                          random_state=SEED, max_iter=300, tol=1e-4)
            model = KMeans(**params)
        elif algorithm == 'hierarchical':
            params = dict(n_clusters=k, linkage='ward', metric='euclidean')
            model = AgglomerativeClustering(**params)
        elif algorithm == 'dbscan':
            params = dict(eps=eps, min_samples=min_samples, metric='euclidean')
            model = DBSCAN(**params)
        elif algorithm == 'gmm':
            params = dict(n_components=k, covariance_type='diag', n_init=10,
                          init_params='kmeans', random_state=SEED, max_iter=300, reg_covar=1e-6)
            model = GaussianMixture(**params)
        else:
            params = dict(n_clusters=k, affinity='nearest_neighbors',
                          n_neighbors=min(10, len(x) - 1), assign_labels='kmeans',
                          n_init=20, random_state=SEED, eigen_solver='arpack')
            model = SpectralClustering(**params)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            original = model.fit_predict(x)
        # Numeração estável, ordenada pela média de PTS; não implica correspondência entre modelos.
        ids = sorted(set(original) - {-1}, key=lambda c: (x[original == c, 0].mean(), c))
        mapping = {old: new for new, old in enumerate(ids)}
        labels = np.array([mapping.get(int(c), -1) for c in original])
        result = {'algorithm': algorithm, 'name': ALGORITHMS[algorithm],
                  'k': k if k else None, 'eps': eps if algorithm == 'dbscan' else None,
                  'min_samples': min_samples if algorithm == 'dbscan' else None,
                  'params': params, 'labels': labels,
                  'warnings': list(dict.fromkeys(str(w.message) for w in caught)),
                  **evaluate_labels(x, labels)}
        result['inertia'] = float(model.inertia_) if algorithm == 'kmeans' else None
        result['bic'] = float(model.bic(x)) if algorithm == 'gmm' else None
        result['aic'] = float(model.aic(x)) if algorithm == 'gmm' else None
        result['converged'] = bool(model.converged_) if algorithm == 'gmm' else None
        result['iterations'] = int(model.n_iter_) if hasattr(model, 'n_iter_') else None
        result['confidence'] = model.predict_proba(x).max(axis=1) if algorithm == 'gmm' else None
        return result

    def report(self, scope, algorithm, k=3, eps=1.5, min_samples=5):
        result = self.fit(scope, algorithm, k, eps, min_samples)
        frame, games, x, scaler, metadata = self.prepare(scope)
        labels = result['labels']
        rows = []
        for i, row in frame.iterrows():
            item = {'team': row.TEAM_NAME, 'cluster': int(labels[i]), 'games': int(row.games),
                    **{m: float(row[m]) for m in FEATURES}}
            if scope != 'teams':
                item.update(id=str(row.Game_ID), date=row.GAME_DATE,
                            matchup=str(row.MATCHUP), win=int(row.WL) if pd.notna(row.WL) else None)
            if result['confidence'] is not None:
                item['confidence'] = float(result['confidence'][i])
            rows.append(item)
        profiles = []
        for cluster in sorted(set(labels)):
            mask = labels == cluster
            sub = frame.loc[mask]
            z = x[mask].mean(axis=0)
            profiles.append({'cluster': int(cluster), 'size': int(mask.sum()),
                             'means': sub[FEATURES].mean().to_dict(),
                             'standardized': dict(zip(FEATURES, z)),
                             'balance_distance': float(np.sqrt(np.mean(z ** 2))),
                             'stats': summary_stats(sub),
                             'teams': sub.TEAM_NAME.value_counts().to_dict()})
        clusters = [p for p in profiles if p['cluster'] >= 0]
        highlights = {}
        for metric in FEATURES:
            maximum = max((p['means'][metric] for p in clusters), default=None)
            highlights[metric] = [p['cluster'] for p in clusters
                                  if np.isclose(p['means'][metric], maximum)]
        distance = min((p['balance_distance'] for p in clusters), default=None)
        balanced = [p['cluster'] for p in clusters if np.isclose(p['balance_distance'], distance)]
        team_means = games.groupby('TEAM_NAME', sort=True)[FEATURES].mean()
        team_z = scaler.transform(team_means)
        team_rows = []
        for i, (team, means) in enumerate(team_means.iterrows()):
            mask = frame.TEAM_NAME.eq(team).to_numpy()
            counts = pd.Series(labels[mask]).value_counts().sort_index()
            distances = np.linalg.norm(team_z - team_z[i], axis=1)
            nearest = sorted((j for j in range(len(team_z)) if j != i), key=lambda j: distances[j])[:3]
            offensive = [FEATURES.index(m) for m in ['PTS', 'AST', 'FG3M']]
            offense_distances = np.linalg.norm(team_z[:, offensive] - team_z[i, offensive], axis=1)
            offensive_nearest = sorted((j for j in range(len(team_z)) if j != i),
                                       key=lambda j: offense_distances[j])[:3]
            team_games = games.loc[games.TEAM_NAME.eq(team)]
            correlation = team_games.PTS.corr(team_games.AST) if team_games.PTS.nunique() > 1 and team_games.AST.nunique() > 1 else None
            team_rows.append({'team': team, 'games': len(team_games), 'means': means.to_dict(),
                              'distribution': {str(c): int(n) for c, n in counts.items()},
                              'pts_ast_correlation': correlation,
                              'nearest': [{'team': team_means.index[j], 'distance': float(distances[j])} for j in nearest],
                              'offensive_nearest': [{'team': team_means.index[j], 'distance': float(offense_distances[j])} for j in offensive_nearest]})
        # No modo equipes a evolução usa os jogos reais e o cluster FIXO do perfil médio.
        timeline = []
        if scope == 'teams':
            team_clusters = dict(zip(frame.TEAM_NAME, labels))
            dated = games.dropna(subset=['GAME_DATE']).copy()
            dated['month'] = dated.GAME_DATE.dt.strftime('%Y-%m')
            for (team, month), sub in dated.groupby(['TEAM_NAME', 'month']):
                timeline.append({'team': team, 'month': month, 'cluster': int(team_clusters[team]),
                                 'games': len(sub), **sub[FEATURES].mean().to_dict()})
        correlation = frame.PTS.corr(frame.AST) if frame.PTS.nunique() > 1 and frame.AST.nunique() > 1 else None
        rebound_teams = team_means.index[(team_means.REB > team_means.REB.mean()) &
                                       (team_means.PTS <= team_means.PTS.mean())].tolist()
        public = {key: value for key, value in result.items() if key not in ('labels', 'confidence')}
        return {**public, 'metadata': metadata, 'rows': rows, 'profiles': profiles,
                'highlights': highlights, 'balanced': balanced,
                'balanced_distance': distance, 'team_profiles': team_rows, 'timeline': timeline,
                'pts_ast_correlation': correlation, 'rebound_without_high_points': rebound_teams,
                'interpretation': self.interpret(clusters, highlights, balanced, distance, correlation, scope)}

    @staticmethod
    def interpret(clusters, highlights, balanced, distance, correlation, scope):
        unit = 'perfis médios das equipes' if scope == 'teams' else 'partidas'
        if not clusters:
            return ['Todos os registros foram marcados como ruído. Não há clusters para interpretar; ajuste eps ou min_samples.']
        texts = []
        meanings = {'PTS': 'produção ofensiva em pontos', 'AST': 'distribuição de bola (assistências)',
                    'REB': 'volume de rebotes', 'FG3M': 'cestas de longa distância convertidas',
                    'PF': 'faltas cometidas', 'STL': 'roubos de bola', 'BLK': 'tocos'}
        for metric, meaning in meanings.items():
            names = ', '.join(str(c + 1) for c in highlights[metric])
            value = max(p['means'][metric] for p in clusters)
            texts.append(f'Cluster(s) {names}: maior média de {meaning}, {value:.2f} por jogo. '
                         f'A comparação usa médias dos {unit}, evitando favorecer grupos maiores.')
        names = ', '.join(str(c + 1) for c in balanced)
        texts.append(f'Perfil relativamente equilibrado: cluster(s) {names}, com distância RMS '
                     f'{distance:.2f} ao perfil médio padronizado. É o mais próximo da média nas sete '
                     'variáveis, não uma medida de qualidade esportiva.' +
                     (' A distância supera 0,50: nenhum grupo está próximo da média por esse critério exploratório.' if distance > .5 else ''))
        offense = [str(p['cluster'] + 1) for p in clusters if p['standardized']['PTS'] > 0 and
                   (p['standardized']['AST'] > 0 or p['standardized']['FG3M'] > 0)]
        defense = [str(p['cluster'] + 1) for p in clusters if p['standardized']['STL'] > 0 and p['standardized']['BLK'] > 0]
        atypical = [str(p['cluster'] + 1) for p in clusters if p['balance_distance'] >= 1]
        texts.append('Perfis ofensivos (PTS e AST ou FG3M acima da média): ' + (', '.join(offense) or 'nenhum') +
                     '. Perfis com STL e BLK acima da média: ' + (', '.join(defense) or 'nenhum') +
                     '. Esses indicadores defensivos não medem eficiência defensiva: faltam pontos sofridos e posses.')
        texts.append('Perfis atípicos (RMS padronizada ≥ 1): ' + (', '.join(atypical) or 'nenhum') +
                     '. Esse limiar é descritivo; extremos e ruído podem ser desempenhos legítimos.')
        if correlation is not None:
            texts.append(f'Pontos × assistências: correlação de Pearson r = {correlation:.2f} entre {unit}. '
                         'Associação não implica causalidade nem que toda partida com muitos pontos tenha muitas assistências. '
                         'Consulte também as correlações por equipe para evitar confundir relações entre e dentro dos times.')
        return texts

    def compare(self, scope, eps=1.5, min_samples=5):
        configurations = []
        models = []
        radii = sorted(set(round(min(10., max(.1, eps * factor)), 4) for factor in (.75, 1., 1.25)))
        for algorithm in ALGORITHMS:
            settings = [(3, radius) for radius in radii] if algorithm == 'dbscan' else [(k, eps) for k in (2, 3, 4)]
            for k, radius in settings:
                result = self.fit(scope, algorithm, k, radius, min_samples)
                models.append(result)
                configurations.append({key: value for key, value in result.items() if key not in ('labels', 'confidence')})
        recommendations = []
        for algorithm in ALGORITHMS:
            candidates = [r for r in configurations if r['algorithm'] == algorithm and
                          r['silhouette'] is not None and r['converged'] is not False and not r['warnings']]
            # DBSCAN: não premiar uma alta silhueta calculada em uma fração pequena da base.
            eligible = [r for r in candidates if r['coverage'] >= .8]
            best = max(eligible, key=lambda r: (r['silhouette'], r['coverage'], -(r['k'] or 0)), default=None)
            recommendations.append({'algorithm': algorithm, 'name': ALGORITHMS[algorithm], 'best': best,
                                    'reason': ('Maior silhueta válida entre configurações sem alertas, com cobertura ≥ 80%; em empate, maior cobertura e menor K.' if best else
                                               'Nenhuma configuração com silhueta válida, convergência, ausência de alertas e cobertura mínima de 80%. Não há escolha automática justificável.')})
        complete = [r for r in configurations if r['silhouette'] is not None and r['coverage'] == 1
                    and r['converged'] is not False and not r['warnings']]
        best = max(complete, key=lambda r: (r['silhouette'], -(r['k'] or 0)), default=None)
        # ARI independe da numeração dos clusters. Compara os métodos na referência K=3.
        reference = [r for r in models if r['k'] == 3 or (r['algorithm'] == 'dbscan' and np.isclose(r['eps'], eps))]
        agreement = []
        for i, a in enumerate(reference):
            for b in reference[i + 1:]:
                mask = (a['labels'] >= 0) & (b['labels'] >= 0)
                valid = mask.sum() > 2 and len(np.unique(a['labels'][mask])) > 1 and len(np.unique(b['labels'][mask])) > 1
                agreement.append({'a': a['name'], 'b': b['name'], 'observations': int(mask.sum()),
                                  'ari': float(adjusted_rand_score(a['labels'][mask], b['labels'][mask])) if valid else None})
        return {'scope': scope, 'configurations': configurations, 'recommendations': recommendations,
                'best': best, 'agreement': agreement,
                'criterion': 'Escolha geral: maior silhueta entre configurações sem alertas e com cobertura de 100%, sobre as mesmas observações e sete variáveis padronizadas. '
                             'Silhuetas de escopos diferentes não são comparáveis. DBSCAN exclui ruído da silhueta: avalie também sua cobertura. '
                             'O limiar de 80% serve apenas à recomendação interna do DBSCAN; a escolha geral exige 100%. '
                             'Silhueta próxima de zero indica sobreposição; uma vencedora numérica não prova grupos naturais ou superioridade esportiva.'}
