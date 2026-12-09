"""Flask blueprint for the independent Project 3 feature-selection report."""
from flask import Blueprint, current_app, jsonify, render_template, request

from feature_selection import FeatureSelectionAnalysis, METHODS, METHOD_LABELS, TARGETS


TARGET_LABELS = {
    'PTS': 'Pontos', 'REB': 'Rebotes totais', 'AST': 'Assistências',
    'STL': 'Roubos de bola', 'BLK': 'Bloqueios', 'PF': 'Faltas pessoais',
    'FG3M': 'Cestas de três convertidas',
}


feature_selection_bp = Blueprint('project_three', __name__)
_analysis = None


def configure_feature_selection(raw):
    global _analysis
    _analysis = FeatureSelectionAnalysis(raw)


@feature_selection_bp.get('/projeto-3')
def project_three():
    if _analysis is None:
        current_app.logger.error('Feature selection service was not configured.')
        return 'Análise do Projeto 3 indisponível.', 503
    teams = sorted(_analysis.raw['TEAM_NAME'].dropna().astype(str).unique())
    return render_template('project_three.html', teams=teams, targets=TARGETS,
                           target_labels=TARGET_LABELS,
                           project_two=False, project_three=True)


@feature_selection_bp.get('/api/feature-selection/options')
def feature_selection_options():
    if _analysis is None:
        return jsonify({'error': 'Análise do Projeto 3 indisponível.'}), 503
    return jsonify({'teams': sorted(_analysis.raw['TEAM_NAME'].dropna().astype(str).unique()),
                    'targets': list(TARGETS),
                    'hybrid_methods': [{'id': method, 'nome': METHOD_LABELS[method]} for method in METHODS]})


@feature_selection_bp.get('/api/feature-selection')
def feature_selection_report():
    if _analysis is None:
        return jsonify({'error': 'Análise do Projeto 3 indisponível.'}), 503
    team = request.args.get('team', '')
    target = request.args.get('target', '')
    method_parameter = request.args.get('hybrid_methods')
    selected_methods = None if method_parameter is None else tuple(
        method.strip() for method in method_parameter.split(',') if method.strip())
    try:
        return jsonify(_analysis.report(team, target, selected_methods))
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
