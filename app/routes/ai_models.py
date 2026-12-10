"""
AI Models API Routes & Defense System
======================================
Comprehensive endpoints for AI model selection, performance tracking,
and intelligent threat defense with explainable reasoning.

Supports multiple AI platforms:
- Local ML: XGBoost, LSTM, GNN, Autoencoder, Ensemble
- Cloud AI: ChatGPT-4/5, Google Gemini, Claude, Raptor
"""

from flask import Blueprint, jsonify, request, render_template, current_app
from flask_login import login_required, current_user
from app.models.database import db, Alert
from sqlalchemy import func
from pathlib import Path
import json
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

ai_models_bp = Blueprint('ai_models', __name__)

# AI Models Configuration - Metadata without fabricated accuracies/latencies
AI_MODELS_CONFIG = {
    'xgboost': {
        'name': 'XGBoost (Multiclass)',
        'icon': '🚀',
        'color': '#FF6B6B',
        'provider': 'Local',
        'eval_key': 'xgboost_multiclass',
        'component_key': 'xgboost_multiclass',
        'experimental': False,
        'description': 'Gradient boosting classifier trained on CICIDS2017 (15 classes)',
        'speed_rating': 9,
        'cost_rating': 10,
        'context_window': 0,
        'best_for': ['DDoS Detection', 'Port Scan', 'Brute Force', 'Fast Classification'],
        'strengths': ['Fast inference', 'Low resource usage', '15-class classification']
    },
    'xgboost_binary': {
        'name': 'XGBoost (Binary)',
        'icon': '🛡️',
        'color': '#FF8E53',
        'provider': 'Local',
        'eval_key': 'xgboost_binary',
        'component_key': 'xgboost_binary',
        'experimental': False,
        'description': 'Binary gradient boosting classifier (BENIGN vs ATTACK)',
        'speed_rating': 9,
        'cost_rating': 10,
        'context_window': 0,
        'best_for': ['Binary Intrusion Triage', 'Low-FPR Filtering'],
        'strengths': ['High binary recall', 'Low false positive rate']
    },
    'autoencoder': {
        'name': 'Autoencoder',
        'icon': '🎯',
        'color': '#FFA07A',
        'provider': 'Local',
        'eval_key': 'autoencoder',
        'component_key': 'autoencoder',
        'experimental': False,
        'description': 'Deep autoencoder for unsupervised anomaly detection in network traffic',
        'speed_rating': 9,
        'cost_rating': 10,
        'context_window': 0,
        'best_for': ['Zero-day Detection', 'Anomaly Detection', 'Unknown Threats'],
        'strengths': ['Unsupervised learning', 'Benign-only training']
    },
    'ensemble': {
        'name': 'Hybrid Ensemble Model',
        'icon': '⚡',
        'color': '#98D8C8',
        'provider': 'Local',
        'eval_key': 'hybrid_ensemble',
        'component_key': 'ensemble',
        'experimental': False,
        'description': 'Validation-tuned hybrid ensemble of local evaluated models',
        'speed_rating': 7,
        'cost_rating': 10,
        'context_window': 0,
        'best_for': ['Critical Threats', 'Production Defense'],
        'strengths': ['Multi-model consensus', 'Validation-tuned threshold']
    },
    'lstm': {
        'name': 'LSTM Neural Network (Experimental)',
        'icon': '🧠',
        'color': '#4ECDC4',
        'provider': 'Local',
        'eval_key': None,
        'component_key': None,
        'experimental': True,
        'description': 'Experimental / Not Evaluated sequence model',
        'speed_rating': 0,
        'cost_rating': 10,
        'context_window': 0,
        'best_for': ['Sequence Analysis (Experimental)'],
        'strengths': ['Not evaluated in Phase 3']
    },
    'gnn': {
        'name': 'Graph Neural Network (Experimental)',
        'icon': '🔗',
        'color': '#45B7D1',
        'provider': 'Local',
        'eval_key': None,
        'component_key': None,
        'experimental': True,
        'description': 'Experimental / Not Evaluated graph topology model',
        'speed_rating': 0,
        'cost_rating': 10,
        'context_window': 0,
        'best_for': ['Graph Topology (Experimental)'],
        'strengths': ['Not evaluated in Phase 3']
    },
    'chatgpt': {
        'name': 'GPT-4 Turbo (Experimental)',
        'icon': '💬',
        'color': '#10A37F',
        'provider': 'OpenAI',
        'eval_key': None,
        'component_key': None,
        'experimental': True,
        'description': 'Experimental / Not Evaluated cloud LLM integration',
        'speed_rating': 0,
        'cost_rating': 5,
        'context_window': 128000,
        'best_for': ['Report Summarization (Experimental)'],
        'strengths': ['Not evaluated on CICIDS2017']
    },
    'gemini': {
        'name': 'Google Gemini Pro (Experimental)',
        'icon': '🌟',
        'color': '#4285F4',
        'provider': 'Google',
        'eval_key': None,
        'component_key': None,
        'experimental': True,
        'description': 'Experimental / Not Evaluated cloud LLM integration',
        'speed_rating': 0,
        'cost_rating': 6,
        'context_window': 32000,
        'best_for': ['Log Summarization (Experimental)'],
        'strengths': ['Not evaluated on CICIDS2017']
    },
    'claude': {
        'name': 'Claude 3 Opus (Experimental)',
        'icon': '🤖',
        'color': '#CC785C',
        'provider': 'Anthropic',
        'eval_key': None,
        'component_key': None,
        'experimental': True,
        'description': 'Experimental / Not Evaluated cloud LLM integration',
        'speed_rating': 0,
        'cost_rating': 4,
        'context_window': 200000,
        'best_for': ['Security Auditing (Experimental)'],
        'strengths': ['Not evaluated on CICIDS2017']
    }
}


def _load_evaluation_report():
    """Load offline evaluation report from ModelManager or reports/evaluation_report.json."""
    try:
        mm = current_app.extensions.get('model_manager')
        if mm is not None and getattr(mm, 'evaluation_report', None):
            return mm.evaluation_report
    except Exception:
        pass
    report_path = current_app.config.get(
        'EVALUATION_REPORT_PATH',
        Path(current_app.root_path).parent / 'reports' / 'evaluation_report.json'
    )
    try:
        path = Path(report_path)
        if path.exists():
            return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        pass
    return {}


def _get_component_statuses():
    """Get live component availability from ModelManager."""
    try:
        mm = current_app.extensions.get('model_manager')
        if mm is not None:
            return mm.get_status().get('components', {})
    except Exception:
        pass
    return {}


def get_all_ai_models():
    """Get all AI models enriched with offline evaluation metrics and live ModelManager status."""
    eval_models = _load_evaluation_report().get('models', {})
    component_statuses = _get_component_statuses()

    models_list = []
    for model_id, model_config in AI_MODELS_CONFIG.items():
        entry = dict(model_config)
        eval_key = entry.get('eval_key')
        comp_key = entry.get('component_key')

        if entry.get('experimental'):
            entry['accuracy'] = None
            entry['latency'] = None
            entry['accuracy_rating'] = 0
            entry['status'] = 'Experimental / Not Evaluated'
            entry['evaluated'] = False
        else:
            eval_data = eval_models.get(eval_key, {}) if eval_key else {}
            acc = eval_data.get('accuracy')
            entry['accuracy'] = round(float(acc), 4) if isinstance(acc, (int, float)) else None
            entry['latency'] = None
            entry['accuracy_rating'] = int(round(acc * 10)) if isinstance(acc, (int, float)) else 0
            entry['evaluated'] = bool(eval_data)
            comp_info = component_statuses.get(comp_key, {}) if comp_key else {}
            entry['status'] = 'Active' if comp_info.get('status') == 'available' else 'Unavailable'

        models_list.append({
            'id': model_id,
            **entry
        })
    return models_list


@ai_models_bp.route('/ai-models')
@login_required
def ai_models_page():
    """AI Models dashboard page."""
    models = get_all_ai_models()
    eval_models = _load_evaluation_report().get('models', {})

    try:
        threats_blocked = Alert.query.count()
    except Exception:
        threats_blocked = 0

    ens_acc = eval_models.get('hybrid_ensemble', {}).get('accuracy')
    accuracy_display = f"{ens_acc * 100:.2f}%" if isinstance(ens_acc, (int, float)) else 'N/A'

    stats = {
        'threats_blocked': threats_blocked,
        'avg_response': 'N/A',
        'accuracy': accuracy_display
    }

    return render_template('ai_models.html', models=models, stats=stats)



@ai_models_bp.route('/api/ai-models/')
@login_required
def list_models():
    """List all available AI models."""
    models = get_all_ai_models()
    return jsonify({
        'status': 'success',
        'count': len(models),
        'models': models
    })


@ai_models_bp.route('/api/ai-models/<model_id>')
@login_required
def get_model(model_id):
    """Get details for a specific model."""
    if model_id not in AI_MODELS_CONFIG:
        return jsonify({
            'status': 'error',
            'message': f'Model {model_id} not found'
        }), 404
    
    models_by_id = {m['id']: m for m in get_all_ai_models()}
    model_config = models_by_id[model_id]
    return jsonify({
        'status': 'success',
        'model': model_config
    })


@ai_models_bp.route('/api/ai-models/active')
@login_required
def get_active_models():
    """Get currently active AI models for threat defense."""
    active_models = {
        'primary': 'ensemble',
        'binary': 'xgboost_binary',
        'anomaly': 'autoencoder',
        'fast': 'xgboost'
    }
    models_by_id = {m['id']: m for m in get_all_ai_models()}

    result = []
    for role, model_id in active_models.items():
        if model_id in models_by_id:
            model = models_by_id[model_id]
            result.append({
                'role': role,
                'id': model_id,
                'name': model['name'],
                'icon': model['icon'],
                'accuracy': model['accuracy'],
                'status': model['status']
            })

    return jsonify({
        'status': 'success',
        'active_models': result,
        'ensemble_enabled': models_by_id.get('ensemble', {}).get('status') == 'Active'
    })


@ai_models_bp.route('/api/ai-models/performance')
@login_required
def get_model_performance():
    """Get performance metrics for all models."""
    performance = {}
    for model in get_all_ai_models():
        performance[model['id']] = {
            'name': model['name'],
            'accuracy': model['accuracy'],
            'latency_ms': model['latency'],
            'experimental': model['experimental'],
            'status': model['status']
        }

    return jsonify({
        'status': 'success',
        'models': performance
    })


@ai_models_bp.route('/api/ai-models/statistics')
@login_required
def get_model_statistics():
    """Get overall model statistics from evaluated models."""
    models = get_all_ai_models()
    evaluated = [m for m in models if m['evaluated'] and m['accuracy'] is not None]
    avg_accuracy = (
        round(sum(m['accuracy'] for m in evaluated) / len(evaluated), 4)
        if evaluated else None
    )
    ens_acc = next((m['accuracy'] for m in evaluated if m['id'] == 'ensemble'), None)

    return jsonify({
        'status': 'success',
        'statistics': {
            'total_models': len(models),
            'evaluated_models': len(evaluated),
            'average_accuracy': avg_accuracy,
            'ensemble_accuracy': ens_acc,
            'active_defense': 'Hybrid Ensemble'
        }
    })


# Legacy routes removed - using local AI_MODELS_CONFIG instead
