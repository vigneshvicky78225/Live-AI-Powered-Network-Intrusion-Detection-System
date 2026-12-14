"""
REST API Routes
===============
API endpoints for external integrations and AJAX requests.
"""

from flask import Blueprint, jsonify, request, current_app, render_template
from flask_login import login_required, current_user
from functools import wraps
from datetime import datetime, timedelta, timezone
import hashlib
import json
import time
from typing import Optional

from app import db
from app.models.database import Alert, NetworkFlow, APIKey
from detection.detector import DetectionEngine as IntrusionDetector
from detection.live_ingestion import LiveFlowIngestionService, QueueFullError
from collectors.feature_extractor import FeatureExtractionError
from ml.inference.model_manager import ModelManager
from ml.inference.predictor import ModelPredictor

api_bp = Blueprint('api', __name__)


def _get_model_manager() -> ModelManager:
    """Return the app-scoped ModelManager without reloading per request."""
    manager = current_app.extensions.get('model_manager')
    if manager is None:
        manager = ModelManager()
        if not current_app.config.get('SKIP_MODEL_INIT', False):
            manager.initialize()
        current_app.extensions['model_manager'] = manager
    return manager


def _get_detection_engine(manager: ModelManager) -> IntrusionDetector:
    """Return the app-scoped DetectionEngine backed by ModelManager."""
    engine = current_app.extensions.get('detection_engine')
    if engine is None:
        engine = IntrusionDetector.from_model_manager(manager)
        current_app.extensions['detection_engine'] = engine
    return engine


def _get_predictor(manager: ModelManager) -> ModelPredictor:
    """Return the app-scoped ModelPredictor backed by ModelManager."""
    predictor = current_app.extensions.get('model_predictor')
    if predictor is None:
        predictor = ModelPredictor(model_manager=manager)
        current_app.extensions['model_predictor'] = predictor
    return predictor


def _compute_uptime_seconds() -> float:
    """Compute real process uptime in seconds from APP_START_MONOTONIC or APP_START_TIME."""
    mono = current_app.config.get('APP_START_MONOTONIC')
    if mono is not None:
        return round(max(0.0, time.monotonic() - float(mono)), 3)
    started = current_app.config.get('APP_START_TIME')
    if started is not None:
        now = datetime.now(timezone.utc)
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        return round(max(0.0, (now - started).total_seconds()), 3)
    return 0.0


def api_key_required(f):
    """Decorator to require API key for endpoints."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key')
        
        if not api_key:
            return jsonify({'error': 'API key required'}), 401
        
        key = APIKey.query.filter_by(key=api_key, is_active=True).first()
        if not key or not key.is_valid():
            return jsonify({'error': 'Invalid or expired API key'}), 401
        
        # Update last used timestamp
        try:
            key.last_used = datetime.now(timezone.utc)
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            current_app.logger.error('Failed to update API key last_used: %s', exc)
        
        return f(*args, **kwargs)
    return decorated_function


def api_key_or_login_required(f):
    """Allow either an authenticated Flask-Login user or a valid X-API-Key."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if getattr(current_user, 'is_authenticated', False):
            return f(*args, **kwargs)
        api_key = request.headers.get('X-API-Key')
        if not api_key:
            return jsonify({'error': 'Authentication or API key required'}), 401
        key = APIKey.query.filter_by(key=api_key, is_active=True).first()
        if not key or not key.is_valid():
            return jsonify({'error': 'Invalid or expired API key'}), 401
        try:
            key.last_used = datetime.now(timezone.utc)
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            current_app.logger.error('Failed to update API key last_used: %s', exc)
        return f(*args, **kwargs)
    return decorated_function


def _get_live_ingestion(auto_start: bool = False) -> LiveFlowIngestionService:
    """Return the app-scoped LiveFlowIngestionService backed by ModelManager."""
    service = current_app.extensions.get('live_ingestion')
    if service is None:
        manager = _get_model_manager()
        engine = _get_detection_engine(manager)
        app_obj = current_app._get_current_object()
        service = LiveFlowIngestionService(
            model_manager=manager,
            detection_engine=engine,
            app=app_obj,
            queue_maxsize=current_app.config.get('LIVE_INGESTION_QUEUE_SIZE'),
            backpressure_policy=current_app.config.get('LIVE_INGESTION_BACKPRESSURE', 'reject'),
            dedup_window_seconds=float(current_app.config.get('LIVE_INGESTION_DEDUP_WINDOW', 60.0)),
            persist_fn=_persist_detection,
        )
        current_app.extensions['live_ingestion'] = service
    if auto_start and not service.get_status().get('running'):
        service.start()
    return service


# ==================== API Index ====================

@api_bp.route('/')
def api_index():
    """API index - beautiful landing page."""
    # Check if client wants JSON
    if request.headers.get('Accept') == 'application/json':
        return jsonify({
            'name': 'AI-NIDS API',
            'version': 'v1',
            'status': 'operational',
            'endpoints': {
                'health': '/api/v1/health',
                'status': '/api/v1/status',
                'detect': '/api/v1/detect [POST]',
                'alerts': '/api/v1/alerts',
                'stats': '/api/v1/stats',
                'threat_intel': '/api/v1/threat-intel'
            },
            'documentation': 'https://github.com/ai-nids/docs',
            'timestamp': datetime.utcnow().isoformat()
        })
    return render_template('api_index.html')


# ==================== Health & Status ====================

@api_bp.route('/health')
def health_check():
    """Health check endpoint with real application uptime."""
    started = current_app.config.get('APP_START_TIME')
    return jsonify({
        'status': 'healthy',
        'uptime_seconds': _compute_uptime_seconds(),
        'started_at': started.isoformat() if started is not None else None,
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'version': current_app.config.get('APP_VERSION', '1.0.0')
    })


@api_bp.route('/status')
def system_status():
    """Get system status and model availability (public endpoint)."""
    manager = _get_model_manager()
    mgr_status = manager.get_status()

    try:
        total_alerts = Alert.query.count()
        total_flows = NetworkFlow.query.count()
    except Exception:
        total_alerts = 0
        total_flows = 0

    return jsonify({
        'application_status': 'operational',
        'status': 'operational',
        'model_manager_initialized': mgr_status['initialized'],
        'ready': mgr_status['ready'],
        'models_loaded': mgr_status['ready'],
        'components': mgr_status['components'],
        'database': {
            'total_alerts': total_alerts,
            'total_flows': total_flows
        },
        'uptime_seconds': _compute_uptime_seconds(),
        'timestamp': datetime.now(timezone.utc).isoformat()
    })


# ==================== Detection ====================

def _validate_flow_payload(flow: dict) -> Optional[str]:
    """Validate flow structure before inference: reject nested containers and out-of-range ports."""
    for key, val in flow.items():
        if isinstance(val, (dict, list)):
            return f"Feature '{key}' must be a scalar value, not {type(val).__name__}."
    for port_key in ('Destination Port', 'dst_port', 'destination_port'):
        if port_key in flow and flow[port_key] is not None:
            if isinstance(flow[port_key], bool):
                return f"Feature '{port_key}' must be a valid port number."
            try:
                port_val = float(flow[port_key])
            except (TypeError, ValueError):
                return f"Feature '{port_key}' must be numeric."
            if port_val < 0 or port_val > 65535:
                return f"Feature '{port_key}' out of valid port range [0, 65535]."
    return None


def _compute_flow_dedup_hash(flow: dict) -> Optional[str]:
    """Compute a deterministic dedup hash only when live flow identity fields exist."""
    flow_id = flow.get('flow_id')
    flow_start_ms = flow.get('flow_start_ms')
    if flow_id is None and flow_start_ms is None:
        return None
    parts = (
        str(flow_id or ''),
        str(flow.get('src_ip') or flow.get('Source IP') or ''),
        str(flow.get('dst_ip') or flow.get('Destination IP') or ''),
        str(flow.get('src_port') if flow.get('src_port') is not None else flow.get('Source Port', '')),
        str(flow.get('dst_port') if flow.get('dst_port') is not None else flow.get('Destination Port', '')),
        str(flow.get('protocol') or flow.get('Protocol') or ''),
        str(flow_start_ms or ''),
        str(flow.get('fwd_packets', '')),
        str(flow.get('bwd_packets', '')),
    )
    return hashlib.sha256('|'.join(parts).encode('utf-8')).hexdigest()


def _persist_detection(flow: dict, result: dict, seen_alerts: Optional[set] = None) -> None:
    """Persist NetworkFlow and (when attack) Alert records for a detection."""
    src_ip = result.get('source_ip') or flow.get('src_ip') or flow.get('Source IP')
    dst_ip = result.get('destination_ip') or flow.get('dst_ip') or flow.get('Destination IP')
    src_port = flow.get('src_port', flow.get('Source Port'))
    dst_port = flow.get('dst_port', flow.get('Destination Port', flow.get('destination_port')))
    protocol = flow.get('protocol_name') or flow.get('protocol', flow.get('Protocol', 'TCP'))

    pred_info = result.get('prediction', {})
    anomaly_info = result.get('anomaly', {}) or {}
    attack_label = pred_info.get('multiclass_prediction') or result.get('attack_type', 'Normal')
    binary_pred = pred_info.get('binary') or ('ATTACK' if result.get('is_threat') else 'BENIGN')
    is_attack = bool(result.get('is_threat'))
    confidence = float(result.get('confidence', 0.0) or 0.0)
    anomaly_score = anomaly_info.get('anomaly_score')
    explanation = result.get('explanation')
    explanation_json = json.dumps(explanation, default=str) if explanation is not None else None

    flow_id = flow.get('flow_id')
    collector_source = flow.get('collector_id') or flow.get('collector_source') or 'api'
    duration_val = float(flow.get('Flow Duration', flow.get('duration', 0)) or 0)
    fwd_pkts = flow.get('fwd_packets', flow.get('Total Fwd Packets'))
    bwd_pkts = flow.get('bwd_packets', flow.get('Total Backward Packets'))
    bytes_sent = int(
        flow['bytes_sent'] if flow.get('bytes_sent') is not None
        else flow.get('Total Length of Fwd Packets', 0) or 0
    )
    bytes_recv = int(
        flow['bytes_recv'] if flow.get('bytes_recv') is not None
        else flow.get('Total Length of Bwd Packets', 0) or 0
    )
    total_bytes = bytes_sent + bytes_recv
    dedup_hash = _compute_flow_dedup_hash(flow)

    if dedup_hash is not None:
        cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=60)
        existing = NetworkFlow.query.filter(
            NetworkFlow.flow_dedup_hash == dedup_hash,
            NetworkFlow.timestamp >= cutoff,
        ).first()
        if existing is not None:
            return

    nf = NetworkFlow(
        flow_id=str(flow_id) if flow_id is not None else None,
        source_ip=str(src_ip) if src_ip is not None else None,
        destination_ip=str(dst_ip) if dst_ip is not None else None,
        source_port=int(src_port) if src_port is not None else None,
        destination_port=int(dst_port) if dst_port is not None else None,
        protocol=str(protocol) if protocol is not None else None,
        duration=duration_val,
        total_bytes=total_bytes,
        packets_sent=int(fwd_pkts) if fwd_pkts is not None else None,
        packets_recv=int(bwd_pkts) if bwd_pkts is not None else None,
        bytes_sent=bytes_sent,
        bytes_recv=bytes_recv,
        label=attack_label,
        predicted_label=attack_label,
        binary_prediction=str(binary_pred),
        confidence=confidence,
        anomaly_score=float(anomaly_score) if anomaly_score is not None else None,
        is_anomaly=bool(anomaly_info.get('is_anomaly', is_attack)),
        explanation_metadata=explanation_json,
        collector_source=str(collector_source),
        processing_status='processed',
        flow_dedup_hash=dedup_hash,
        raw_data=json.dumps(flow, default=str),
    )
    db.session.add(nf)

    if is_attack:
        alert_key = (
            str(src_ip) if src_ip is not None else None,
            str(dst_ip) if dst_ip is not None else None,
            int(src_port) if src_port is not None else None,
            int(dst_port) if dst_port is not None else None,
            str(flow_id) if flow_id is not None else None,
            result.get('attack_type', 'Unknown Attack'),
        )
        if seen_alerts is not None:
            if alert_key in seen_alerts:
                return
            seen_alerts.add(alert_key)
        pkts_total = (int(fwd_pkts or 0) + int(bwd_pkts or 0)) if (fwd_pkts is not None or bwd_pkts is not None) else None
        alert = Alert(
            flow_id=str(flow_id) if flow_id is not None else None,
            source_ip=str(src_ip) if src_ip is not None else None,
            destination_ip=str(dst_ip) if dst_ip is not None else None,
            source_port=int(src_port) if src_port is not None else None,
            destination_port=int(dst_port) if dst_port is not None else None,
            protocol=str(protocol) if protocol is not None else None,
            attack_type=result.get('attack_type', 'Unknown Attack'),
            severity=str(result.get('severity', 'medium')).lower(),
            confidence=confidence,
            risk_score=float(pred_info.get('binary_probability', confidence)),
            description=result.get('description', ''),
            model_used=result.get('model_used', 'ensemble'),
            shap_values=explanation_json,
            collector_source=str(collector_source),
            binary_prediction=str(binary_pred),
            anomaly_score=float(anomaly_score) if anomaly_score is not None else None,
            flow_duration=duration_val,
            packets_total=pkts_total,
            bytes_total=total_bytes,
            processing_status='processed',
            flow_dedup_hash=dedup_hash,
            raw_data=json.dumps(flow, default=str),
        )
        db.session.add(alert)


def _parse_explain_flag(data: dict) -> Optional[bool]:
    """Parse optional explain boolean from query string (?explain=true|false) or JSON body."""
    q_val = request.args.get('explain')
    if q_val is not None:
        norm = q_val.strip().lower()
        if norm in ('true', '1', 'yes'):
            return True
        if norm in ('false', '0', 'no'):
            return False
    if isinstance(data, dict) and 'explain' in data and data['explain'] is not None:
        val = data['explain']
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            norm = val.strip().lower()
            if norm in ('true', '1', 'yes'):
                return True
            if norm in ('false', '0', 'no'):
                return False
    return None


@api_bp.route('/detect', methods=['POST'])
def detect_intrusion():
    """
    Analyze network flow(s) for intrusions using shared ModelManager + DetectionEngine.
    Accepts `{"flows": [...]}`, `{"flow": {...}}`, or a direct flow feature dict `{...}`.
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data:
        return jsonify({'error': 'Invalid or empty JSON payload.'}), 400

    manager = _get_model_manager()
    if not manager.is_ready():
        return jsonify({
            'error': 'Detection models are unavailable.',
            'model_status': manager.get_status(),
        }), 503

    if 'flows' in data:
        flows = data['flows']
        if not isinstance(flows, list) or len(flows) == 0 or not all(isinstance(f, dict) for f in flows):
            return jsonify({'error': '"flows" must be a non-empty array of flow objects.'}), 400
        max_batch = int(current_app.config.get('MAX_DETECT_BATCH_SIZE', 500))
        if len(flows) > max_batch:
            return jsonify({'error': f'Batch size exceeds maximum limit of {max_batch} flows.'}), 400
        batch_mode = True
    elif 'flow' in data:
        if not isinstance(data['flow'], dict) or not data['flow']:
            return jsonify({'error': '"flow" must be a non-empty object.'}), 400
        flows = [data['flow']]
        batch_mode = False
    else:
        flows = [data]
        batch_mode = False

    for flow in flows:
        err = _validate_flow_payload(flow)
        if err:
            return jsonify({'error': err}), 422

    engine = _get_detection_engine(manager)
    explain_flag = _parse_explain_flag(data)
    results = []
    seen_alerts: set = set()
    try:
        for flow in flows:
            res = engine.analyze_flow(flow, explain=explain_flag)
            results.append(res)
            _persist_detection(flow, res, seen_alerts=seen_alerts)
        db.session.commit()
    except ValueError as exc:
        db.session.rollback()
        return jsonify({'error': str(exc)}), 422
    except RuntimeError as exc:
        db.session.rollback()
        return jsonify({'error': str(exc), 'model_status': manager.get_status()}), 503
    except Exception:
        db.session.rollback()
        current_app.logger.exception('Detection error')
        return jsonify({'error': 'Internal detection error.'}), 500

    now_iso = datetime.now(timezone.utc).isoformat()
    if batch_mode:
        return jsonify({
            'success': True,
            'results': results,
            'total_analyzed': len(results),
            'threats_detected': sum(1 for r in results if r.get('is_threat')),
            'model_status': manager.get_status(),
            'timestamp': now_iso,
        })

    single = results[0]
    return jsonify({
        'success': True,
        'is_threat': single.get('is_threat'),
        'attack_type': single.get('attack_type'),
        'severity': single.get('severity'),
        'confidence': single.get('confidence'),
        'prediction': single.get('prediction'),
        'anomaly': single.get('anomaly'),
        'explanation': single.get('explanation'),
        'model_status': single.get('model_status', manager.get_status()),
        'timestamp': now_iso,
    })


@api_bp.route('/detect/batch', methods=['POST'])
@api_key_required
def detect_batch():
    """Batch detection for multiple flows."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or 'flows' not in data:
        return jsonify({'error': 'Invalid request. Expected JSON with "flows" array.'}), 400

    flows = data['flows']
    if not isinstance(flows, list) or len(flows) == 0 or not all(isinstance(f, dict) for f in flows):
        return jsonify({'error': '"flows" must be a non-empty array of flow objects.'}), 400
    max_batch = int(current_app.config.get('MAX_DETECT_BATCH_SIZE', 500))
    if len(flows) > max_batch:
        return jsonify({'error': f'Batch size exceeds maximum limit of {max_batch} flows.'}), 400

    for flow in flows:
        err = _validate_flow_payload(flow)
        if err:
            return jsonify({'error': err}), 422

    manager = _get_model_manager()
    if not manager.is_ready():
        return jsonify({
            'error': 'Detection models are unavailable.',
            'model_status': manager.get_status(),
        }), 503

    engine = _get_detection_engine(manager)
    explain_flag = _parse_explain_flag(data)
    seen_alerts: set = set()
    try:
        results = engine.analyze_batch(flows, explain=explain_flag)
        for flow, res in zip(flows, results):
            _persist_detection(flow, res, seen_alerts=seen_alerts)
        db.session.commit()
    except ValueError as exc:
        db.session.rollback()
        return jsonify({'error': str(exc)}), 422
    except RuntimeError as exc:
        db.session.rollback()
        return jsonify({'error': str(exc), 'model_status': manager.get_status()}), 503
    except Exception:
        db.session.rollback()
        current_app.logger.exception('Batch detection error')
        return jsonify({'error': 'Internal batch detection error.'}), 500

    return jsonify({
        'success': True,
        'results': results,
        'summary': {
            'total': len(results),
            'threats': sum(1 for r in results if r.get('is_threat')),
            'clean': sum(1 for r in results if not r.get('is_threat'))
        },
        'model_status': manager.get_status(),
        'timestamp': datetime.now(timezone.utc).isoformat(),
    })


# ==================== Alerts ====================

@api_bp.route('/alerts')
def get_alerts():
    """Get alerts with filtering and pagination (public, limited data)."""
    # Pagination
    page = request.args.get('page', 1, type=int)
    per_page = min(request.args.get('per_page', 20, type=int), 50)  # Max 50
    limit = request.args.get('limit', type=int)  # Optional limit
    
    # Filters
    severity = request.args.get('severity')
    attack_type = request.args.get('attack_type')
    source_ip = request.args.get('source_ip')
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    
    # Build query
    query = Alert.query
    
    if severity:
        query = query.filter(Alert.severity == severity)
    if attack_type:
        query = query.filter(Alert.attack_type == attack_type)
    if source_ip:
        query = query.filter(Alert.source_ip == source_ip)
    if start_date:
        query = query.filter(Alert.timestamp >= datetime.fromisoformat(start_date))
    if end_date:
        query = query.filter(Alert.timestamp <= datetime.fromisoformat(end_date))
    
    # Apply limit if specified
    if limit:
        per_page = min(limit, 50)
    
    # Order and paginate
    pagination = query.order_by(Alert.timestamp.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )
    
    # Public-safe alert data (hide sensitive details if not logged in)
    alerts_data = []
    for alert in pagination.items:
        alert_dict = alert.to_dict()
        alerts_data.append(alert_dict)
    
    return jsonify({
        'alerts': alerts_data,
        'pagination': {
            'page': page,
            'per_page': per_page,
            'total': pagination.total,
            'pages': pagination.pages,
            'has_next': pagination.has_next,
            'has_prev': pagination.has_prev
        }
    })


@api_bp.route('/alerts/<int:alert_id>')
@login_required
def get_alert(alert_id):
    """Get single alert details."""
    alert = Alert.query.get_or_404(alert_id)
    return jsonify(alert.to_dict(include_explanation=True))


@api_bp.route('/alerts/<int:alert_id>/acknowledge', methods=['POST'])
@login_required
def acknowledge_alert(alert_id):
    """Acknowledge an alert."""
    alert = Alert.query.get_or_404(alert_id)
    alert.acknowledged = True
    alert.acknowledged_by = current_user.id
    alert.acknowledged_at = datetime.utcnow()
    db.session.commit()
    
    return jsonify({'success': True, 'message': 'Alert acknowledged'})


@api_bp.route('/alerts/<int:alert_id>/resolve', methods=['POST'])
@login_required
def resolve_alert(alert_id):
    """Resolve an alert."""
    alert = Alert.query.get_or_404(alert_id)
    data = request.get_json() or {}
    
    alert.resolved = True
    alert.resolved_by = current_user.id
    alert.resolved_at = datetime.utcnow()
    alert.resolution_notes = data.get('notes', '')
    db.session.commit()
    
    return jsonify({'success': True, 'message': 'Alert resolved'})


@api_bp.route('/stats/dashboard')
def dashboard_stats():
    """Get dashboard statistics (public endpoint)."""
    now = datetime.utcnow()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week_start = today_start - timedelta(days=7)
    
    try:
        # Today's stats
        today_alerts = Alert.query.filter(Alert.timestamp >= today_start).count()
        today_critical = Alert.query.filter(
            Alert.timestamp >= today_start,
            Alert.severity == 'critical'
        ).count()
        
        # Total stats
        total_alerts = Alert.query.count()
        total_flows = NetworkFlow.query.count()
        
        # By severity
        severity_stats = db.session.query(
            Alert.severity,
            db.func.count().label('count')
        ).group_by(Alert.severity).all()
        
        return jsonify({
            'status': 'success',
            'stats': {
                'today': {
                    'alerts': today_alerts,
                    'critical': today_critical
                },
                'total': {
                    'alerts': total_alerts,
                    'flows': total_flows
                },
                'by_severity': {s.severity or 'unknown': s.count for s in severity_stats}
            },
            'timestamp': datetime.utcnow().isoformat()
        })
    except Exception as e:
        return jsonify({
            'status': 'success',
            'stats': {
                'today': {'alerts': 0, 'critical': 0},
                'total': {'alerts': 0, 'flows': 0},
                'by_severity': {}
            },
            'message': 'No data available yet',
            'timestamp': datetime.utcnow().isoformat()
        })


@api_bp.route('/alerts/stats')
@login_required
def alert_stats():
    """Get alert statistics."""
    now = datetime.utcnow()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week_start = today_start - timedelta(days=7)
    
    # Today's stats
    today_total = Alert.query.filter(Alert.timestamp >= today_start).count()
    today_critical = Alert.query.filter(
        Alert.timestamp >= today_start,
        Alert.severity == 'critical'
    ).count()
    
    # Weekly stats
    week_total = Alert.query.filter(Alert.timestamp >= week_start).count()
    
    # By severity
    by_severity = db.session.query(
        Alert.severity,
        db.func.count().label('count')
    ).filter(
        Alert.timestamp >= today_start
    ).group_by(Alert.severity).all()
    
    # By attack type
    by_type = db.session.query(
        Alert.attack_type,
        db.func.count().label('count')
    ).filter(
        Alert.timestamp >= today_start
    ).group_by(Alert.attack_type).all()
    
    return jsonify({
        'today': {
            'total': today_total,
            'critical': today_critical
        },
        'week': {
            'total': week_total
        },
        'by_severity': {s.severity: s.count for s in by_severity},
        'by_type': {t.attack_type or 'Unknown': t.count for t in by_type}
    })


# ==================== Network Flows ====================

@api_bp.route('/flows')
@login_required
def get_flows():
    """Get network flows with pagination."""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 50, type=int)
    
    pagination = NetworkFlow.query.order_by(
        NetworkFlow.timestamp.desc()
    ).paginate(page=page, per_page=per_page, error_out=False)
    
    return jsonify({
        'flows': [flow.to_dict() for flow in pagination.items],
        'pagination': {
            'page': page,
            'per_page': per_page,
            'total': pagination.total,
            'pages': pagination.pages
        }
    })


@api_bp.route('/flows/ingest', methods=['POST'])
@api_key_required
def ingest_flows():
    """Ingest network flow data."""
    try:
        data = request.get_json()
        
        if not data or 'flows' not in data:
            return jsonify({'error': 'Invalid request'}), 400
        
        flows_added = 0
        for flow_data in data['flows']:
            flow = NetworkFlow(
                source_ip=flow_data.get('src_ip'),
                destination_ip=flow_data.get('dst_ip'),
                source_port=flow_data.get('src_port'),
                destination_port=flow_data.get('dst_port'),
                protocol=flow_data.get('protocol'),
                duration=flow_data.get('duration'),
                total_bytes=flow_data.get('bytes_sent', 0) + flow_data.get('bytes_recv', 0),
                packets_sent=flow_data.get('packets_sent'),
                packets_recv=flow_data.get('packets_recv'),
                raw_data=json.dumps(flow_data)
            )
            db.session.add(flow)
            flows_added += 1
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'flows_ingested': flows_added
        })
        
    except Exception:
        db.session.rollback()
        current_app.logger.exception('Flow ingestion error')
        return jsonify({'error': 'Internal flow ingestion error.'}), 500


# ==================== Analytics ====================

@api_bp.route('/analytics/timeline')
@login_required
def analytics_timeline():
    """Get timeline data for analytics."""
    hours = request.args.get('hours', 24, type=int)
    metric = request.args.get('metric', 'alerts')  # alerts, flows, bytes
    
    now = datetime.utcnow()
    start_time = now - timedelta(hours=hours)
    
    if metric == 'alerts':
        data = db.session.query(
            db.func.strftime('%Y-%m-%d %H:00:00', Alert.timestamp).label('hour'),
            db.func.count().label('value')
        ).filter(
            Alert.timestamp >= start_time
        ).group_by('hour').all()
    else:
        data = db.session.query(
            db.func.strftime('%Y-%m-%d %H:00:00', NetworkFlow.timestamp).label('hour'),
            db.func.count().label('value') if metric == 'flows' else db.func.sum(NetworkFlow.total_bytes).label('value')
        ).filter(
            NetworkFlow.timestamp >= start_time
        ).group_by('hour').all()
    
    return jsonify({
        'labels': [d.hour for d in data],
        'values': [d.value or 0 for d in data]
    })


@api_bp.route('/analytics/top-attackers')
@login_required
def top_attackers():
    """Get top attacking IPs."""
    limit = request.args.get('limit', 10, type=int)
    days = request.args.get('days', 7, type=int)
    
    start_time = datetime.utcnow() - timedelta(days=days)
    
    top = db.session.query(
        Alert.source_ip,
        db.func.count().label('count')
    ).filter(
        Alert.timestamp >= start_time
    ).group_by(Alert.source_ip).order_by(
        db.func.count().desc()
    ).limit(limit).all()
    
    return jsonify([{
        'ip': t.source_ip,
        'count': t.count
    } for t in top])


@api_bp.route('/analytics/attack-types')
@login_required
def attack_types():
    """Get attack type distribution."""
    days = request.args.get('days', 7, type=int)
    start_time = datetime.utcnow() - timedelta(days=days)
    
    distribution = db.session.query(
        Alert.attack_type,
        db.func.count().label('count')
    ).filter(
        Alert.timestamp >= start_time
    ).group_by(Alert.attack_type).all()
    
    return jsonify({
        'labels': [d.attack_type or 'Unknown' for d in distribution],
        'values': [d.count for d in distribution]
    })


# ==================== Threat Intelligence ====================

@api_bp.route('/threat-intel')
def threat_intelligence():
    """Get threat intelligence data (public endpoint)."""
    try:
        days = request.args.get('days', 30, type=int)
        start_time = datetime.utcnow() - timedelta(days=days)
        
        # Get top threat IPs
        threat_ips = db.session.query(
            Alert.source_ip,
            db.func.count().label('count'),
            Alert.attack_type
        ).filter(
            Alert.severity.in_(['critical', 'high'])
        ).group_by(Alert.source_ip).order_by(
            db.func.count().desc()
        ).limit(20).all()
        
        # If no recent data, get all data
        if not threat_ips:
            threat_ips = db.session.query(
                Alert.source_ip,
                db.func.count().label('count'),
                Alert.attack_type
            ).filter(
                Alert.severity.in_(['critical', 'high'])
            ).group_by(Alert.source_ip).order_by(
                db.func.count().desc()
            ).limit(20).all()
        
        # Get attack type distribution
        attack_types = db.session.query(
            Alert.attack_type,
            db.func.count().label('count')
        ).group_by(Alert.attack_type).order_by(
            db.func.count().desc()
        ).limit(10).all()
        
        # Get IOCs (Indicators of Compromise)
        iocs = []
        for ip in threat_ips[:10]:
            iocs.append({
                'type': 'ip',
                'value': ip.source_ip,
                'threat_type': ip.attack_type or 'Unknown',
                'severity': 'high',
                'occurrences': ip.count
            })
        
        return jsonify({
            'status': 'success',
            'timestamp': datetime.utcnow().isoformat(),
            'summary': {
                'total_threats': sum(ip.count for ip in threat_ips),
                'unique_ips': len(threat_ips),
                'attack_types': len(attack_types)
            },
            'threat_ips': [{
                'ip': ip.source_ip,
                'count': ip.count,
                'attack_type': ip.attack_type or 'Unknown'
            } for ip in threat_ips],
            'attack_distribution': [{
                'type': at.attack_type or 'Unknown',
                'count': at.count
            } for at in attack_types],
            'iocs': iocs
        })
    except Exception:
        current_app.logger.exception('Threat intel error')
        return jsonify({
            'status': 'error',
            'error': 'Internal threat intelligence error.'
        }), 500


# ==================== Model Management ====================

@api_bp.route('/models/info')
@login_required
def model_info():
    """Get safe metadata and evaluation metrics for loaded models."""
    manager = _get_model_manager()
    info = manager.get_models_info()
    return jsonify({
        'models': info,
        'loaded': manager.is_ready(),
        'ready': manager.is_ready(),
    })


@api_bp.route('/models/predict', methods=['POST'])
@api_key_required
def model_predict():
    """Direct model prediction endpoint using shared ModelManager."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or 'features' not in data:
        return jsonify({'error': 'Features required'}), 400

    manager = _get_model_manager()
    if not manager.is_ready():
        return jsonify({'error': 'Models unavailable', 'model_status': manager.get_status()}), 503

    try:
        predictor = _get_predictor(manager)
        prediction = predictor.predict(data['features'])
        return jsonify(prediction)
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 422
    except Exception:
        current_app.logger.exception('Model prediction error')
        return jsonify({'error': 'Internal prediction error.'}), 500


# ==================== API Key Management ====================

@api_bp.route('/keys', methods=['GET'])
@login_required
def list_api_keys():
    """List API keys (admin only)."""
    if current_user.role != 'admin':
        return jsonify({'error': 'Access denied'}), 403
    
    keys = APIKey.query.filter_by(user_id=current_user.id).all()
    return jsonify([key.to_dict() for key in keys])


@api_bp.route('/keys', methods=['POST'])
@login_required
def create_api_key():
    """Create new API key."""
    data = request.get_json() or {}
    name = data.get('name', 'API Key')
    
    key = APIKey.generate_key(user_id=current_user.id, name=name)
    db.session.add(key)
    db.session.commit()
    
    return jsonify({
        'success': True,
        'key': key.key,  # Only shown once!
        'message': 'Save this key securely. It will not be shown again.'
    })


@api_bp.route('/keys/<int:key_id>', methods=['DELETE'])
@login_required
def revoke_api_key(key_id):
    """Revoke API key."""
    key = APIKey.query.get_or_404(key_id)
    
    if key.user_id != current_user.id and current_user.role != 'admin':
        return jsonify({'error': 'Access denied'}), 403
    
    key.is_active = False
    db.session.commit()
    
    return jsonify({'success': True, 'message': 'API key revoked'})


# ==================== Search ====================

@api_bp.route('/search')
@login_required
def global_search():
    """Global search for alerts, IPs, and threats."""
    query = request.args.get('q', '').strip()
    
    if len(query) < 2:
        return jsonify([])
    
    results = []
    
    # Search alerts by source IP
    ip_alerts = Alert.query.filter(
        (Alert.source_ip.contains(query)) | 
        (Alert.destination_ip.contains(query))
    ).limit(10).all()
    
    for alert in ip_alerts:
        results.append({
            'id': alert.id,
            'type': 'alert',
            'icon': 'exclamation-triangle',
            'title': f'{alert.attack_type or "Alert"} - {alert.source_ip}',
            'subtitle': f'Severity: {alert.severity} | {alert.timestamp.strftime("%Y-%m-%d %H:%M")}',
            'url': f'/alerts/{alert.id}',
            'severity': alert.severity
        })
    
    # Search by attack type
    type_alerts = Alert.query.filter(
        Alert.attack_type.ilike(f'%{query}%')
    ).limit(5).all()
    
    for alert in type_alerts:
        if not any(r['id'] == alert.id for r in results):
            results.append({
                'id': alert.id,
                'type': 'alert',
                'icon': 'bug',
                'title': f'{alert.attack_type} Attack',
                'subtitle': f'From: {alert.source_ip} | {alert.severity}',
                'url': f'/alerts/{alert.id}',
                'severity': alert.severity
            })
    
    # Search network flows
    flows = NetworkFlow.query.filter(
        (NetworkFlow.source_ip.contains(query)) |
        (NetworkFlow.destination_ip.contains(query))
    ).limit(5).all()
    
    for flow in flows:
        results.append({
            'id': flow.id,
            'type': 'flow',
            'icon': 'diagram-3',
            'title': f'{flow.source_ip} → {flow.destination_ip}',
            'subtitle': f'Protocol: {flow.protocol} | Port: {flow.destination_port}',
            'url': f'/analytics/traffic',
            'severity': 'info'
        })
    
    # Add quick actions for IP searches
    if is_valid_ip(query):
        results.insert(0, {
            'id': 'ip-lookup',
            'type': 'action',
            'icon': 'search',
            'title': f'Search all alerts for {query}',
            'subtitle': 'View all security events related to this IP',
            'url': f'/alerts?ip={query}',
            'severity': 'info'
        })
    
    return jsonify(results[:15])  # Limit to 15 results


def is_valid_ip(s):
    """Check if string is a valid IP address."""
    parts = s.split('.')
    if len(parts) != 4:
        return False
    try:
        return all(0 <= int(part) <= 255 for part in parts)
    except ValueError:
        return False


# ==================== Live Flow Ingestion (Phase 8 Stage 8.5) ====================

@api_bp.route('/live/collector/status')
@api_key_or_login_required
def live_collector_status():
    """Return attached collector connection and health status."""
    service = _get_live_ingestion(auto_start=False)
    return jsonify({
        'collector': service.get_collector_status(),
        'timestamp': datetime.now(timezone.utc).isoformat(),
    })


@api_bp.route('/live/ingestion/status')
@api_key_or_login_required
def live_ingestion_status():
    """Return live flow ingestion service status and readiness."""
    service = _get_live_ingestion(auto_start=False)
    return jsonify({
        'status': service.get_status(),
        'timestamp': datetime.now(timezone.utc).isoformat(),
    })


@api_bp.route('/live/ingestion/stats')
@api_key_or_login_required
def live_ingestion_stats():
    """Return live flow processing, drop, duplicate, and error statistics."""
    service = _get_live_ingestion(auto_start=False)
    return jsonify({
        'stats': service.get_stats(),
        'timestamp': datetime.now(timezone.utc).isoformat(),
    })


@api_bp.route('/live/ingestion/config')
@api_key_or_login_required
def live_ingestion_config():
    """Return non-secret live ingestion and deployment-profile configuration."""
    service = _get_live_ingestion(auto_start=False)
    return jsonify({
        'config': service.get_config(),
        'timestamp': datetime.now(timezone.utc).isoformat(),
    })


@api_bp.route('/live/detections')
@api_key_or_login_required
def live_recent_detections():
    """Return recent live detection records with preserved flow metadata."""
    limit = request.args.get('limit', 50, type=int)
    service = _get_live_ingestion(auto_start=False)
    detections = service.get_recent_detections(limit=limit)
    return jsonify({
        'detections': detections,
        'count': len(detections),
        'timestamp': datetime.now(timezone.utc).isoformat(),
    })


@api_bp.route('/live/ingest', methods=['POST'])
@api_key_required
def live_ingest_flows():
    """
    Ingest serialized InternalFlowRecord dict(s) from the live collector.
    Supports async bounded-queue handoff (202) or ?sync=true / {"sync": true} (200).
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data:
        return jsonify({'error': 'Invalid or empty JSON payload.'}), 400

    if 'flows' in data:
        flows = data['flows']
        if not isinstance(flows, list) or len(flows) == 0 or not all(isinstance(f, dict) for f in flows):
            return jsonify({'error': '"flows" must be a non-empty array of InternalFlowRecord objects.'}), 400
    elif 'flow' in data:
        if not isinstance(data['flow'], dict) or not data['flow']:
            return jsonify({'error': '"flow" must be a non-empty InternalFlowRecord object.'}), 400
        flows = [data['flow']]
    else:
        return jsonify({'error': 'Expected JSON with "flow" or "flows".'}), 400

    max_batch = int(current_app.config.get('MAX_DETECT_BATCH_SIZE', 500))
    if len(flows) > max_batch:
        return jsonify({'error': f'Batch size exceeds maximum limit of {max_batch} flows.'}), 400

    manager = _get_model_manager()
    if not manager.is_ready():
        return jsonify({
            'error': 'Detection models are unavailable.',
            'model_status': manager.get_status(),
        }), 503

    sync_param = request.args.get('sync', '').strip().lower() in ('1', 'true', 'yes')
    sync_mode = sync_param or bool(data.get('sync', False))
    explain_flag = _parse_explain_flag(data)

    service = _get_live_ingestion(auto_start=not sync_mode)

    try:
        if sync_mode:
            out = service.process_records(flows, explain=explain_flag, persist=True)
            return jsonify({
                'success': True,
                'mode': 'sync',
                'processed': out['processed'],
                'duplicates_skipped': out['duplicates_skipped'],
                'threats_detected': out['threats_detected'],
                'results': out['results'],
                'timestamp': datetime.now(timezone.utc).isoformat(),
            }), 200

        accepted = 0
        duplicates = 0
        for item in flows:
            res = service.submit_flow(item, explain=explain_flag)
            if res.get('duplicate'):
                duplicates += 1
            elif res.get('accepted'):
                accepted += 1

        return jsonify({
            'success': True,
            'mode': 'queued',
            'accepted': accepted,
            'duplicates_skipped': duplicates,
            'queue_size': service.get_stats()['queue_size'],
            'timestamp': datetime.now(timezone.utc).isoformat(),
        }), 202

    except (FeatureExtractionError, ValueError) as exc:
        return jsonify({'error': str(exc)}), 422
    except QueueFullError as exc:
        return jsonify({
            'error': str(exc),
            'stats': service.get_stats(),
        }), 429
    except RuntimeError as exc:
        return jsonify({
            'error': str(exc),
            'model_status': manager.get_status(),
        }), 503
    except Exception:
        current_app.logger.exception('Live ingestion endpoint error')
        return jsonify({'error': 'Internal live ingestion error.'}), 500


@api_bp.route('/live/retention/cleanup', methods=['POST'])
@api_key_or_login_required
def live_retention_cleanup():
    """Run configurable retention cleanup for expired flows and resolved alerts."""
    if getattr(current_user, 'is_authenticated', False) and getattr(current_user, 'role', None) != 'admin':
        return jsonify({'error': 'Admin role required'}), 403
    data = request.get_json(silent=True) or {}
    try:
        from app.models.retention import cleanup_expired_records
        res = cleanup_expired_records(
            retention_days=data.get('retention_days'),
            alert_retention_days=data.get('alert_retention_days'),
            include_unresolved_alerts=bool(data.get('include_unresolved_alerts', False)),
        )
        return jsonify({'success': True, **res, 'timestamp': datetime.now(timezone.utc).isoformat()})
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except Exception:
        current_app.logger.exception('Retention cleanup error')
        return jsonify({'error': 'Retention cleanup failed.'}), 500

