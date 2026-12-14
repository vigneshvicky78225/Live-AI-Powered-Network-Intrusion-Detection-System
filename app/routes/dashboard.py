"""
Dashboard Routes
================
Main dashboard views and real-time monitoring.
"""

from flask import Blueprint, render_template, jsonify, request, current_app
from flask_login import login_required, current_user
from datetime import datetime, timedelta, timezone
from sqlalchemy import func, or_
import json
import re
from pathlib import Path

from app import db
from app.models.database import Alert, NetworkFlow, SystemMetrics

dashboard_bp = Blueprint('dashboard', __name__)


@dashboard_bp.route('/')
def index():
    """Redirect to dashboard."""
    return render_template('index.html')


@dashboard_bp.route('/dashboard')
@login_required
def dashboard():
    """Main dashboard view."""
    # Get summary statistics
    stats = get_dashboard_stats()
    recent_alerts = get_recent_alerts(limit=10)
    traffic_data = get_traffic_timeline()
    attack_distribution = get_attack_distribution()
    top_sources = get_top_source_ips()
    severity_data = get_severity_breakdown()
    
    return render_template(
        'dashboard.html',
        stats=stats,
        recent_alerts=recent_alerts,
        traffic_data=traffic_data,
        attack_distribution=attack_distribution,
        top_sources=top_sources,
        severity_data=severity_data
    )


@dashboard_bp.route('/dashboard/stats')
@login_required
def dashboard_stats():
    """Get dashboard statistics (AJAX endpoint)."""
    stats = get_dashboard_stats()
    return jsonify(stats)


@dashboard_bp.route('/dashboard/traffic')
@login_required
def traffic_data():
    """Get traffic timeline data (AJAX endpoint)."""
    hours = request.args.get('hours', 24, type=int)
    data = get_traffic_timeline(hours=hours)
    return jsonify(data)


@dashboard_bp.route('/dashboard/alerts/recent')
@login_required
def recent_alerts_api():
    """Get recent alerts (AJAX endpoint)."""
    limit = request.args.get('limit', 10, type=int)
    alerts = get_recent_alerts(limit=limit)
    return jsonify([alert.to_dict() for alert in alerts])


@dashboard_bp.route('/dashboard/attacks/distribution')
@login_required
def attack_distribution_api():
    """Get attack type distribution (AJAX endpoint)."""
    data = get_attack_distribution()
    return jsonify(data)


@dashboard_bp.route('/dashboard/sync')
@login_required
def sync_dashboard():
    """Sync dashboard data - refresh all metrics."""
    try:
        stats = get_dashboard_stats()
        traffic_data = get_traffic_timeline()
        attack_distribution = get_attack_distribution()
        top_sources = get_top_source_ips()
        severity_data = get_severity_breakdown()
        recent_alerts = get_recent_alerts(limit=10)
        
        return jsonify({
            'success': True,
            'stats': stats,
            'traffic_data': traffic_data,
            'attack_distribution': attack_distribution,
            'top_sources': top_sources,
            'severity_data': severity_data,
            'recent_alerts': [a.to_dict() for a in recent_alerts],
            'timestamp': datetime.utcnow().isoformat()
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@dashboard_bp.route('/dashboard/notifications')
@login_required
def get_notifications():
    """Get user notifications."""
    try:
        # Get unacknowledged critical/high alerts
        notifications = Alert.query.filter(
            Alert.acknowledged == False,
            Alert.severity.in_(['critical', 'high'])
        ).order_by(Alert.timestamp.desc()).limit(10).all()
        
        return jsonify({
            'success': True,
            'count': len(notifications),
            'notifications': [{
                'id': n.id,
                'type': 'alert',
                'severity': n.severity,
                'title': f"{n.attack_type or 'Unknown'} Attack",
                'message': f"From {n.source_ip} → {n.destination_ip}",
                'timestamp': n.timestamp.isoformat() if n.timestamp else None,
                'read': n.acknowledged
            } for n in notifications]
        })
    except Exception as e:
        return jsonify({'success': False, 'count': 0, 'notifications': [], 'error': str(e)})


@dashboard_bp.route('/dashboard/notifications/mark-read', methods=['POST'])
@login_required
def mark_notifications_read():
    """Mark notifications as read."""
    try:
        data = request.get_json() or {}
        notification_ids = data.get('ids', [])
        
        if notification_ids:
            Alert.query.filter(Alert.id.in_(notification_ids)).update(
                {'acknowledged': True}, synchronize_session=False
            )
        else:
            # Mark all as read
            Alert.query.filter(
                Alert.acknowledged == False,
                Alert.severity.in_(['critical', 'high'])
            ).update({'acknowledged': True}, synchronize_session=False)
        
        db.session.commit()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


def get_dashboard_stats():
    """Calculate dashboard statistics."""
    now = datetime.utcnow()
    # Use last 24 hours for current stats (not just today)
    period_start = now - timedelta(hours=24)
    yesterday_start = period_start - timedelta(hours=24)
    
    # Total flows in last 24 hours
    total_flows = NetworkFlow.query.filter(
        NetworkFlow.timestamp >= period_start
    ).count()
    
    # If no recent data, get total flows from database
    if total_flows == 0:
        total_flows = NetworkFlow.query.count()
    
    # Previous 24 hour period flows for comparison
    yesterday_flows = NetworkFlow.query.filter(
        NetworkFlow.timestamp >= yesterday_start,
        NetworkFlow.timestamp < period_start
    ).count()
    
    # Calculate flow trend
    if yesterday_flows > 0:
        flow_trend = round(((total_flows - yesterday_flows) / yesterday_flows) * 100, 1)
    else:
        flow_trend = 0.0
    
    # Total alerts in last 24 hours
    total_alerts = Alert.query.filter(
        Alert.timestamp >= period_start
    ).count()
    
    # If no recent alerts, get total from database
    if total_alerts == 0:
        total_alerts = Alert.query.count()
    
    # Previous period alerts
    yesterday_alerts = Alert.query.filter(
        Alert.timestamp >= yesterday_start,
        Alert.timestamp < period_start
    ).count()
    
    # Calculate alert trend (negative is good - fewer alerts)
    if yesterday_alerts > 0:
        alert_trend = round(((total_alerts - yesterday_alerts) / yesterday_alerts) * 100, 1)
    else:
        alert_trend = 0.0
    
    # Critical alerts (all time if none in period)
    critical_alerts = Alert.query.filter(
        Alert.timestamp >= period_start,
        Alert.severity == 'critical'
    ).count()
    
    if critical_alerts == 0:
        critical_alerts = Alert.query.filter(Alert.severity == 'critical').count()
    
    # Unique source IPs with alerts (blocked IPs)
    blocked_ips = db.session.query(
        func.count(func.distinct(Alert.source_ip))
    ).filter(
        Alert.severity.in_(['critical', 'high'])
    ).scalar() or 0
    
    # Calculate detection rate from average alert confidence (0.0 when no alerts)
    avg_confidence = db.session.query(
        func.avg(Alert.confidence)
    ).scalar()
    
    if avg_confidence is not None:
        detection_rate = round(min(avg_confidence * 100, 100), 1)
    else:
        detection_rate = 0.0
    
    # Flows per second (estimate from total flows over period)
    if total_flows > 0:
        flows_per_second = round(total_flows / (24 * 3600), 2)
    else:
        flows_per_second = 0.0
    
    # Real process uptime from APP_START_TIME
    start_time = current_app.config.get('APP_START_TIME')
    if isinstance(start_time, datetime):
        from datetime import timezone
        now_dt = datetime.now(timezone.utc) if start_time.tzinfo is not None else datetime.utcnow()
        secs = max(0, int((now_dt - start_time).total_seconds()))
        hours, rem = divmod(secs, 3600)
        mins, s = divmod(rem, 60)
        uptime_display = f"{hours}h {mins}m {s}s" if hours else f"{mins}m {s}s"
    else:
        uptime_display = "N/A"
    
    return {
        'total_flows': total_flows,
        'total_alerts': total_alerts,
        'critical_alerts': critical_alerts,
        'blocked_ips': blocked_ips,
        'detection_rate': detection_rate,
        'flows_per_second': flows_per_second,
        'flow_trend': flow_trend,
        'alert_trend': alert_trend,
        'uptime_display': uptime_display,
        'last_updated': now.isoformat()
    }


def get_recent_alerts(limit=10):
    """Get most recent alerts."""
    return Alert.query.order_by(
        Alert.timestamp.desc()
    ).limit(limit).all()


def get_traffic_timeline(hours=24):
    """Get traffic data for timeline chart."""
    now = datetime.utcnow()
    start_time = now - timedelta(hours=hours)
    
    # Check if we have recent data, if not use the latest data available
    recent_count = db.session.query(func.count(NetworkFlow.id)).filter(
        NetworkFlow.timestamp >= start_time
    ).scalar()
    
    # If no recent data, find the latest data and use that time range instead
    if recent_count == 0:
        latest_flow = db.session.query(NetworkFlow).order_by(
            NetworkFlow.timestamp.desc()
        ).first()
        
        if latest_flow:
            now = latest_flow.timestamp
            start_time = now - timedelta(hours=hours)
    
    # Generate time buckets
    labels = []
    flows = []
    bytes_data = []
    
    # Determine bucket size based on time range
    if hours <= 24:
        bucket_hours = 1
        format_str = '%H:00'
    elif hours <= 48:
        bucket_hours = 2
        format_str = '%d %H:00'
    else:
        bucket_hours = 6
        format_str = '%d %b %H:00'
    
    # Query actual data
    flow_data = db.session.query(
        func.strftime('%Y-%m-%d %H:00:00', NetworkFlow.timestamp).label('hour'),
        func.count().label('count'),
        func.sum(NetworkFlow.total_bytes).label('bytes')
    ).filter(
        NetworkFlow.timestamp >= start_time
    ).group_by('hour').all()
    
    # Convert to dict for easy lookup
    flow_dict = {f.hour: {'count': f.count, 'bytes': f.bytes or 0} for f in flow_data}
    
    # Fill in all hours
    current = start_time.replace(minute=0, second=0, microsecond=0)
    while current <= now:
        hour_key = current.strftime('%Y-%m-%d %H:00:00')
        labels.append(current.strftime(format_str))
        
        if hour_key in flow_dict:
            flows.append(flow_dict[hour_key]['count'])
            bytes_data.append(flow_dict[hour_key]['bytes'])
        else:
            flows.append(0)
            bytes_data.append(0)
        
        current += timedelta(hours=bucket_hours)
    
    return {
        'labels': labels,
        'flows': flows,
        'bytes': bytes_data
    }


def get_attack_distribution():
    """Get attack type distribution."""
    now = datetime.utcnow()
    week_start = now - timedelta(days=7)
    
    # Try recent data first
    distribution = db.session.query(
        Alert.attack_type,
        func.count().label('count')
    ).filter(
        Alert.timestamp >= week_start
    ).group_by(Alert.attack_type).order_by(
        func.count().desc()
    ).limit(8).all()
    
    # If no recent data, get all data
    if not distribution:
        distribution = db.session.query(
            Alert.attack_type,
            func.count().label('count')
        ).group_by(Alert.attack_type).order_by(
            func.count().desc()
        ).limit(8).all()
    
    if not distribution:
        return {'labels': [], 'values': []}
    
    return {
        'labels': [d.attack_type or 'Unknown' for d in distribution],
        'values': [d.count for d in distribution]
    }


def get_severity_breakdown():
    """Get severity breakdown for chart."""
    now = datetime.utcnow()
    week_start = now - timedelta(days=7)
    
    severity_order = ['critical', 'high', 'medium', 'low', 'info']
    
    # Try recent data first
    breakdown = db.session.query(
        Alert.severity,
        func.count().label('count')
    ).filter(
        Alert.timestamp >= week_start
    ).group_by(Alert.severity).all()
    
    # If no recent data, get all data
    if not breakdown:
        breakdown = db.session.query(
            Alert.severity,
            func.count().label('count')
        ).group_by(Alert.severity).all()
    
    severity_dict = {s.severity: s.count for s in breakdown}
    
    return {
        'labels': ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'INFO'],
        'values': [severity_dict.get(s, 0) for s in severity_order]
    }


def get_top_source_ips(limit=5):
    """Get top source IPs by alert count."""
    now = datetime.utcnow()
    week_start = now - timedelta(days=7)
    
    # Try recent data first
    top_ips = db.session.query(
        Alert.source_ip,
        func.count().label('count')
    ).filter(
        Alert.timestamp >= week_start
    ).group_by(Alert.source_ip).order_by(
        func.count().desc()
    ).limit(limit).all()
    
    # If no recent data, get all data
    if not top_ips:
        top_ips = db.session.query(
            Alert.source_ip,
            func.count().label('count')
        ).group_by(Alert.source_ip).order_by(
            func.count().desc()
        ).limit(limit).all()
    
    return [{'ip': ip.source_ip, 'count': ip.count} for ip in top_ips]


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


@dashboard_bp.route('/showcase')
def showcase():
    """Project showcase with real DB counts and offline evaluation metrics."""
    total_alerts = Alert.query.count()
    attack_types = db.session.query(func.count(func.distinct(Alert.attack_type))).scalar() or 0

    report = _load_evaluation_report()
    models_eval = report.get('models', {})
    ensemble_acc = round(models_eval.get('hybrid_ensemble', {}).get('accuracy', 0.0) * 100, 2)

    def _pct(key):
        val = models_eval.get(key, {}).get('accuracy')
        return round(val * 100, 2) if isinstance(val, (int, float)) else None

    model_metrics = {
        'xgboost_multiclass': _pct('xgboost_multiclass'),
        'xgboost_binary': _pct('xgboost_binary'),
        'autoencoder': _pct('autoencoder'),
        'hybrid_ensemble': _pct('hybrid_ensemble'),
    }

    stats = {
        'total_alerts': total_alerts,
        'accuracy': ensemble_acc,
        'attack_types': attack_types,
        'ai_models': len(models_eval),
    }

    return render_template('showcase.html', stats=stats, model_metrics=model_metrics)


@dashboard_bp.route('/api/showcase/stats')
def showcase_stats():
    """Get real database counts and offline evaluation metrics for showcase."""
    total_alerts = Alert.query.count()
    attack_types = db.session.query(func.count(func.distinct(Alert.attack_type))).scalar() or 0

    report = _load_evaluation_report()
    models_eval = report.get('models', {})
    ensemble_acc = round(models_eval.get('hybrid_ensemble', {}).get('accuracy', 0.0) * 100, 2)

    return jsonify({
        'status': 'success',
        'stats': {
            'total_alerts': total_alerts,
            'accuracy': ensemble_acc,
            'attack_types': attack_types,
            'ai_models': len(models_eval),
            'evaluation_source': 'reports/evaluation_report.json' if models_eval else 'unavailable',
            'deployment_ready': bool(models_eval),
        }
    })


# ==================== Live Flow Monitor (Stage 8.6) ====================

_VALID_SEVERITIES = {'critical', 'high', 'medium', 'low', 'info'}
_VALID_STATUSES = {'processed', 'failed', 'unprocessed'}
_IP_FILTER_RE = re.compile(r'^[0-9a-fA-F.:]+$')
_PROTO_FILTER_RE = re.compile(r'^[a-zA-Z0-9_-]+$')


@dashboard_bp.route('/live')
@login_required
def live_monitor():
    """Live network-flow detection and alert monitoring view."""
    return render_template('live_monitor.html')


@dashboard_bp.route('/dashboard/live/data')
@login_required
def live_monitor_data():
    """Return validated, filtered live-flow integrity stats, alerts, and flows."""
    hours = request.args.get('hours', 24, type=int)
    if hours is None or hours < 0 or hours > 8760:
        return jsonify({'error': 'Invalid hours filter (must be 0..8760).'}), 400

    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    if page is None or page < 1:
        page = 1
    if per_page is None or per_page < 1:
        per_page = 20
    per_page = min(per_page, 50)

    attack_type = (request.args.get('attack_type') or '').strip()[:100]
    source_ip = (request.args.get('source_ip') or '').strip()[:45]
    destination_ip = (request.args.get('destination_ip') or '').strip()[:45]
    protocol = (request.args.get('protocol') or '').strip()[:20]
    severity = (request.args.get('severity') or '').strip().lower()
    proc_status = (request.args.get('status') or '').strip().lower()

    if source_ip and not _IP_FILTER_RE.match(source_ip):
        return jsonify({'error': 'Invalid source_ip filter characters.'}), 400
    if destination_ip and not _IP_FILTER_RE.match(destination_ip):
        return jsonify({'error': 'Invalid destination_ip filter characters.'}), 400
    if protocol and not _PROTO_FILTER_RE.match(protocol):
        return jsonify({'error': 'Invalid protocol filter characters.'}), 400
    if severity and severity not in _VALID_SEVERITIES:
        return jsonify({'error': f'Invalid severity filter. Allowed: {sorted(_VALID_SEVERITIES)}'}), 400
    if proc_status and proc_status not in _VALID_STATUSES:
        return jsonify({'error': f'Invalid status filter. Allowed: {sorted(_VALID_STATUSES)}'}), 400

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    cutoff = (now - timedelta(hours=hours)) if hours > 0 else None

    flow_q = NetworkFlow.query
    alert_q = Alert.query
    if cutoff is not None:
        flow_q = flow_q.filter(NetworkFlow.timestamp >= cutoff)
        alert_q = alert_q.filter(Alert.timestamp >= cutoff)

    # Data-integrity counts over time window (before per-table narrow filters)
    db_total_flows = flow_q.count()
    processed_q = flow_q.filter(
        or_(NetworkFlow.processing_status == 'processed', NetworkFlow.processing_status.is_(None))
    )
    processed_flows = processed_q.count()
    failed_flows = flow_q.filter(NetworkFlow.processing_status == 'failed').count()
    db_unprocessed_flows = flow_q.filter(NetworkFlow.processing_status == 'unprocessed').count()

    benign_flows = processed_q.filter(
        or_(
            NetworkFlow.binary_prediction == 'BENIGN',
            (NetworkFlow.binary_prediction.is_(None) & (NetworkFlow.predicted_label == 'BENIGN')),
        )
    ).count()
    detected_attacks = processed_q.filter(
        or_(
            NetworkFlow.binary_prediction == 'ATTACK',
            (
                NetworkFlow.binary_prediction.is_(None)
                & NetworkFlow.predicted_label.isnot(None)
                & (NetworkFlow.predicted_label != 'BENIGN')
            ),
        )
    ).count()

    # Apply detailed filters to flow & alert queries
    if source_ip:
        flow_q = flow_q.filter(NetworkFlow.source_ip.contains(source_ip))
        alert_q = alert_q.filter(Alert.source_ip.contains(source_ip))
    if destination_ip:
        flow_q = flow_q.filter(NetworkFlow.destination_ip.contains(destination_ip))
        alert_q = alert_q.filter(Alert.destination_ip.contains(destination_ip))
    if protocol:
        flow_q = flow_q.filter(func.upper(NetworkFlow.protocol) == protocol.upper())
        alert_q = alert_q.filter(func.upper(Alert.protocol) == protocol.upper())
    if attack_type:
        flow_q = flow_q.filter(NetworkFlow.predicted_label.ilike(f'%{attack_type}%'))
        alert_q = alert_q.filter(Alert.attack_type.ilike(f'%{attack_type}%'))
    if severity:
        alert_q = alert_q.filter(Alert.severity == severity)
    if proc_status:
        if proc_status == 'processed':
            flow_q = flow_q.filter(
                or_(NetworkFlow.processing_status == 'processed', NetworkFlow.processing_status.is_(None))
            )
        else:
            flow_q = flow_q.filter(NetworkFlow.processing_status == proc_status)
        alert_q = alert_q.filter(Alert.processing_status == proc_status)

    flow_page = flow_q.order_by(NetworkFlow.timestamp.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )
    alert_page = alert_q.order_by(Alert.timestamp.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )

    # Distributions (time-windowed)
    cat_q = db.session.query(Alert.attack_type, func.count(Alert.id))
    proto_q = db.session.query(NetworkFlow.protocol, func.count(NetworkFlow.id))
    if cutoff is not None:
        cat_q = cat_q.filter(Alert.timestamp >= cutoff)
        proto_q = proto_q.filter(NetworkFlow.timestamp >= cutoff)

    attack_categories = [
        {'attack_type': name or 'Unknown', 'count': int(cnt)}
        for name, cnt in cat_q.group_by(Alert.attack_type).order_by(func.count(Alert.id).desc()).limit(15).all()
    ]
    protocol_distribution = [
        {'protocol': proto or 'Unknown', 'count': int(cnt)}
        for proto, cnt in proto_q.group_by(NetworkFlow.protocol).order_by(func.count(NetworkFlow.id).desc()).limit(10).all()
    ]

    # Live ingestion & model manager status (never force model init on poll)
    svc = current_app.extensions.get('live_ingestion')
    mgr = current_app.extensions.get('model_manager')
    if svc is not None:
        svc_status = svc.get_status()
        svc_stats = svc.get_stats()
    else:
        svc_status = {
            'running': False,
            'model_ready': bool(mgr and mgr.is_ready()),
            'queue_size': 0,
            'queue_maxsize': 0,
            'collector_connected': False,
            'collector': {'connected': False, 'mode': 'unattached', 'health': None},
            'last_processed_at': None,
            'last_error': None,
        }
        svc_stats = {
            'flows_submitted': 0,
            'flows_processed': 0,
            'threats_detected': 0,
            'benign_detected': 0,
            'invalid_flows_rejected': 0,
            'duplicates_skipped': 0,
            'dropped_queue_full': 0,
            'inference_errors': 0,
            'db_errors': 0,
            'queue_size': 0,
        }

    queued_unprocessed = int(svc_status.get('queue_size', 0))
    total_unprocessed = db_unprocessed_flows + queued_unprocessed

    return jsonify({
        'success': True,
        'integrity_counts': {
            'observed_flows': db_total_flows + queued_unprocessed,
            'processed_flows': processed_flows,
            'failed_flows': failed_flows,
            'unprocessed_flows': total_unprocessed,
            'benign_flows': benign_flows,
            'detected_attacks': detected_attacks,
        },
        'live_status': svc_status,
        'live_stats': svc_stats,
        'attack_categories': attack_categories,
        'protocol_distribution': protocol_distribution,
        'recent_alerts': [a.to_dict(include_explanation=True) for a in alert_page.items],
        'recent_flows': [f.to_dict(include_explanation=True) for f in flow_page.items],
        'pagination': {
            'page': page,
            'per_page': per_page,
            'total_flows': flow_page.total,
            'total_alerts': alert_page.total,
            'pages': max(flow_page.pages, alert_page.pages, 1),
        },
        'timestamp': datetime.now(timezone.utc).isoformat(),
    })
