"""
AI-NIDS Flask Application Factory
==================================
Main application package initialization.
"""

import os
import time
import logging
from datetime import datetime, timezone
from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager
from flask_wtf.csrf import CSRFProtect
from flask_cors import CORS

from config import config, Config
from utils.hardware import get_hardware_info

# Initialize extensions
db = SQLAlchemy()
login_manager = LoginManager()
csrf = CSRFProtect()

# Configure login manager
login_manager.login_view = 'auth.login'
login_manager.login_message = 'Please log in to access this page.'
login_manager.login_message_category = 'info'


def create_app(config_name=None):
    """
    Application factory function.
    
    Args:
        config_name: Configuration name ('development', 'testing', 'production')
    
    Returns:
        Flask application instance
    """
    if config_name is None:
        config_name = os.environ.get('FLASK_ENV', 'development')
    
    # Create Flask app
    app = Flask(__name__)
    
    # Load configuration and active deployment profile
    app.config.from_object(config[config_name])
    config[config_name].init_app(app)
    app.config['HARDWARE_INFO'] = get_hardware_info()
    app.config['APP_START_TIME'] = datetime.now(timezone.utc)
    app.config['APP_START_MONOTONIC'] = time.monotonic()
    
    # Initialize extensions
    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)
    cors_origins = app.config.get('CORS_ORIGINS', ['http://localhost:5000', 'http://127.0.0.1:5000'])
    CORS(app, resources={r"/api/*": {"origins": cors_origins}})
    
    # Register security headers
    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault('X-Content-Type-Options', 'nosniff')
        response.headers.setdefault('X-Frame-Options', 'SAMEORIGIN')
        response.headers.setdefault('Referrer-Policy', 'strict-origin-when-cross-origin')
        response.headers.setdefault(
            'Content-Security-Policy',
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' 'unsafe-eval' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com https://fonts.googleapis.com; "
            "font-src 'self' data: https://cdn.jsdelivr.net https://cdnjs.cloudflare.com https://fonts.gstatic.com; "
            "img-src 'self' data: https:; "
            "connect-src 'self'"
        )
        return response
    
    # Setup logging
    setup_logging(app)
    
    # Register blueprints
    register_blueprints(app)
    
    # Register error handlers
    register_error_handlers(app)
    
    # Create database tables & configure SQLite WAL mode for file-backed DBs
    with app.app_context():
        if (
            db.engine.dialect.name == 'sqlite'
            and ':memory:' not in str(db.engine.url)
            and app.config.get('SQLITE_WAL_MODE', True)
        ):
            from sqlalchemy import event
            busy_ms = int(app.config.get('SQLITE_BUSY_TIMEOUT_MS', 5000))

            def _set_sqlite_pragmas(dbapi_conn, _connection_record):
                cursor = dbapi_conn.cursor()
                cursor.execute('PRAGMA journal_mode=WAL;')
                cursor.execute('PRAGMA synchronous=NORMAL;')
                cursor.execute(f'PRAGMA busy_timeout={busy_ms};')
                cursor.execute('PRAGMA foreign_keys=ON;')
                cursor.close()

            event.listen(db.engine, 'connect', _set_sqlite_pragmas)
            with db.engine.connect() as conn:
                conn.exec_driver_sql('PRAGMA journal_mode=WAL;')
                conn.exec_driver_sql('PRAGMA synchronous=NORMAL;')
                conn.exec_driver_sql(f'PRAGMA busy_timeout={busy_ms};')
                conn.exec_driver_sql('PRAGMA foreign_keys=ON;')

        db.create_all()
        from app.models.migrations import run_schema_migrations
        run_schema_migrations(db.engine)
        
        # Create default admin user only in non-production or when SEED_DEFAULT_ADMIN=1
        seed_admin = (config_name != 'production') or (os.environ.get('SEED_DEFAULT_ADMIN') == '1')
        if seed_admin:
            from app.models.database import User
            if not User.query.filter_by(username='admin').first():
                admin = User(
                    username='admin',
                    email='admin@ainids.local',
                    role='admin'
                )
                admin.set_password('admin123')  # Change in production!
                db.session.add(admin)
                db.session.commit()
                app.logger.info('Created default admin user')
    
    # Register CLI commands
    register_cli_commands(app)
    
    # Register custom Jinja filters
    register_template_filters(app)
    
    # Initialize shared ModelManager once per app (unless SKIP_MODEL_INIT is True)
    if not app.config.get('SKIP_MODEL_INIT', False):
        from ml.inference.model_manager import ModelManager
        ModelManager.init_app(app)
    
    app.logger.info(
        f"AI-NIDS initialized in {config_name} mode (profile={app.config.get('AI_NIDS_PROFILE')})"
    )
    
    return app


def setup_logging(app):
    """Configure application logging."""
    log_level = getattr(logging, app.config.get('LOG_LEVEL', 'INFO'))
    log_format = app.config.get('LOG_FORMAT', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Configure root logger
    logging.basicConfig(
        level=log_level,
        format=log_format
    )
    
    # Configure file handler if log file specified
    log_file = app.config.get('LOG_FILE')
    if log_file:
        from pathlib import Path
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(logging.Formatter(log_format))
        app.logger.addHandler(file_handler)


def register_blueprints(app):
    """Register all application blueprints."""
    from app.routes.dashboard import dashboard_bp
    from app.routes.auth import auth_bp
    from app.routes.api import api_bp
    from app.routes.alerts import alerts_bp
    from app.routes.analytics import analytics_bp
    from app.routes.ai_models import ai_models_bp
    
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(auth_bp, url_prefix='/auth')
    app.register_blueprint(api_bp, url_prefix='/api/v1')
    app.register_blueprint(alerts_bp, url_prefix='/alerts')
    app.register_blueprint(analytics_bp, url_prefix='/analytics')
    app.register_blueprint(ai_models_bp)
    
    # Exempt API blueprint from CSRF protection
    csrf.exempt(api_bp)


def register_error_handlers(app):
    """Register error handlers."""
    from flask import render_template, jsonify, request
    
    @app.errorhandler(400)
    def bad_request(error):
        if request.path.startswith('/api/'):
            return jsonify({'error': 'Bad Request', 'message': str(error)}), 400
        return render_template('errors/400.html'), 400
    
    @app.errorhandler(401)
    def unauthorized(error):
        if request.path.startswith('/api/'):
            return jsonify({'error': 'Unauthorized', 'message': 'Authentication required'}), 401
        return render_template('errors/401.html'), 401
    
    @app.errorhandler(403)
    def forbidden(error):
        if request.path.startswith('/api/'):
            return jsonify({'error': 'Forbidden', 'message': 'Access denied'}), 403
        return render_template('errors/403.html'), 403
    
    @app.errorhandler(404)
    def not_found(error):
        if request.path.startswith('/api/'):
            return jsonify({'error': 'Not Found', 'message': 'Resource not found'}), 404
        return render_template('errors/404.html'), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        db.session.rollback()
        if request.path.startswith('/api/'):
            return jsonify({'error': 'Internal Server Error', 'message': 'An unexpected error occurred'}), 500
        return render_template('errors/500.html'), 500


def register_cli_commands(app):
    """Register CLI commands."""
    
    @app.cli.command('init-db')
    def init_db():
        """Initialize the database."""
        db.create_all()
        from app.models.migrations import run_schema_migrations
        run_schema_migrations(db.engine)
        print('Database initialized.')
    
    @app.cli.command('create-admin')
    def create_admin():
        """Create admin user."""
        from app.models.database import User
        
        username = input('Username: ')
        email = input('Email: ')
        password = input('Password: ')
        
        user = User(username=username, email=email, role='admin')
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        print(f'Admin user {username} created.')
    
    @app.cli.command('train-models')
    def train_models():
        """Train ML models."""
        from ml.training.trainer import ModelTrainer
        trainer = ModelTrainer()
        trainer.train_all()
        print('Models trained successfully.')

    import click

    @app.cli.command('prune-records')
    @click.option('--days', default=None, type=int, help='Retention window in days (defaults to RETENTION_DAYS).')
    @click.option('--execute', is_flag=True, default=False, help='Actually delete records instead of dry-run.')
    def prune_records(days, execute):
        """Prune old NetworkFlow records."""
        from utils.retention import prune_old_records
        retention_days = days if days is not None else int(app.config.get('RETENTION_DAYS', 30))
        res = prune_old_records(retention_days=retention_days, dry_run=not execute)
        print(res)

    @app.cli.command('db-migrate')
    def db_migrate():
        """Apply idempotent schema migrations."""
        from app.models.migrations import run_schema_migrations
        res = run_schema_migrations(db.engine)
        print(res)

    @app.cli.command('cleanup-retention')
    @click.option('--days', default=None, type=int, help='Flow retention window in days.')
    @click.option('--alert-days', default=None, type=int, help='Alert retention window in days.')
    @click.option('--include-unresolved', is_flag=True, default=False, help='Also purge unresolved alerts.')
    def cleanup_retention_cmd(days, alert_days, include_unresolved):
        """Delete expired NetworkFlow and Alert records."""
        from app.models.retention import cleanup_expired_records
        res = cleanup_expired_records(
            retention_days=days,
            alert_retention_days=alert_days,
            include_unresolved_alerts=include_unresolved,
        )
        print(res)


def register_template_filters(app):
    """Register custom Jinja2 template filters."""
    
    @app.template_filter('format_number')
    def format_number(value):
        """Format number with thousands separator."""
        try:
            return '{:,}'.format(int(value or 0))
        except (ValueError, TypeError):
            return '0'
    
    @app.template_filter('number_format')
    def number_format(value):
        """Format number with thousands separator (alias)."""
        try:
            return '{:,}'.format(int(value or 0))
        except (ValueError, TypeError):
            return '0'
    
    @app.template_filter('abs_value')
    def abs_value(value):
        """Return absolute value."""
        try:
            return abs(float(value or 0))
        except (ValueError, TypeError):
            return 0
    
    @app.template_filter('clamp')
    def clamp(value, min_val=0, max_val=100):
        """Clamp a value between min and max."""
        try:
            val = float(value or 0)
            return max(min_val, min(max_val, val))
        except (ValueError, TypeError):
            return min_val
    
    @app.template_filter('percentage')
    def percentage(value, total=100):
        """Calculate percentage with clamping to 100."""
        try:
            if total == 0:
                return 0
            pct = (float(value or 0) / float(total)) * 100
            return min(100, max(0, pct))
        except (ValueError, TypeError):
            return 0
