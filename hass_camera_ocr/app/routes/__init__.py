"""Routes package. Registers all Flask API routes."""

from routes.system import register_system_routes
from routes.values import register_values_routes
from routes.cameras import register_cameras_routes
from routes.capture import register_capture_routes
from routes.templates_routes import register_templates_routes
from routes.saved_rois import register_saved_rois_routes
from routes.views import register_views_routes
from routes.discovery_routes import register_discovery_routes
from routes.ai_routes import register_ai_routes
from routes.ml_routes import register_ml_routes
from routes.ptz_routes import register_ptz_routes


def register_routes(app, processor):
    """Register all API routes with the Flask app."""
    register_system_routes(app, processor)
    register_values_routes(app, processor)
    register_cameras_routes(app, processor)
    register_capture_routes(app, processor)
    register_templates_routes(app, processor)
    register_saved_rois_routes(app, processor)
    register_views_routes(app, processor)
    register_discovery_routes(app, processor)
    register_ai_routes(app, processor)
    register_ml_routes(app, processor)
    register_ptz_routes(app, processor)
