"""Flask application factory for the CEEW energy dashboard."""

from flask import Flask

from ceew_energy.web.routes import dashboard


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_mapping(TESTING=False)
    if test_config:
        app.config.update(test_config)
    app.register_blueprint(dashboard)
    return app
