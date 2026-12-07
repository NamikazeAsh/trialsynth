"""The trialkg web app.

Serves the trial results page, the REST API at /api and its docs at /openapi.
"""

import click
from flask import render_template
from flask_openapi3 import Info, OpenAPI

from trialsynth.trialkg.db.client import get_client
from trialsynth.trialkg.web.api import api_blueprint
from trialsynth.trialkg.web.trial_results import trial_results_blueprint

__all__ = ["app"]

app = OpenAPI(
    __name__,
    info=Info(title="trialkg", version="0.1.0"),
    doc_prefix="/openapi",
)
app.register_api(api_blueprint)
app.register_blueprint(trial_results_blueprint)


# Plain Flask routes, so they stay out of the API docs.
@app.route("/")
def index():
    """The trial explorer; it reads everything through /api."""
    return render_template("explorer.html")


@app.route("/health")
def health():
    """Report whether Neo4j answers; 503 if it does not."""
    try:
        ok = get_client().ping()
    except Exception:  # Neo4j not reachable yet, so no client.
        ok = False
    return {"neo4j": ok}, 200 if ok else 503


@click.command()
@click.option(
    "--host",
    default="127.0.0.1",
    show_default=True,
    help="Address to bind the server to.",
)
@click.option(
    "--port",
    default=8000,
    show_default=True,
    help="Port to run the server on.",
)
@click.option(
    "--debug/--no-debug",
    default=False,
    show_default=True,
    help="Enable or disable Flask debug mode.",
)
def main(host, port, debug):
    """Run the Flask development server; production runs gunicorn."""
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
