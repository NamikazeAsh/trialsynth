"""Replace the database with a trialsynth release.

    python -m trialsynth.trialkg.db.load ~/.data/trialsynth/releases/<release_id>

Checks the release against its manifest, stops Neo4j, imports every thin/ and
full/ file with neo4j-admin (this replaces the whole database), starts Neo4j
and builds the indexes. Rollback is loading the previous release folder.
"""

import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

from neo4j import GraphDatabase

from trialsynth.trialkg.db import config

logger = logging.getLogger(__name__)

COMPOSE = Path(__file__).resolve().parents[4] / "docker" / "docker-compose.yml"


# ---------------------------------------------------------------------------
# Release checks
# ---------------------------------------------------------------------------


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file.

    Parameters
    ----------
    path :
        The file to hash.

    Returns
    -------
    :
        The hex digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(release: Path) -> dict:
    """Check every file hash and the embedding model against the manifest.

    Parameters
    ----------
    release :
        The release folder, containing manifest.json.

    Returns
    -------
    :
        The parsed manifest.

    Raises
    ------
    SystemExit
        If the release was embedded with another model or a file does not
        match its hash.
    """
    manifest = json.loads((release / "manifest.json").read_text())
    if manifest.get("embedding_model") != config.EMBED_MODEL:
        raise SystemExit(
            f"release embedded with {manifest.get('embedding_model')!r}, "
            f"trialkg is configured for {config.EMBED_MODEL!r}"
        )
    for name, digest in manifest["files"].items():
        if sha256(release / name) != digest:
            raise SystemExit(f"{name} does not match the manifest")
    return manifest


# ---------------------------------------------------------------------------
# Import, schema and flags
# ---------------------------------------------------------------------------


def import_args(manifest: dict) -> list[str]:
    """Return the neo4j-admin import arguments for a release.

    Every file carries its own header, label and type columns, so each one
    is passed as is.

    Parameters
    ----------
    manifest :
        The release manifest.

    Returns
    -------
    :
        One ``--nodes`` or ``--relationships`` argument per file.
    """
    args = []
    for name in manifest["files"]:
        kind = (
            "--nodes"
            if Path(name).name.startswith("nodes_")
            else "--relationships"
        )
        args.append(f"{kind}=/import/{name}")
    return args


def schema(manifest: dict) -> list[str]:
    """Return the constraint and index statements for a release.

    Parameters
    ----------
    manifest :
        The release manifest; its node files give the labels and
        ``embedding_dims`` the vector index size.

    Returns
    -------
    :
        Cypher statements, each safe to run again.
    """
    labels = sorted(
        {
            Path(n).name.removeprefix("nodes_").removesuffix(".tsv.gz")
            for n in manifest["files"]
            if Path(n).name.startswith("nodes_")
        }
    )
    return [
        *(
            f"CREATE CONSTRAINT {label}_id IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.id IS UNIQUE"
            for label in labels
        ),
        # browse_trials filters.
        *(
            f"CREATE INDEX {label}_{prop} IF NOT EXISTS "
            f"FOR (n:{label}) ON (n.{prop})"
            for label, prop in [
                ("ClinicalTrial", "phase"),
                ("ClinicalTrial", "status"),
                ("ClinicalTrial", "study_type"),
                ("ClinicalTrial", "start_year"),
                ("TrialSite", "country"),
            ]
        ),
        "CREATE FULLTEXT INDEX criterion_text IF NOT EXISTS "
        "FOR (n:TrialCriterion) ON EACH [n.text] "
        "OPTIONS {indexConfig: "
        "{`fulltext.analyzer`: 'standard-no-stop-words'}}",
        "CREATE FULLTEXT INDEX entity_name IF NOT EXISTS "
        "FOR (n:BioEntity) ON EACH [n.name]",
        "CREATE VECTOR INDEX text_embedding IF NOT EXISTS "
        "FOR (n:TextEmbedding) ON n.embedding "
        "OPTIONS {indexConfig: {"
        f"`vector.dimensions`: {manifest['embedding_dims']}, "
        "`vector.similarity_function`: 'cosine'}}",
    ]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def compose(*args):
    """Run a docker compose command against docker/docker-compose.yml."""
    env = {**os.environ, "NEO4J_PASSWORD": config.NEO4J_PASSWORD}
    logger.info("$ docker compose %s", " ".join(args))
    subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), *args], env=env, check=True
    )


def load(release: Path):
    """Replace the Neo4j database with a release.

    Parameters
    ----------
    release :
        The release folder, as trialsynth writes it.
    """
    release = release.expanduser().resolve()
    manifest = verify(release)
    t0 = time.time()
    compose("stop", "neo4j")
    compose(
        "run",
        "--rm",
        "--no-deps",
        "-v",
        f"{release}:/import:ro",
        "neo4j",
        "neo4j-admin",
        "database",
        "import",
        "full",
        "neo4j",
        "--overwrite-destination",
        "--delimiter=TAB",
        "--array-delimiter=;",
        *import_args(manifest),
    )
    compose("up", "-d", "neo4j")
    with GraphDatabase.driver(
        config.NEO4J_URL, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
    ) as driver:
        for _ in range(120):
            try:
                driver.verify_connectivity()
                break
            except Exception:
                time.sleep(1)
        for stmt in schema(manifest):
            driver.execute_query(stmt)
        driver.execute_query("CALL db.awaitIndexes(7200)")
    # Running services cache counts from the old graph; does nothing to a
    # service that is not up.
    compose("restart", "app")
    logger.info(
        "Loaded release %s in %.0fs", manifest["release_id"], time.time() - t0
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    load(Path(sys.argv[1]))
