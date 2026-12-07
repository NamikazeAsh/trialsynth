"""trialkg settings, read with pystow like the rest of trialsynth.

Each key comes from the environment (TRIALSYNTH_NEO4J_URL, ...) or the
[trialsynth] section of ~/.config/trialsynth.ini. The defaults match
docker/docker-compose.yml.
"""

import pystow


def _get(key: str, default: str) -> str:
    return pystow.get_config("trialsynth", key, default=default)


NEO4J_URL = _get("neo4j_url", "bolt://localhost:7687")
NEO4J_USER = _get("neo4j_user", "neo4j")
NEO4J_PASSWORD = _get("neo4j_password", "trialkg-local")
# The release builder embeds with this model and load.py refuses a release
# embedded with another one.
EMBED_MODEL = _get("embed_model", "sentence-transformers/all-MiniLM-L6-v2")
