"""Neo4j client, cut down from indra_cogex.client.neo4j_client.

Kept from CoGEx: Neo4jClient (ping, query_tx, query_tx_with_keys, query_nodes,
neo4j_to_node), autoclient, do_cypher_tx_with_keys and Node. Added:
query_node, for queries that return at most one node. The CoGEx trial
queries use only these. Dropped: write methods, INDRA Agent and Relation
helpers, embedding helpers and anything that needs the indra package.

Two changes from CoGEx: settings come from trialsynth.trialkg.db.config instead of the
INDRA config file, and autoclient reuses one shared client instead of opening
a new driver on every call (fine for a script, too slow for a web app).
Every query runs in a read transaction, so the server rejects writes.
"""

import inspect
import logging
from functools import lru_cache, wraps
from typing import Any, Collection, Mapping

import neo4j.graph
from neo4j import GraphDatabase, ManagedTransaction

from trialsynth.trialkg.db import config

__all__ = [
    "Neo4jClient",
    "Node",
    "TrialkgDatabaseError",
    "autoclient",
    "get_client",
]

logger = logging.getLogger(__name__)

# Recycle pooled connections before typical idle timeouts (load balancers,
# proxies).
MAX_CONNECTION_LIFETIME_SECONDS = 3 * 60


class TrialkgDatabaseError(Exception):
    pass


class Node:
    """A graph node, with its id split into namespace and identifier.

    Parameters
    ----------
    db_ns :
        The namespace, e.g. HGNC.
    db_id :
        The identifier within the namespace.
    labels :
        The node's Neo4j labels.
    data :
        The node's other properties.
    """

    def __init__(
        self,
        db_ns: str,
        db_id: str,
        labels: Collection[str],
        data: Mapping[str, Any] | None = None,
    ):
        if not db_ns or not db_id:
            raise ValueError("Missing namespace or ID.")
        self.db_ns = db_ns
        self.db_id = db_id
        self.labels = labels
        self.data = dict(data) if data else {}

    def grounding(self) -> tuple[str, str]:
        """Return the node's (namespace, identifier) pair."""
        return self.db_ns, self.db_id

    def to_json(self):
        """Return the node in the shape of CoGEx's Node.to_json.

        The templates ported from CoGEx read this shape.
        """
        return {
            "labels": list(self.labels),
            "data": {**self.data, "db_ns": self.db_ns, "db_id": self.db_id},
        }


class Neo4jClient:
    """A read-only client to the Neo4j database.

    Parameters
    ----------
    url :
        The bolt URL of the database. Default: ``config.NEO4J_URL``.
    auth :
        The (user, password) pair. Default: the user and password in
        ``trialkg.db.config``.
    """

    def __init__(
        self, url: str | None = None, auth: tuple[str, str] | None = None
    ):
        self.url = url or config.NEO4J_URL
        logger.debug("Connecting to %s...", self.url)
        self.driver = GraphDatabase.driver(
            self.url,
            auth=auth or (config.NEO4J_USER, config.NEO4J_PASSWORD),
            max_connection_lifetime=MAX_CONNECTION_LIFETIME_SECONDS,
        )
        try:
            self.driver.verify_connectivity()
        except Exception as e:
            self.driver.close()
            raise TrialkgDatabaseError(
                f"Could not connect to Neo4j at {self.url}"
            ) from e
        logger.debug("Connected.")

    def close(self):
        """Close the driver and its connections."""
        self.driver.close()

    def ping(self) -> bool:
        """Return True if the database answers a ping."""
        try:
            return bool(self.query_tx("CALL db.ping()", squeeze=True)[0])
        except Exception:
            logger.warning("Neo4j ping failed", exc_info=True)
            return False

    def query_tx(
        self, query: str, squeeze: bool = False, **query_params
    ) -> list:
        """Run a read-only query and return its rows.

        Parameters
        ----------
        query :
            The Cypher query.
        squeeze :
            Return only the first column of each row. Default: False.
        **query_params :
            The query parameters.

        Returns
        -------
        :
            One list of values per row, or one value per row if squeeze.
        """
        _, values = self.query_tx_with_keys(query, **query_params)
        return [v[0] for v in values] if squeeze else values

    def query_tx_with_keys(
        self, query: str, **query_params
    ) -> tuple[list[str], list[list]]:
        """Run a read-only query and return its column names and rows.

        Parameters
        ----------
        query :
            The Cypher query.
        **query_params :
            The query parameters.

        Returns
        -------
        :
            The column names, and one list of values per row.
        """
        logger.debug("Running query: %s", query)
        with self.driver.session() as session:
            return session.execute_read(
                do_cypher_tx_with_keys, query, **query_params
            )

    def query_nodes(self, query: str, **query_params) -> list[Node]:
        """Run a read-only query whose one column is a node.

        Parameters
        ----------
        query :
            The Cypher query.
        **query_params :
            The query parameters.

        Returns
        -------
        :
            The nodes, one per row.
        """
        return [
            self.neo4j_to_node(n)
            for n in self.query_tx(query, squeeze=True, **query_params)
        ]

    def query_node(self, query: str, **query_params) -> Node | None:
        """Run a read-only query whose one column is a node; the first node.

        Parameters
        ----------
        query :
            The Cypher query.
        **query_params :
            The query parameters.

        Returns
        -------
        :
            The node of the first row, or None if there are no rows.
        """
        nodes = self.query_nodes(query, **query_params)
        return nodes[0] if nodes else None

    @staticmethod
    def neo4j_to_node(neo4j_node: neo4j.graph.Node) -> Node:
        """Convert a Neo4j node to a Node.

        Parameters
        ----------
        neo4j_node :
            The node, as the driver returns it.

        Returns
        -------
        :
            The node, with its prefix:id id split into namespace and id.
        """
        props = dict(neo4j_node)
        # Graph ids are prefix:id (clinicaltrials:NCT1, hgnc:1100,
        # pubmed:1#arm0). CoGEx maps the prefix back to INDRA's namespace
        # with the indra package; here the prefix is upper-cased, CoGEx's
        # fallback for unknown prefixes.
        db_ns, db_id = props.pop("id").split(":", 1)
        return Node(db_ns.upper(), db_id, neo4j_node.labels, props)


@lru_cache(maxsize=1)
def get_client() -> Neo4jClient:
    """Return the shared client, creating it on first use."""
    return Neo4jClient()


def autoclient(func):
    """Fill a function's keyword-only ``client`` with the shared client.

    Parameters
    ----------
    func :
        A function with a keyword-only ``client`` argument.

    Returns
    -------
    :
        The function, passing ``get_client()`` when ``client`` is not given.
    """
    param = inspect.signature(func).parameters.get("client")
    if param is None or param.kind != inspect.Parameter.KEYWORD_ONLY:
        raise ValueError(
            f"{func.__name__} needs a keyword-only `client` argument"
        )

    @wraps(func)
    def wrapped(*args, **kwargs):
        if kwargs.get("client") is None:
            kwargs["client"] = get_client()
        return func(*args, **kwargs)

    return wrapped


def do_cypher_tx_with_keys(
    tx: ManagedTransaction, query: str, **query_params
) -> tuple[list[str], list[list]]:
    """Run a query in a transaction; the column names and rows."""
    result = tx.run(query, parameters=query_params)
    return list(result.keys()), [record.values() for record in result]
