"""Every read trialkg serves. The REST API and the trial results page
all call these functions.

Functions marked @query are public: each has a REST route in
trialkg.web.api, built from its parameters and docstring. The
rest serve only the trial results page.

Ported from indra_cogex.client.queries (the trial result functions) and from
trialkg-db-bench (the cross-trial queries). One change from CoGEx: node
arguments are CURIE strings ("pubmed:123#result") instead of (namespace, id)
tuples, so an API caller can pass back an id it got from another call.
"""

import inspect
import re
from functools import lru_cache
from typing import Annotated, Any

from pydantic import Field

from trialsynth.trialkg.db.client import Neo4jClient, Node, autoclient

# has_publication edge r to a results paper (PubMed names the trial, or the
# registry lists it as a result); other references are background.
RESULTS_LINK = "(r.source = 'pubmed' OR r.ref_type IN ['RESULT', 'DERIVED'])"
# Results papers that count towards a trial's flags and filters.
TRIAL_RESULTS = "(r.source = 'pubmed' OR r.ref_type = 'DERIVED')"
# A paper result with something extracted (a study summary, arms, outcomes,
# criteria, ...), not just an empty node.
HAS_RESULT = (
    "-[:has_trial_result]->(x WHERE trim(coalesce(x.study_info, '')) <> '' "
    "OR EXISTS { (x)-->() })"
)

__all__ = ["QUERIES", "query", "to_json"]

QUERIES = []

Pmid = Annotated[
    str, Field(description="PubMed ID, digits only, e.g. 33264544")
]
Trial = Annotated[
    str, Field(description="Trial id, e.g. clinicaltrials:NCT01234567")
]
Result = Annotated[
    str,
    Field(
        description="TrialResult id: pubmed:<pmid>#result or "
        "clinicaltrials:<nct>#result"
    ),
]
Arm = Annotated[
    str, Field(description="TrialArm id, e.g. pubmed:33264544#arm0")
]
Comparison = Annotated[
    str,
    Field(
        description="TrialStatisticalComparison id, e.g. pubmed:33264544#cmp0"
    ),
]
Gene = Annotated[str, Field(description="Gene CURIE, e.g. hgnc:3236")]
Drug = Annotated[
    str, Field(description="Drug CURIE, e.g. chebi:45783 or mesh:D000068878")
]
Disease = Annotated[
    str, Field(description="Condition CURIE, e.g. mesh:D001943")
]
Limit = Annotated[
    int, Field(ge=1, le=1000, description="Maximum number of rows")
]
Entity = Annotated[
    str,
    Field(
        description="Gene, drug, condition or adverse event CURIE, "
        "e.g. hgnc:3236"
    ),
]
CriterionText = Annotated[
    str,
    Field(
        description="Word or phrase to find in eligibility criteria, "
        "e.g. pregnancy"
    ),
]
EntityText = Annotated[
    str,
    Field(
        description="Start of a gene, drug or condition name, "
        "e.g. 'breast canc'"
    ),
]
EntityLimit = Annotated[int, Field(ge=1, le=50)]
MeaningText = Annotated[
    str,
    Field(description="Free text, e.g. 'statin therapy after heart attack'"),
]
MeaningLimit = Annotated[
    int, Field(ge=1, le=100, description="Maximum number of hits")
]


def query(func):
    """Expose a function as a REST route.

    Parameters
    ----------
    func :
        A function with a keyword-only ``client`` argument, which the shared
        client fills when the caller leaves it out.

    Returns
    -------
    :
        The wrapped function, also added to ``QUERIES``.
    """
    func = autoclient(func)
    QUERIES.append(func)
    return func


def public_signature(func) -> inspect.Signature:
    """Return the signature callers of a query function see.

    Parameters
    ----------
    func :
        A function registered with ``query``.

    Returns
    -------
    :
        The function's signature without ``client`` and without a return
        type.
    """
    sig = inspect.signature(func)
    return sig.replace(
        parameters=[p for n, p in sig.parameters.items() if n != "client"],
        return_annotation=inspect.Signature.empty,
    )


def to_json(value: Any) -> Any:
    """Convert a query's return value to JSON-serializable data.

    Parameters
    ----------
    value :
        A Node, or a dict, list or tuple that may contain Nodes.

    Returns
    -------
    :
        The value with every Node replaced by ``{"id", "labels",
        **properties}``; the id can be passed to other queries.
    """
    if isinstance(value, Node):
        return {
            "id": f"{value.db_ns.lower()}:{value.db_id}",
            "labels": sorted(value.labels),
            **value.data,
        }
    if isinstance(value, dict):
        return {k: to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    return value


def _rows(client: Neo4jClient, cypher: str, **params) -> list[dict]:
    keys, values = client.query_tx_with_keys(cypher, **params)
    return [dict(zip(keys, v)) for v in values]


# ---------------------------------------------------------------------------
# One entity, trial or paper
# ---------------------------------------------------------------------------


@query
def get_entity(curie: Entity, *, client: Neo4jClient) -> Node | None:
    """Return one BioEntity (its name), or nothing if the graph lacks it."""
    return client.query_node(
        "MATCH (e:BioEntity {id: $id}) RETURN e", id=curie
    )


@query
def get_trial(trial: Trial, *, client: Neo4jClient) -> Node | None:
    """Return one registry trial: title, status, phase, design and dates."""
    return client.query_node(
        "MATCH (t:ClinicalTrial {id: $trial}) RETURN t", trial=trial
    )


@query
def get_drugs_for_trial(trial: Trial, *, client: Neo4jClient) -> list[Node]:
    """Return the drugs a trial tests (registry interventions,
    ChEBI/DrugBank/MeSH)."""
    return client.query_nodes(
        "MATCH (:ClinicalTrial {id: $trial})"
        "-[:has_intervention]->(e:BioEntity) RETURN e",
        trial=trial,
    )


@query
def get_diseases_for_trial(trial: Trial, *, client: Neo4jClient) -> list[Node]:
    """Return the conditions a trial studies."""
    return client.query_nodes(
        "MATCH (:ClinicalTrial {id: $trial})"
        "-[:has_condition]->(e:BioEntity) RETURN e",
        trial=trial,
    )


@query
def get_trial_result_for_pmid(
    pmid: Pmid, *, client: Neo4jClient
) -> list[Node]:
    """Return the trial result extracted from a publication's abstract."""
    return client.query_nodes(
        "MATCH (:Publication {id: $pub_id})"
        "-[:has_trial_result]->(r:TrialResult) RETURN r",
        pub_id=f"pubmed:{pmid}",
    )


@query
def get_trial_result_for_trial(
    trial: Trial, *, client: Neo4jClient
) -> list[Node]:
    """Return the trial result extracted from a trial's ClinicalTrials.gov
    record."""
    return client.query_nodes(
        "MATCH (:ClinicalTrial {id: $trial})"
        "-[:has_trial_result]->(r:TrialResult) RETURN r",
        trial=trial,
    )


@query
def get_publications_for_trial(
    trial: Trial, *, client: Neo4jClient
) -> list[dict]:
    """Return a trial's linked papers, one row each: the sources that linked
    it, their ref_types, whether it is a results paper (RESULTS_LINK) and
    whether results were extracted from the abstract (HAS_RESULT), with the
    extracted study summary. Papers with extracted results come first, results
    papers first among them."""
    return _rows(
        client,
        f"""\
        MATCH (:ClinicalTrial {{id: $trial}})-[r:has_publication]->
              (p:Publication)
        WITH p, r, {RESULTS_LINK} AS link
        WITH p, collect(DISTINCT r.source) AS sources,
             collect(DISTINCT r.ref_type) AS ref_types,
             any(x IN collect(link) WHERE x) AS results_paper
        RETURN p.id AS id, sources, ref_types, results_paper,
               EXISTS {{ (p){HAS_RESULT} }} AS has_result,
               COLLECT {{ MATCH (p)-[:has_trial_result]->(x)
                          RETURN x.study_info ORDER BY x.id LIMIT 1 }}[0]
                   AS study_info
        ORDER BY has_result DESC, results_paper DESC, id""",
        trial=trial,
    )


@query
def get_sites_for_trial(trial: Trial, *, client: Neo4jClient) -> list[Node]:
    """Return a trial's sites: facility, city, state, country and the
    registry's latitude and longitude (missing when the registry has no
    geocode), by country and city."""
    return client.query_nodes(
        "MATCH (:ClinicalTrial {id: $trial})-[:has_site]->(s:TrialSite) "
        "RETURN s ORDER BY s.country, s.city, s.facility",
        trial=trial,
    )


@query
def get_site_countries(*, client: Neo4jClient) -> list[dict]:
    """Return every country with trial sites and its number of sites, most
    first. browse_trials matches country names exactly as given here."""
    return _rows(
        client,
        """\
        MATCH (s:TrialSite) WHERE s.country IS NOT NULL
        RETURN s.country AS country, count(*) AS sites
        ORDER BY sites DESC, country""",
    )


# ---------------------------------------------------------------------------
# Parts of one trial result
# ---------------------------------------------------------------------------


@query
def get_arms_for_trial_result(
    trial_result: Result, *, client: Neo4jClient
) -> list[Node]:
    """Return the arms (planned groups) of a trial result."""
    return client.query_nodes(
        "MATCH (:TrialResult {id: $result_id})-[:has_arm]->(a:TrialArm) "
        "RETURN a",
        result_id=trial_result,
    )


@query
def get_as_run_arms_for_trial_result(
    trial_result: Result, *, client: Neo4jClient
) -> list[Node]:
    """Return the arms as actually run (drug, dose, route, schedule);
    registry results only."""
    return client.query_nodes(
        "MATCH (:TrialResult {id: $result_id})"
        "-[:has_as_run_arm]->(a:TrialAsRunArm) RETURN a",
        result_id=trial_result,
    )


@query
def get_metrics_for_arm(
    trial_result: Result, arm: Arm | None = None, *, client: Neo4jClient
) -> list[Node]:
    """Return the metrics of one arm, or of every arm of the trial result."""
    if arm is not None:
        return client.query_nodes(
            "MATCH (:TrialArm {id: $arm_id})-[:has_metric]->(m:TrialMetric) "
            "RETURN m",
            arm_id=arm,
        )
    return client.query_nodes(
        "MATCH (:TrialResult {id: $result_id})-[:has_arm]->(:TrialArm)"
        "-[:has_metric]->(m:TrialMetric) RETURN m",
        result_id=trial_result,
    )


@query
def get_adverse_events_for_arm(arm: Arm, *, client: Neo4jClient) -> list[Node]:
    """Return the adverse events reported for one arm."""
    return client.query_nodes(
        "MATCH (:TrialArm {id: $arm_id})"
        "-[:has_adverse_event]->(ae:TrialAdverseEvent) RETURN ae",
        arm_id=arm,
    )


@query
def get_adverse_events_for_trial(
    trial_result: Result, *, client: Neo4jClient
) -> list[Node]:
    """Return the adverse events across all arms of a trial result."""
    return client.query_nodes(
        "MATCH (:TrialResult {id: $result_id})-[:has_arm]->(:TrialArm)"
        "-[:has_adverse_event]->(ae:TrialAdverseEvent) RETURN ae",
        result_id=trial_result,
    )


@query
def get_criteria_for_trial_result(
    trial_result: Result, *, client: Neo4jClient
) -> list[Node]:
    """Return the inclusion and exclusion criteria (criterion_type tells
    which)."""
    return client.query_nodes(
        "MATCH (:TrialResult {id: $result_id})"
        "-[:has_inclusion_criterion|has_exclusion_criterion]->"
        "(c:TrialCriterion) RETURN c",
        result_id=trial_result,
    )


@query
def get_outcomes_for_trial_result(
    trial_result: Result, *, client: Neo4jClient
) -> list[Node]:
    """Return the reported outcomes (findings in the authors' words)."""
    return client.query_nodes(
        "MATCH (:TrialResult {id: $result_id})"
        "-[:has_outcome]->(o:TrialOutcome) RETURN o",
        result_id=trial_result,
    )


@query
def get_statistical_comparisons_for_trial_result(
    trial_result: Result, *, client: Neo4jClient
) -> list[Node]:
    """Return the statistical comparisons between arms."""
    return client.query_nodes(
        "MATCH (:TrialResult {id: $result_id})"
        "-[:has_statistical_comparison]->(sc:TrialStatisticalComparison) "
        "RETURN sc",
        result_id=trial_result,
    )


@query
def get_metrics_for_statistical_comparison(
    stat_comparison: Comparison, *, client: Neo4jClient
) -> list[Node]:
    """Return the metrics (effect size, CI, p-value) of one comparison."""
    return client.query_nodes(
        "MATCH (:TrialStatisticalComparison {id: $sc_id})"
        "-[:has_metric]->(m:TrialMetric) RETURN m",
        sc_id=stat_comparison,
    )


@query
def get_genes_for_trial_result(
    trial_result: Result, *, client: Neo4jClient
) -> list[Node]:
    """Return the genes a trial result requires for inclusion."""
    return client.query_nodes(
        "MATCH (:TrialResult {id: $result_id})"
        "-[:has_genetic_criterion]->(g:BioEntity) "
        "RETURN DISTINCT g",
        result_id=trial_result,
    )


@query
def get_full_trial_result(
    pmid: Pmid, arm: Arm | None = None, *, client: Neo4jClient
) -> dict[str, Any] | None:
    """Return everything extracted from one publication: arms, metrics,
    adverse events, criteria, outcomes, comparisons with their metrics and
    genes, or nothing if none."""
    results = get_trial_result_for_pmid(pmid, client=client)
    if not results:
        return None
    node = results[0]
    rid = f"{node.db_ns.lower()}:{node.db_id}"
    return {
        "result": node,
        "arms": get_arms_for_trial_result(rid, client=client),
        "metrics": get_metrics_for_arm(rid, arm=arm, client=client),
        "adverse_events": get_adverse_events_for_trial(rid, client=client),
        "criteria": get_criteria_for_trial_result(rid, client=client),
        "outcomes": get_outcomes_for_trial_result(rid, client=client),
        "comparisons": get_statistical_comparisons_for_trial_result(
            rid, client=client
        ),
        # Every comparison's metrics in one read; an id names its comparison
        # (pubmed:1#cmp0.m2 belongs to pubmed:1#cmp0).
        "comparison_metrics": client.query_nodes(
            "MATCH (:TrialResult {id: $result_id})"
            "-[:has_statistical_comparison]->(:TrialStatisticalComparison)"
            "-[:has_metric]->(m:TrialMetric) RETURN m",
            result_id=rid,
        ),
        "genes": get_genes_for_trial_result(rid, client=client),
    }


# ---------------------------------------------------------------------------
# Across trials
# ---------------------------------------------------------------------------


_SORTS = {
    "relevance": "score DESC, t.id",
    "newest": "t.start_year IS NULL, t.start_year DESC, t.id",
    "oldest": "t.start_year IS NULL, t.start_year, t.id",
    "phase": "t.phase IS NULL, t.phase DESC, t.id",
}
_FACETS = ("phase", "status", "study_type")
# Candidates the text search ranks before filters apply; trials and papers
# share them.
_TEXT_CANDIDATES = 500

# Filters browse_trials and trial_stats share.
TextFilter = Annotated[
    str | None,
    Field(
        description="Trials close in meaning to this text: the "
        f"{_TEXT_CANDIDATES} closest trials and papers"
    ),
]
PhaseFilter = Annotated[
    int | None, Field(description="Highest phase, 0-4; -1 for none")
]
StatusFilter = Annotated[str | None, Field(description="e.g. completed")]
StudyTypeFilter = Annotated[
    str | None, Field(description="e.g. interventional")
]
ConditionFilter = Annotated[str | None, Field(description="Condition CURIE")]
DrugFilter = Annotated[str | None, Field(description="Drug CURIE")]
GeneFilter = Annotated[
    str | None,
    Field(
        description="Gene CURIE a registry or paper result requires for "
        "inclusion"
    ),
]
CountryFilter = Annotated[
    str | None,
    Field(description="Country with at least one site, e.g. France"),
]
PaperFilter = Annotated[
    bool | None,
    Field(
        description="Only trials with a results paper (one whose PubMed "
        "record names the trial, or the registry derived from it) whose "
        "results were extracted"
    ),
]
SignificantFilter = Annotated[
    bool | None, Field(description="Only trials with a comparison at p < 0.05")
]
Sort = Annotated[
    str,
    Field(
        pattern="^(relevance|newest|oldest|phase)$",
        description="relevance (needs text), newest, oldest or phase",
    ),
]
Skip = Annotated[int, Field(ge=0)]
PageLimit = Annotated[int, Field(ge=1, le=100)]


def _match_trials(params: dict) -> tuple[str, str, dict]:
    """Cypher for the trials matching the filters in params, ending at
    `WITH t, score`.

    Returns (match, full_match, params). match leaves out the facet filters
    (phase, status, study type) so facet counts can list a facet's other
    values; full_match applies every filter. The returned params add the text
    search's arguments.
    """
    from trialsynth.trialkg.embed import embed

    params = dict(params)
    text = params.get("text")
    lines, where = [], []
    if text:
        # Paper hits count for the trials they report results of.
        # ponytail: filters apply to the top 500 hits only.
        lines.append(
            "CALL db.index.vector.queryNodes('text_embedding', $k, $vector) "
            "YIELD node, score\n"
            "CALL (node) {\n"
            "    MATCH (t:ClinicalTrial)-[:has_embedding]->(node) RETURN t\n"
            "    UNION\n"
            "    MATCH (t:ClinicalTrial)-[r:has_publication]->()"
            "-[:has_embedding]->(node)\n"
            f"    WHERE {TRIAL_RESULTS} RETURN t\n"
            "}\n"
            "WITH t, max(score) AS score"
        )
        params.update(k=_TEXT_CANDIDATES, vector=embed(text))
    # Entity filters are MATCHes, so the planner can start from the entity's
    # index.
    for key, pattern in [
        (
            "condition",
            "(t:ClinicalTrial)-[:has_condition]->"
            "(:BioEntity {id: $condition})",
        ),
        (
            "drug",
            "(t:ClinicalTrial)-[:has_intervention]->(:BioEntity {id: $drug})",
        ),
        # The registry result, or a paper reporting the trial's results.
        (
            "gene",
            "(t:ClinicalTrial)-[pubs:has_publication*0..1]->()"
            "-[:has_trial_result]->()"
            "-[:has_genetic_criterion]->(:BioEntity {id: $gene})\n"
            f"WHERE all(r IN pubs WHERE {TRIAL_RESULTS})",
        ),
        (
            "country",
            "(t:ClinicalTrial)-[:has_site]->(:TrialSite {country: $country})",
        ),
    ]:
        if params.get(key):
            lines.append(
                f"MATCH {pattern}\nWITH DISTINCT t"
                + (", score" if text else "")
            )
    if not lines:
        lines.append("MATCH (t:ClinicalTrial)")
    if params.get("randomized") is not None:
        where.append("t.randomized = $randomized")
    if params.get("start_year_min") is not None:
        where.append("t.start_year >= $start_year_min")
    if params.get("start_year_max") is not None:
        where.append("t.start_year <= $start_year_max")
    # Flags set at load time (trialkg.db.load.FLAGS); unset means false.
    for key in ("has_paper_result", "significant"):
        if params.get(key) is not None:
            where.append(f"t.{key} {'= true' if params[key] else 'IS NULL'}")
    lines.append("WITH t, score" if text else "WITH t, 0 AS score")
    facet_where = [
        f"t.{key} = ${key}" for key in _FACETS if params.get(key) is not None
    ]
    body = "\n".join(lines)
    match = body + ("\nWHERE " + "\nAND ".join(where) if where else "")
    full_match = body + (
        "\nWHERE " + "\nAND ".join(where + facet_where)
        if where + facet_where
        else ""
    )
    return match, full_match, params


@query
def browse_trials(
    text: TextFilter = None,
    phase: PhaseFilter = None,
    status: StatusFilter = None,
    study_type: StudyTypeFilter = None,
    randomized: bool | None = None,
    start_year_min: int | None = None,
    start_year_max: int | None = None,
    condition: ConditionFilter = None,
    drug: DrugFilter = None,
    gene: GeneFilter = None,
    country: CountryFilter = None,
    has_paper_result: PaperFilter = None,
    significant: SignificantFilter = None,
    sort: Sort = "newest",
    skip: Skip = 0,
    limit: PageLimit = 20,
    *,
    client: Neo4jClient,
) -> dict[str, Any]:
    """Return one page of trials matching every given filter, the total, and
    counts by phase, status and study type over all matches."""
    if sort == "relevance" and not text:
        sort = "newest"
    # Facet counts leave out the facet filters, so the other values of a facet
    # stay listed with their counts after one is picked.
    match, full_match, params = _match_trials(
        {k: v for k, v in locals().items() if k != "client"}
    )
    selected = {key: params[key] for key in _FACETS if params[key] is not None}

    facets = _rows(
        client,
        match
        + """
        RETURN t.phase AS phase, t.status AS status,
               t.study_type AS study_type, count(*) AS n""",
        **params,
    )
    trials = _rows(
        client,
        full_match
        + f"""
        WITH t, score ORDER BY {_SORTS[sort]} SKIP $skip LIMIT $limit
        RETURN t.id AS id, t.title AS title, t.phase AS phase,
               t.status AS status, t.study_type AS study_type,
               t.start_year AS start_year,
               t.start_year_anticipated AS start_year_anticipated,
               t.randomized AS randomized, score,
               COLLECT {{
                   MATCH (t)-[:has_condition]->(e) RETURN e {{.id, .name}}
               }}[..3] AS conditions,
               COLLECT {{
                   MATCH (t)-[:has_intervention]->(e) RETURN e {{.id, .name}}
               }}[..3] AS drugs,
               t.has_paper_result IS NOT NULL AS has_paper_result""",
        **params,
    )

    def matches(row, keys):
        return all(row[k] == selected[k] for k in keys if k in selected)

    counts = {key: {} for key in _FACETS}
    for row in facets:
        for key, values in counts.items():
            if matches(row, [k for k in _FACETS if k != key]):
                values[row[key]] = values.get(row[key], 0) + row["n"]
    return {
        "total": sum(r["n"] for r in facets if matches(r, _FACETS)),
        "trials": trials,
        # Phases in phase order, the rest most common first.
        "facets": {
            key: sorted(
                ([v, n] for v, n in values.items()),
                key=(lambda x: (x[0] is None, -(x[0] or 0)))
                if key == "phase"
                else (lambda x: -x[1]),
            )
            for key, values in counts.items()
        },
    }


@query
def trial_stats(
    text: TextFilter = None,
    phase: PhaseFilter = None,
    status: StatusFilter = None,
    study_type: StudyTypeFilter = None,
    randomized: bool | None = None,
    start_year_min: int | None = None,
    start_year_max: int | None = None,
    condition: ConditionFilter = None,
    drug: DrugFilter = None,
    gene: GeneFilter = None,
    country: CountryFilter = None,
    has_paper_result: PaperFilter = None,
    significant: SignificantFilter = None,
    *,
    client: Neo4jClient,
) -> dict[str, Any]:
    """Summarize all trials matching the browse_trials filters: trials by
    start year, the countries, conditions and drugs with the most trials, and
    how many are randomized, have a results paper, or have a comparison at
    p < 0.05."""
    filters = tuple(
        sorted((k, v) for k, v in locals().items() if k != "client")
    )
    return _trial_stats(filters, client)


# ponytail: cached; loading a release restarts the app.
@lru_cache(maxsize=256)
def _trial_stats(filters: tuple, client: Neo4jClient) -> dict[str, Any]:
    _, match, params = _match_trials(dict(filters))
    years = _rows(
        client,
        match
        + """
        RETURN t.start_year AS year, count(*) AS n,
               count(CASE WHEN t.randomized THEN 1 END) AS randomized,
               count(t.has_paper_result) AS has_paper_result,
               count(t.significant) AS significant""",
        **params,
    )
    countries = _rows(
        client,
        match
        + """
        MATCH (t)-[:has_site]->(s:TrialSite) WHERE s.country IS NOT NULL
        WITH DISTINCT t, s.country AS country
        WITH country, count(*) AS n ORDER BY n DESC, country LIMIT 15
        RETURN country, n""",
        **params,
    )

    def top(rel):
        return _rows(
            client,
            match
            + f"""
        MATCH (t)-[:{rel}]->(e:BioEntity)
        WITH e, count(DISTINCT t) AS n ORDER BY n DESC, e.id LIMIT 10
        RETURN e.id AS id, e.name AS name, n""",
            **params,
        )

    def total(key):
        return sum(r[key] for r in years)

    return {
        "total": total("n"),
        "randomized": total("randomized"),
        "has_paper_result": total("has_paper_result"),
        "significant": total("significant"),
        "start_years": sorted(
            [r["year"], r["n"]] for r in years if r["year"] is not None
        ),
        "no_start_year": sum(r["n"] for r in years if r["year"] is None),
        "countries": [[r["country"], r["n"]] for r in countries],
        "conditions": top("has_condition"),
        "drugs": top("has_intervention"),
    }


@query
def get_trial_results_for_gene(
    gene: Gene, limit: Limit = 100, *, client: Neo4jClient
) -> list[Node]:
    """Return trial results that require the gene for inclusion."""
    return client.query_nodes(
        "MATCH (r:TrialResult)"
        "-[:has_genetic_criterion]->(:BioEntity {id: $gene_id}) "
        "RETURN r ORDER BY r.id LIMIT $limit",
        gene_id=gene,
        limit=limit,
    )


@query
def get_trial_results_for_drug(
    drug: Drug, limit: Limit = 100, *, client: Neo4jClient
) -> list[Node]:
    """Return publication trial results for trials that test the drug."""
    return client.query_nodes(
        "MATCH (:BioEntity {id: $drug_id})"
        "<-[:has_intervention]-(:ClinicalTrial)"
        "-[:has_publication]->(:Publication)"
        "-[:has_trial_result]->(r:TrialResult) "
        "RETURN DISTINCT r ORDER BY r.id LIMIT $limit",
        drug_id=drug,
        limit=limit,
    )


@query
def get_trial_results_for_disease(
    disease: Disease, limit: Limit = 100, *, client: Neo4jClient
) -> list[Node]:
    """Return publication trial results for trials that study the
    condition."""
    return client.query_nodes(
        "MATCH (:BioEntity {id: $disease_id})"
        "<-[:has_condition]-(:ClinicalTrial)"
        "-[:has_publication]->(:Publication)"
        "-[:has_trial_result]->(r:TrialResult) "
        "RETURN DISTINCT r ORDER BY r.id LIMIT $limit",
        disease_id=disease,
        limit=limit,
    )


@query
def get_trials_for_marker(
    gene: Annotated[
        str, Field(description="Gene or variant CURIE, e.g. hgnc:3236")
    ],
    limit: Limit = 100,
    *,
    client: Neo4jClient,
) -> list[dict]:
    """Return trials whose registry record requires the marker for
    inclusion."""
    return _rows(
        client,
        """\
        MATCH (t:ClinicalTrial)-[:has_trial_result]->(:TrialResult)
              -[:has_genetic_marker {role: 'inclusion'}]->
              (:BioEntity {id: $gene})
        RETURN DISTINCT t.id AS trial, t.title AS title
        ORDER BY trial LIMIT $limit""",
        gene=gene,
        limit=limit,
    )


@query
def get_trials_for_condition_and_drug(
    disease: Disease, drug: Drug, limit: Limit = 100, *, client: Neo4jClient
) -> list[dict]:
    """Return trials that study the condition and test the drug."""
    return _rows(
        client,
        """\
        MATCH (:BioEntity {id: $disease})<-[:has_condition]-(t:ClinicalTrial)
              -[:has_intervention]->(:BioEntity {id: $drug})
        RETURN DISTINCT t.id AS trial, t.title AS title
        ORDER BY trial LIMIT $limit""",
        disease=disease,
        drug=drug,
        limit=limit,
    )


@query
def get_adverse_events_for_drug(
    drug: Drug, limit: Limit = 20, *, client: Neo4jClient
) -> list[dict]:
    """Return adverse events reported in papers of trials that test the
    drug, ranked by the number of papers."""
    return _rows(
        client,
        """\
        MATCH (:BioEntity {id: $drug})<-[:has_intervention]-(:ClinicalTrial)
              -[:has_publication]->(p:Publication)
              -[:has_trial_result]->(:TrialResult)-[:has_arm]->(:TrialArm)
              -[:has_adverse_event]->(:TrialAdverseEvent)
              -[:adverse_event_grounded_as]->(ae:BioEntity)
        WITH ae, count(DISTINCT p) AS papers
        RETURN ae.id AS id, ae.name AS name, papers
        ORDER BY papers DESC, id LIMIT $limit""",
        drug=drug,
        limit=limit,
    )


@query
def get_significant_comparisons_for_drug(
    drug: Drug, limit: Limit = 50, *, client: Neo4jClient
) -> list[dict]:
    """Return comparisons with p < 0.05 in papers of trials that test the
    drug."""
    return _rows(
        client,
        f"""\
        MATCH (:BioEntity {{id: $drug}})<-[:has_intervention]-(:ClinicalTrial)
              -[r:has_publication]->(:Publication)
              -[:has_trial_result]->(:TrialResult)
              -[:has_statistical_comparison]->(s:TrialStatisticalComparison)
              -[:has_metric]->(m:TrialMetric)
        WHERE m.significant AND {TRIAL_RESULTS}
        RETURN s.id AS comparison, s.comparison_name AS name,
               min(m.p_value) AS p_value
        ORDER BY p_value, comparison LIMIT $limit""",
        drug=drug,
        limit=limit,
    )


@query
def search_criteria(
    text: CriterionText,
    limit: Limit = 100,
    *,
    client: Neo4jClient,
) -> list[dict]:
    """Return trials whose eligibility criteria contain the phrase
    (full-text match)."""
    return _rows(
        client,
        """\
        CALL db.index.fulltext.queryNodes('criterion_text', $phrase)
        YIELD node, score
        MATCH (owner)-[:has_trial_result]->(:TrialResult)
              -[:has_inclusion_criterion|has_exclusion_criterion]->(node)
        RETURN owner.id AS owner, node.criterion_type AS criterion_type,
               node.text AS text, score
        ORDER BY score DESC, owner LIMIT $limit""",
        # Quoted, so Lucene reads the input as one phrase, not query syntax.
        phrase='"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"',
        limit=limit,
    )


@query
def search_entities(
    text: EntityText,
    limit: EntityLimit = 10,
    *,
    client: Neo4jClient,
) -> list[dict]:
    """Return entities used in trials whose name matches the words (the last
    one as a prefix), most used first: how many trials study each as
    condition or drug and how many results require each as a gene."""
    words = re.findall(r"\w+", text.lower())
    if not words:
        return []
    return _rows(
        client,
        """\
        CALL db.index.fulltext.queryNodes('entity_name', $lucene, {limit: 200})
        YIELD node AS e
        WITH e, COUNT { (e)<-[:has_condition]-() } AS conditions,
             COUNT { (e)<-[:has_intervention]-() } AS drugs,
             COUNT { (e)<-[:has_genetic_criterion]-() } AS genes
        WHERE conditions + drugs + genes > 0
        RETURN e.id AS id, e.name AS name, conditions, drugs, genes
        ORDER BY conditions + drugs + genes DESC, id LIMIT $limit""",
        # \w words carry no Lucene syntax; every word must match, the last as
        # a prefix.
        lucene=" AND ".join(words) + "*",
        limit=limit,
    )


@query
def get_top_conditions(
    limit: Limit = 10, *, client: Neo4jClient
) -> list[dict]:
    """Return the conditions with the most registry trials."""
    return _rows(
        client,
        """\
        MATCH (e:BioEntity)
        WITH e, COUNT { (e)<-[:has_condition]-() } AS trials WHERE trials > 0
        RETURN e.id AS id, e.name AS name, trials
        ORDER BY trials DESC, id LIMIT $limit""",
        limit=limit,
    )


@query
def get_top_interventions(
    limit: Limit = 10, *, client: Neo4jClient
) -> list[dict]:
    """Return the interventions (drugs) with the most registry trials."""
    return _rows(
        client,
        """\
        MATCH (e:BioEntity)
        WITH e, COUNT { (e)<-[:has_intervention]-() } AS trials WHERE trials > 0
        RETURN e.id AS id, e.name AS name, trials
        ORDER BY trials DESC, id LIMIT $limit""",
        limit=limit,
    )


@query
def search_by_meaning(
    text: MeaningText,
    limit: MeaningLimit = 10,
    *,
    client: Neo4jClient,
) -> list[dict]:
    """Return trials and papers whose title and summary (or abstract) are
    closest in meaning to the text. Papers carry no title in the graph."""
    from trialsynth.trialkg.embed import embed

    return _rows(
        client,
        """\
        CALL db.index.vector.queryNodes('text_embedding', $limit, $vector)
        YIELD node, score
        MATCH (owner)-[:has_embedding]->(node)
        RETURN owner.id AS id, labels(owner)[0] AS label,
               owner.title AS title, score
        ORDER BY score DESC, id""",
        vector=embed(text),
        limit=limit,
    )


# ---------------------------------------------------------------------------
# Trial results page only
# ---------------------------------------------------------------------------


@autoclient
def get_processed_counts(*, client: Neo4jClient) -> dict[str, int]:
    """Count trial results by source.

    Parameters
    ----------
    client :
        The Neo4j client; the shared client if not given.

    Returns
    -------
    :
        The number of trial results extracted from publications
        (``publications``) and from registry records (``registry``).
    """
    rows = client.query_tx(
        "MATCH (s)-[:has_trial_result]->(r:TrialResult) "
        "RETURN s:Publication AS is_pub, count(r) AS n"
    )
    counts = dict(rows)
    return {
        "publications": counts.get(True, 0),
        "registry": counts.get(False, 0),
    }


# A trial result row for the search page: the result, its paper, and each
# linked trial with its registry interventions and conditions.
_SEARCH_ROW_TAIL = """\
    OPTIONAL MATCH (ct)-[:has_intervention {ctgov: true}]->(drug:BioEntity)
    OPTIONAL MATCH (ct)-[:has_condition {ctgov: true}]->(disease:BioEntity)
    WITH r, p, ct, hp,
         [x IN collect(DISTINCT {name: drug.name, id: drug.id})
          WHERE x.id IS NOT NULL] AS drugs,
         [x IN collect(DISTINCT {name: disease.name, id: disease.id})
          WHERE x.id IS NOT NULL] AS diseases
    RETURN r, p.id AS pub_id,
           collect({nct: ct.id, phase: ct.phase, status: ct.status,
                    source: hp.source, ref_type: hp.ref_type,
                    interventions: drugs,
                    conditions: diseases}) AS trial_rows"""


@autoclient
def search_rows_for_gene(gene: str, *, client: Neo4jClient) -> list[list]:
    """Return publication trial results that require a gene, with their
    trials.

    Parameters
    ----------
    gene :
        Gene CURIE, e.g. hgnc:3236.
    client :
        The Neo4j client; the shared client if not given.

    Returns
    -------
    :
        One row per trial result: the TrialResult node, its publication id
        and its linked trials.
    """
    return client.query_tx(
        """\
        MATCH (p:Publication)-[:has_trial_result]->(r:TrialResult)
              -[:has_genetic_criterion]->(:BioEntity {id: $gene})
        OPTIONAL MATCH (ct:ClinicalTrial)-[hp:has_publication]->(p)
        """
        + _SEARCH_ROW_TAIL,
        gene=gene,
    )


@autoclient
def search_rows_for_entity(entity: str, *, client: Neo4jClient) -> list[list]:
    """Return publication trial results of trials with an entity as
    condition or intervention.

    Parameters
    ----------
    entity :
        Condition or drug CURIE, e.g. mesh:D001943.
    client :
        The Neo4j client; the shared client if not given.

    Returns
    -------
    :
        One row per trial result: the TrialResult node, its publication id
        and its linked trials.
    """
    return client.query_tx(
        """\
        MATCH (:BioEntity {id: $entity})
              <-[:has_condition|has_intervention]-(ct:ClinicalTrial)
              -[hp:has_publication]->(p:Publication)
              -[:has_trial_result]->(r:TrialResult)
        """
        + _SEARCH_ROW_TAIL,
        entity=entity,
    )


@autoclient
def search_rows_for_entities(
    entities: list[str], *, client: Neo4jClient
) -> list[list]:
    """Return publication trial results of trials with every given entity
    as a condition or intervention (dashboard multi-facet filtering).

    Parameters
    ----------
    entities :
        Condition and/or drug CURIEs, e.g. [mesh:D003924, mesh:D008687].
        A trial must have each one as a condition or intervention.
    client :
        The Neo4j client; the shared client if not given.

    Returns
    -------
    :
        One row per trial result: the TrialResult node, its publication id
        and its linked trials.
    """
    return client.query_tx(
        """\
        MATCH (ct:ClinicalTrial)
        WHERE ALL(eid IN $entities WHERE EXISTS {
            (ct)-[:has_condition|has_intervention]->(:BioEntity {id: eid})
        })
        MATCH (ct)-[hp:has_publication]->(p:Publication)
              -[:has_trial_result]->(r:TrialResult)
        """
        + _SEARCH_ROW_TAIL,
        entities=entities,
    )


@autoclient
def trial_rows_for_pmid(pmid: str, *, client: Neo4jClient) -> list[list]:
    """Return the trials linked to a publication.

    Parameters
    ----------
    pmid :
        PubMed ID, digits only.
    client :
        The Neo4j client; the shared client if not given.

    Returns
    -------
    :
        One row per linked trial, with the fields the page's tooltip shows:
        id, link source and ref_type, phase, status, study type, start and
        completion years, randomization and why it stopped.
    """
    return client.query_tx(
        """\
        MATCH (ct:ClinicalTrial)-[r:has_publication]->
              (:Publication {id: $pub_id})
        RETURN ct.id, r.source, r.ref_type, ct.phase, ct.status,
               ct.study_type, ct.start_year, ct.start_year_anticipated,
               ct.completion_year, ct.completion_year_anticipated,
               ct.randomized, ct.why_stopped""",
        pub_id=f"pubmed:{pmid}",
    )
