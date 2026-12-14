"""The clinical trial results page, ported from indra_cogex.apps.trial_results.

Same routes, templates and grouping logic as CoGEx. Changes: every Cypher
query moved to trialkg.db.queries; bioregistry replaces indra's norm_id, and
the graph's BioEntity names replace indra's bio_ontology names. The
`ct.start_year <= p.year` filters are gone because Publication nodes carry no
year in this graph, so they were always true.
"""

import re
from collections import OrderedDict
from functools import lru_cache

import bioregistry
import flask
import gilda
from flask import redirect, render_template, request, url_for

from trialsynth.trialkg.db import queries as q
from trialsynth.trialkg.db.client import get_client

__all__ = ["trial_results_blueprint"]

_ENTITY_NAMESPACES = ["CHEBI", "MESH", "DOID", "EFO"]

_STATUS_CLASSES = {
    "RECRUITING": "active",
    "NOT_YET_RECRUITING": "active",
    "ENROLLING_BY_INVITATION": "active",
    "ACTIVE_NOT_RECRUITING": "active",
    "COMPLETED": "completed",
    "APPROVED_FOR_MARKETING": "completed",
    "AVAILABLE": "completed",
    "TERMINATED": "terminated",
    "WITHDRAWN": "terminated",
    "SUSPENDED": "terminated",
    "NO_LONGER_AVAILABLE": "terminated",
    "WITHHELD": "unknown",
    "UNKNOWN": "unknown",
}


def _status_class(status):
    """Bucket a ClinicalTrials.gov status string into one of a handful of badge classes."""
    if not status:
        return "unknown"
    return _STATUS_CLASSES.get(status.upper(), "unknown")


_STATUS_LABELS = {
    "active": "Active",
    "completed": "Completed",
    "terminated": "Terminated",
    "unknown": "Unknown",
}


def _status_label(status):
    """Short label matching the bucket _status_class puts the status in,
    so e.g. RECRUITING and ACTIVE_NOT_RECRUITING (both "active") read the
    same way instead of showing their distinct raw CT.gov text."""
    return _STATUS_LABELS[_status_class(status)]

trial_results_blueprint = flask.Blueprint(
    "trial_results", __name__, url_prefix="/trial-results"
)


# ---------------------------------------------------------------------------
# Grouping helpers
# ---------------------------------------------------------------------------


def _curie(ns: str, gid: str) -> str:
    """Graph id for a namespace and identifier, normalized as trialsynth
    does."""
    return bioregistry.normalize_curie(f"{ns}:{gid}") or f"{ns.lower()}:{gid}"


def _label(curie: str) -> str:
    entity = q.get_entity(curie)
    return (
        f"{entity.data['name']} ({curie})"
        if entity and entity.data.get("name")
        else curie
    )


def _parse_entities(raw):
    """Split BioEntity ids (mesh:D001943) into ns/id for bioregistry badges."""
    out, seen = [], set()
    for e in raw or []:
        if not e or not e.get("id"):
            continue
        ns_part, _, id_part = e["id"].partition(":")
        if (ns_part, id_part) in seen:
            continue
        seen.add((ns_part, id_part))
        out.append(
            {"name": e.get("name") or e["id"], "ns": ns_part, "id": id_part}
        )
    return out


def _is_priority(source, ref_type):
    """queries.RESULTS_LINK, for one source and ref_type."""
    return source == "pubmed" or (ref_type or "").upper() in ("RESULT", "DERIVED")


def _trial_tags(source_data_list):
    tags = []
    for e in source_data_list:
        if e["source"] == "pubmed":
            tag = "pubmed"
        elif e["source"] == "ctgov" and e["ref_type"]:
            tag = e["ref_type"].upper()
        else:
            continue
        if tag not in tags:
            tags.append(tag)
    return tags


def _year_label(year, anticipated):
    if year is None:
        return None
    label = str(int(year)) if isinstance(year, float) else str(year)
    return label + " (anticipated)" if anticipated else label


def _nct_tooltip(source_data_list, meta):
    lines = [
        f"Source: {e['source']}; Type: {e['ref_type']}"
        if e["ref_type"]
        else f"Source: {e['source']}"
        for e in source_data_list
    ]
    phase = meta.get("phase")
    if phase is not None and phase != -1:
        lines.append(f"Phase: {phase}")
    if meta.get("study_type"):
        lines.append(f"Type: {meta['study_type']}")
    if meta.get("status"):
        lines.append(f"Status: {meta['status']}")
    if start := _year_label(
        meta.get("start_year"), meta.get("start_year_anticipated")
    ):
        lines.append(f"Start: {start}")
    if completion := _year_label(
        meta.get("completion_year"), meta.get("completion_year_anticipated")
    ):
        lines.append(f"Completion: {completion}")
    if meta.get("randomized") is not None:
        lines.append(f"Randomized: {'yes' if meta['randomized'] else 'no'}")
    if meta.get("why_stopped"):
        lines.append(f"Why stopped: {meta['why_stopped']}")
    return "\n".join(lines)


def _group_ct_ids(ct_rows):
    grouped, order = {}, []
    for (
        nct_id,
        source,
        ref_type,
        phase,
        status,
        study_type,
        start_year,
        start_year_anticipated,
        completion_year,
        completion_year_anticipated,
        randomized,
        why_stopped,
    ) in ct_rows or []:
        nct = nct_id.split(":")[-1]
        if nct not in grouped:
            grouped[nct] = {
                "source_data_list": [],
                "meta": {
                    "phase": phase,
                    "status": status,
                    "study_type": study_type,
                    "start_year": start_year,
                    "start_year_anticipated": start_year_anticipated,
                    "completion_year": completion_year,
                    "completion_year_anticipated": completion_year_anticipated,
                    "randomized": randomized,
                    "why_stopped": why_stopped,
                },
            }
            order.append(nct)
        source_data = {"source": source, "ref_type": ref_type}
        if source_data not in grouped[nct]["source_data_list"]:
            grouped[nct]["source_data_list"].append(source_data)

    result_ncts, other_ncts = [], []
    for nct in order:
        source_data_list = grouped[nct]["source_data_list"]
        item = {
            "nct": nct,
            "source_data_list": source_data_list,
            "tooltip": _nct_tooltip(source_data_list, grouped[nct]["meta"]),
            "phase": grouped[nct]["meta"].get("phase"),
            "status_class": _status_class(grouped[nct]["meta"].get("status")),
            "status_label": _status_label(grouped[nct]["meta"].get("status")),
        }
        if any(
            _is_priority(e["source"], e["ref_type"]) for e in source_data_list
        ):
            result_ncts.append(item)
        else:
            other_ncts.append(item)
    return result_ncts, other_ncts


def _group_search_trials(trial_rows):
    grouped, order = {}, []
    for row in trial_rows or []:
        nct_id = (row or {}).get("nct")
        if not nct_id:
            continue
        nct = nct_id.split(":")[-1]
        if nct not in grouped:
            grouped[nct] = {
                "nct": nct,
                "phase": None,
                "status": row.get("status"),
                "source_data_list": [],
                "interventions_raw": [],
                "conditions_raw": [],
            }
            order.append(nct)
        item = grouped[nct]
        source_data = {
            "source": row.get("source"),
            "ref_type": row.get("ref_type"),
        }
        if source_data not in item["source_data_list"]:
            item["source_data_list"].append(source_data)
        phase = row.get("phase")
        if (
            phase is not None
            and phase != -1
            and (item["phase"] is None or phase > item["phase"])
        ):
            item["phase"] = phase
        item["interventions_raw"].extend(row.get("interventions") or [])
        item["conditions_raw"].extend(row.get("conditions") or [])

    trials = []
    for nct in order:
        item = grouped[nct]
        priority = any(
            _is_priority(e["source"], e["ref_type"])
            for e in item["source_data_list"]
        )
        trials.append(
            {
                "nct": nct,
                "phase": item["phase"],
                "status": item["status"],
                "status_class": _status_class(item["status"]),
                "status_label": _status_label(item["status"]),
                "source_data_list": item["source_data_list"],
                "tags": _trial_tags(item["source_data_list"]),
                "priority": priority,
                "interventions": _parse_entities(item["interventions_raw"])
                if priority
                else [],
                "conditions": _parse_entities(item["conditions_raw"])
                if priority
                else [],
            }
        )
    trials.sort(key=lambda t: not t["priority"])
    phases = [
        t["phase"]
        for t in trials
        if t["priority"] and t["phase"] is not None and t["phase"] != -1
    ]
    return trials, max(phases) if phases else None


def _format_search_results(rows):
    results = []
    for result, pub_id, trial_rows in rows or []:
        trials, ct_phase = _group_search_trials(trial_rows)
        results.append(
            {
                "result": get_client().neo4j_to_node(result),
                "pmid": pub_id.split(":")[-1],
                "ct_phase": ct_phase,
                "trials": trials,
            }
        )
    return results


# ---------------------------------------------------------------------------
# Search page
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _processed_counts():
    # The graph changes only when a release is loaded, which restarts the app.
    return q.get_processed_counts()


@lru_cache(maxsize=1)
def _browse_topics():
    # Same cache lifetime as _processed_counts: fixed until the app restarts.
    return {
        "top_conditions": q.get_top_conditions(limit=40),
        "top_interventions": q.get_top_interventions(limit=40),
    }


def _search_page(**kwargs):
    return render_template(
        "trial_results/search.html", processed=_processed_counts(), **kwargs
    )


@trial_results_blueprint.route("/", methods=["GET", "POST"])
def search():
    """Search for trial results by PMID, gene, drug, or disease."""
    if request.method == "GET":
        error_pmid = request.args.get("error")
        return _search_page(
            error=f"No trial result found for PMID {error_pmid}."
            if error_pmid
            else None,
            **_browse_topics(),
        )

    entities = [e for e in request.form.getlist("entities") if e]
    if entities:
        rows = q.search_rows_for_entities(entities)
        return _search_page(
            gene_query=" + ".join(_label(e) for e in entities),
            gene_results=_format_search_results(rows),
        )

    query = request.form.get("query", "").strip()
    if not query:
        return _search_page(error="Please enter a search term.")
    if query.isdigit():
        return redirect(url_for("trial_results.result", pmid=query))

    ns, _, gid = query.partition(":")
    if gid:
        curie = _curie(ns, gid)
        rows = (
            q.search_rows_for_gene(curie)
            if curie.startswith("hgnc:")
            else q.search_rows_for_entity(curie)
        )
    elif matches := gilda.ground(query, namespaces=["HGNC"]):
        curie = _curie("hgnc", matches[0].term.id)
        rows = q.search_rows_for_gene(curie)
    elif matches := gilda.ground(query, namespaces=_ENTITY_NAMESPACES):
        curie = _curie(matches[0].term.db, matches[0].term.id)
        rows = q.search_rows_for_entity(curie)
    else:
        return _search_page(
            error=(
                f"Could not resolve '{query}'. Try a gene symbol (e.g. "
                "BRCA1), drug name (e.g. trastuzumab), or disease (e.g. "
                "breast cancer)."
            )
        )
    return _search_page(
        gene_query=_label(curie), gene_results=_format_search_results(rows)
    )


# ---------------------------------------------------------------------------
# Result page
# ---------------------------------------------------------------------------


def _load_result_sections(result_node, with_findings=True):
    """Arms, findings and criteria of one TrialResult.

    Registry extractions carry no metrics, adverse events, comparisons or
    outcomes, so with_findings=False skips those queries.
    """
    rid = f"{result_node.db_ns.lower()}:{result_node.db_id}"
    arms_data = []
    for arm in q.get_arms_for_trial_result(rid):
        entry = {"arm": arm, "metrics": [], "adverse_events": []}
        if with_findings:
            arm_id = f"{arm.db_ns.lower()}:{arm.db_id}"
            entry["metrics"] = q.get_metrics_for_arm(rid, arm=arm_id)
            entry["adverse_events"] = q.get_adverse_events_for_arm(arm_id)
        arms_data.append(entry)

    comparisons_data, outcomes = [], []
    if with_findings:
        for sc in q.get_statistical_comparisons_for_trial_result(rid):
            sc_id = f"{sc.db_ns.lower()}:{sc.db_id}"
            comparisons_data.append(
                {
                    "comparison": sc,
                    "metrics": q.get_metrics_for_statistical_comparison(sc_id),
                }
            )
        outcomes = q.get_outcomes_for_trial_result(rid)

    criteria = q.get_criteria_for_trial_result(rid)
    return {
        "result": result_node,
        "arms_data": arms_data,
        "as_run_arms": q.get_as_run_arms_for_trial_result(rid),
        "comparisons_data": comparisons_data,
        "outcomes": outcomes,
        "genes": q.get_genes_for_trial_result(rid),
        "inclusion": [
            c for c in criteria if c.data.get("criterion_type") == "inclusion"
        ],
        "exclusion": [
            c for c in criteria if c.data.get("criterion_type") == "exclusion"
        ],
    }


# ---------------------------------------------------------------------------
# Arm-comparison view
#
# The data model stores each metric/comparison as a free-text name + value,
# not typed HR/CI/p-value fields, and extracted papers range from human
# RCTs down to animal studies with purely qualitative results. These
# helpers build the best-effort structured view the template renders;
# wherever a reliable read isn't possible they leave a field blank rather
# than invent structure the source doesn't have.
# ---------------------------------------------------------------------------

_SURVIVAL_KEYWORDS = (
    "survival", "progression", "recurrence", "relapse", "death", "mortality",
    "dfs", "pfs", "overall survival",
)
_RATIO_RE = re.compile(r"\b(?:HR|OR|RR)\b[^0-9]{0,10}([0-9]*\.?[0-9]+)", re.I)


def _metric_group(name):
    """Best-effort row group for an arm metric (adverse events are always
    'Safety', set by the caller): 'Survival' if the name suggests a
    time-to-event endpoint, else 'Efficacy'."""
    n = (name or "").lower()
    return "Survival" if any(k in n for k in _SURVIVAL_KEYWORDS) else "Efficacy"


def _effect_direction(value_text, significant):
    """'favorable' / 'unfavorable' / None. Only set when the metric is
    flagged significant AND its text contains an explicit HR/OR/RR ratio;
    read as lower-is-better, true for the survival/safety rows this is
    used for. Never guesses direction from qualitative text."""
    if not significant:
        return None
    m = _RATIO_RE.search(value_text or "")
    if not m:
        return None
    try:
        ratio = float(m.group(1))
    except ValueError:
        return None
    return "favorable" if ratio < 1 else "unfavorable"


def _build_evidence_view(pubmed_src):
    """Shape one PubMed source's arms/comparisons/outcomes for the result
    page: arms as independent side-by-side cards (each with its own
    grouped Efficacy/Survival/Safety stats), a dedicated between-arm
    comparisons section, and a key-findings list of narrative outcomes.

    Reports every comparison as extracted, with no notion of a "primary"
    one picked out -- the data carries no actual primary-endpoint flag,
    so singling one out would be an editorial guess dressed up as fact.
    """
    arms = []
    for entry in pubmed_src["arms_data"]:
        arm = entry["arm"]
        groups = OrderedDict([("Efficacy", []), ("Survival", []), ("Safety", [])])
        for m in entry["metrics"]:
            name = m.data.get("name") or "Metric"
            groups[_metric_group(name)].append(
                {
                    "name": name,
                    "value": m.data.get("value_text") or "N/A",
                    "evidence": m.data.get("source_sentence") or "",
                }
            )
        for ae in entry["adverse_events"]:
            groups["Safety"].append(
                {
                    "name": ae.data.get("event_name") or "Adverse event",
                    "value": ae.data.get("value_text") or "N/A",
                    "evidence": ae.data.get("source_sentence") or "",
                }
            )
        arms.append(
            {
                "id": f"{arm.db_ns}:{arm.db_id}",
                "name": arm.data.get("arm_name") or "Unnamed arm",
                "n": arm.data.get("n"),
                "dosage": arm.data.get("dosage"),
                "evidence": arm.data.get("source_sentence") or "",
                "groups": groups,
                "has_data": any(groups.values()),
            }
        )

    comparisons = pubmed_src["comparisons_data"]
    comparison_views = []
    for c in comparisons:
        metric = c["metrics"][0] if c["metrics"] else None
        significant = bool(metric.data.get("significant")) if metric else False
        value = metric.data.get("value_text") if metric else ""
        comparison_views.append(
            {
                "name": c["comparison"].data.get("comparison_name") or "Comparison",
                "value": value or "N/A",
                "evidence": metric.data.get("source_sentence") if metric else "",
                "cited": bool(c["comparison"].data.get("cited")),
                "direction": _effect_direction(value, significant),
            }
        )

    key_findings = [
        {"text": o.data.get("text") or "", "evidence": o.data.get("evidence_text") or ""}
        for o in pubmed_src["outcomes"]
    ]

    return {
        "arms": arms,
        "comparisons": comparison_views,
        "key_findings": key_findings,
    }


@trial_results_blueprint.route("/result/<pmid>")
def result(pmid):
    """The trial result for a PMID, beside the registry results of the
    trials it reports on."""
    pub_results = q.get_trial_result_for_pmid(pmid)
    if not pub_results:
        return redirect(url_for("trial_results.search", error=pmid))

    result_ncts, other_ncts = _group_ct_ids(q.trial_rows_for_pmid(pmid))
    trial_entities = [
        {
            "nct_item": item,
            "drugs": q.get_drugs_for_trial(f"clinicaltrials:{item['nct']}"),
            "diseases": q.get_diseases_for_trial(
                f"clinicaltrials:{item['nct']}"
            ),
        }
        for item in result_ncts
    ]

    sources = [
        {
            "kind": "pubmed",
            "label": "PubMed",
            "record_id": pmid,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            **_load_result_sections(pub_results[0]),
        }
    ]
    # Registry results of the trials this publication reports on.
    for item in result_ncts:
        for ct_result in q.get_trial_result_for_trial(
            f"clinicaltrials:{item['nct']}"
        ):
            sources.append(
                {
                    "kind": "ctgov",
                    "label": "ClinicalTrials.gov",
                    "record_id": item["nct"],
                    "url": f"https://clinicaltrials.gov/study/{item['nct']}",
                    "nct_item": item,
                    **_load_result_sections(ct_result, with_findings=False),
                }
            )

    return render_template(
        "trial_results/result.html",
        pmid=pmid,
        result=sources[0]["result"],
        sources=sources,
        result_ncts=result_ncts,
        other_ncts=other_ncts,
        trial_entities=trial_entities,
        primary_nct=(result_ncts or other_ncts or [None])[0],
        findings_view=_build_evidence_view(sources[0]),
    )
