"""REST API for searching the clinical trial results graph.

Every route reads through the functions in trialkg.db.queries. Ids in paths
are CURIEs; ids with a ``#`` (results, arms, comparisons) must be URL-encoded,
e.g. /api/results/pubmed:33264544%23result/arms.
"""

from flask import jsonify
from flask_openapi3 import APIBlueprint, Tag
from pydantic import BaseModel, Field, RootModel, create_model

from trialsynth.trialkg.db import queries as q

__all__ = ["api_blueprint"]

api_blueprint = APIBlueprint("api", __name__, url_prefix="/api")

entities_tag = Tag(name="entities", description="Genes, drugs and conditions")
trials_tag = Tag(name="trials", description="Search trials and their parts")
results_tag = Tag(
    name="trial results", description="Results extracted from papers"
)

# Graph Nodes


class Node(BaseModel):
    id: str
    labels: list[str]


class BioEntity(Node):
    name: str | None = None


class ClinicalTrial(Node):
    title: str | None = None
    study_type: str | None = None
    randomized: bool | None = None
    status: str | None = None
    phase: int | None = None
    why_stopped: str | None = None
    start_year: int | None = None
    start_year_anticipated: bool | None = None
    completion_year: int | None = None
    completion_year_anticipated: bool | None = None
    last_update_year: int | None = None
    has_paper_result: bool | None = None
    significant: bool | None = None


class TrialResult(Node):
    study_info: str | None = None
    genetic_reasoning: str | None = None
    randomization_ratio: str | None = None
    randomization_stratification_factors: str | None = None
    recruitment_window: str | None = None
    recruitment_channel: str | None = None
    protocol: bool | None = Field(
        None, description="The paper is a study protocol: its values are plans"
    )


class TrialSite(Node):
    facility: str | None = None
    city: str | None = None
    state: str | None = None
    country: str | None = None
    latitude: float | None = None
    longitude: float | None = None


class TrialArm(Node):
    arm_name: str | None = None
    arm_type: str | None = None
    n: int | None = None
    dosage: str | None = None
    source_sentence: str | None = None


class TrialAsRunArm(Node):
    group_label: str | None = None
    intervention: str | None = None
    dosage: str | None = None
    route: str | None = None
    schedule: str | None = None
    evidence_text: str | None = None


class TrialMetric(Node):
    name: str | None = None
    value_numeric: float | None = None
    unit: str | None = None
    value_text: str | None = None
    source_sentence: str | None = None
    significant: bool | None = Field(
        None, description="Its value states p < 0.05"
    )
    cited: bool | None = Field(
        None, description="Named as another study's value, not this paper's"
    )


class TrialAdverseEvent(Node):
    event_name: str | None = None
    incidence_numeric: float | None = None
    unit: str | None = None
    value_text: str | None = None
    source_sentence: str | None = None


class TrialCriterion(Node):
    criterion_type: str | None = None
    text: str | None = None
    evidence_text: str | None = None


class TrialOutcome(Node):
    text: str | None = None
    evidence_text: str | None = None


class TrialStatisticalComparison(Node):
    comparison_name: str | None = None
    cited: bool | None = Field(
        None, description="Another study's finding that the paper quotes"
    )


class FullTrialResult(BaseModel):
    result: TrialResult
    arms: list[TrialArm]
    metrics: list[TrialMetric]
    adverse_events: list[TrialAdverseEvent]
    criteria: list[TrialCriterion]
    outcomes: list[TrialOutcome]
    comparisons: list[TrialStatisticalComparison]
    comparison_metrics: list[TrialMetric]
    genes: list[BioEntity]


# Rows


class PublicationLink(BaseModel):
    id: str
    sources: list[str]
    ref_types: list[str]
    results_paper: bool
    has_result: bool
    study_info: str | None = Field(
        None, description="Study summary extracted from the abstract"
    )


class SiteCountry(BaseModel):
    country: str
    sites: int


class EntityName(BaseModel):
    id: str
    name: str | None


class TrialSummary(BaseModel):
    id: str
    title: str | None
    phase: int | None
    status: str | None
    study_type: str | None
    start_year: int | None
    start_year_anticipated: bool | None
    randomized: bool | None
    score: float
    conditions: list[EntityName]
    drugs: list[EntityName]
    has_paper_result: bool


class Facets(BaseModel):
    phase: list[tuple[int | None, int]]
    status: list[tuple[str | None, int]]
    study_type: list[tuple[str | None, int]]


class TrialPage(BaseModel):
    total: int
    trials: list[TrialSummary]
    facets: Facets


class EntityCount(EntityName):
    n: int


class TrialStats(BaseModel):
    total: int
    randomized: int
    has_paper_result: int
    significant: int
    start_years: list[tuple[int, int]]
    no_start_year: int
    countries: list[tuple[str, int]]
    conditions: list[EntityCount]
    drugs: list[EntityCount]


class TrialTitle(BaseModel):
    trial: str
    title: str | None


class AdverseEventCount(EntityName):
    papers: int


class SignificantComparison(BaseModel):
    comparison: str
    name: str | None
    p_value: float


class CriterionHit(BaseModel):
    owner: str
    criterion_type: str | None
    text: str | None
    score: float


class EntityMatch(EntityName):
    conditions: int
    drugs: int
    genes: int


class ConditionCount(EntityName):
    trials: int


class MeaningHit(BaseModel):
    id: str
    label: str
    title: str | None
    score: float


class Error(BaseModel):
    error: str


def _list(model: type[BaseModel]) -> type[RootModel]:
    """A response model for a list of model, named after it in the docs."""
    return create_model(
        f"{model.__name__}List", __base__=RootModel[list[model]]
    )


# Request parameters


class EntityPath(BaseModel):
    curie: q.Entity


class TrialPath(BaseModel):
    trial: q.Trial


class PmidPath(BaseModel):
    pmid: q.Pmid


class ResultPath(BaseModel):
    trial_result: q.Result


class ArmPath(BaseModel):
    arm: q.Arm


class ComparisonPath(BaseModel):
    comparison: q.Comparison


class GenePath(BaseModel):
    gene: q.Gene


class DrugPath(BaseModel):
    drug: q.Drug


class ConditionPath(BaseModel):
    condition: q.Disease


class ArmQuery(BaseModel):
    arm: q.Arm | None = None


class LimitQuery(BaseModel):
    limit: q.Limit = 100


class DrugTrialsQuery(LimitQuery):
    condition: q.Disease


class AdverseEventsQuery(BaseModel):
    limit: q.Limit = 20


class ComparisonsQuery(BaseModel):
    limit: q.Limit = 50


class ConditionsQuery(BaseModel):
    limit: q.Limit = 10


class EntitySearch(BaseModel):
    text: q.EntityText
    limit: q.EntityLimit = 10


class CriterionSearch(LimitQuery):
    text: q.CriterionText


class MeaningSearch(BaseModel):
    text: q.MeaningText
    limit: q.MeaningLimit = 10


class TrialFilter(BaseModel):
    text: q.TextFilter = None
    phase: q.PhaseFilter = None
    status: q.StatusFilter = None
    study_type: q.StudyTypeFilter = None
    randomized: bool | None = None
    start_year_min: int | None = None
    start_year_max: int | None = None
    condition: q.ConditionFilter = None
    drug: q.DrugFilter = None
    gene: q.GeneFilter = None
    country: q.CountryFilter = None
    has_paper_result: q.PaperFilter = None
    significant: q.SignificantFilter = None


class TrialSearch(TrialFilter):
    sort: q.Sort = "newest"
    skip: q.Skip = 0
    limit: q.PageLimit = 20


def _found(result):
    """Return result as JSON, or a 404 if the graph lacks it."""
    if result is None:
        return {"error": "Not found"}, 404
    return jsonify(q.to_json(result))


def _json(result):
    return jsonify(q.to_json(result))


# Entities


@api_blueprint.get(
    "/entities", tags=[entities_tag], responses={200: _list(EntityMatch)}
)
def search_entities(query: EntitySearch):
    """Search genes, drugs and conditions by name

    The last word matches as a prefix. Most used first, with how many trials
    study each as condition or drug and how many results require each as a
    gene.
    """
    return _json(q.search_entities(query.text, query.limit))


@api_blueprint.get(
    "/entities/<curie>",
    tags=[entities_tag],
    responses={200: BioEntity, 404: Error},
)
def get_entity(path: EntityPath):
    """Get a gene, drug, condition or adverse event"""
    return _found(q.get_entity(path.curie))


@api_blueprint.get(
    "/genes/<gene>/results",
    tags=[entities_tag],
    responses={200: _list(TrialResult)},
)
def get_gene_results(path: GenePath, query: LimitQuery):
    """Get the trial results that require a gene for inclusion"""
    return _json(q.get_trial_results_for_gene(path.gene, query.limit))


@api_blueprint.get(
    "/genes/<gene>/trials",
    tags=[entities_tag],
    responses={200: _list(TrialTitle)},
)
def get_gene_trials(path: GenePath, query: LimitQuery):
    """Get the trials whose registry record requires a marker

    The marker is a gene or variant required for inclusion.
    """
    return _json(q.get_trials_for_marker(path.gene, query.limit))


@api_blueprint.get(
    "/drugs/<drug>/results",
    tags=[entities_tag],
    responses={200: _list(TrialResult)},
)
def get_drug_results(path: DrugPath, query: LimitQuery):
    """Get the paper trial results of trials that test a drug"""
    return _json(q.get_trial_results_for_drug(path.drug, query.limit))


@api_blueprint.get(
    "/drugs/<drug>/trials",
    tags=[entities_tag],
    responses={200: _list(TrialTitle)},
)
def get_drug_trials(path: DrugPath, query: DrugTrialsQuery):
    """Get the trials that study a condition and test a drug"""
    return _json(
        q.get_trials_for_condition_and_drug(
            query.condition, path.drug, query.limit
        )
    )


@api_blueprint.get(
    "/drugs/<drug>/adverse-events",
    tags=[entities_tag],
    responses={200: _list(AdverseEventCount)},
)
def get_drug_adverse_events(path: DrugPath, query: AdverseEventsQuery):
    """Get the adverse events reported for a drug

    From papers of trials that test the drug, ranked by the number of
    papers.
    """
    return _json(q.get_adverse_events_for_drug(path.drug, query.limit))


@api_blueprint.get(
    "/drugs/<drug>/significant-comparisons",
    tags=[entities_tag],
    responses={200: _list(SignificantComparison)},
)
def get_drug_significant_comparisons(path: DrugPath, query: ComparisonsQuery):
    """Get the comparisons with p < 0.05 for a drug

    From papers of trials that test the drug.
    """
    return _json(
        q.get_significant_comparisons_for_drug(path.drug, query.limit)
    )


@api_blueprint.get(
    "/conditions",
    tags=[entities_tag],
    responses={200: _list(ConditionCount)},
)
def list_conditions(query: ConditionsQuery):
    """List the conditions with the most registry trials"""
    return _json(q.get_top_conditions(query.limit))


@api_blueprint.get(
    "/conditions/<condition>/results",
    tags=[entities_tag],
    responses={200: _list(TrialResult)},
)
def get_condition_results(path: ConditionPath, query: LimitQuery):
    """Get the paper trial results of trials that study a condition"""
    return _json(q.get_trial_results_for_disease(path.condition, query.limit))


# Trials


@api_blueprint.get("/trials", tags=[trials_tag], responses={200: TrialPage})
def browse_trials(query: TrialSearch):
    """Search trials

    All given filters must match. Returns one page of trials, the total,
    and counts by phase, status and study type over all matches.
    """
    return _json(q.browse_trials(**query.model_dump()))


@api_blueprint.get(
    "/trials/stats", tags=[trials_tag], responses={200: TrialStats}
)
def trial_stats(query: TrialFilter):
    """Summarize the trials matching the filters

    Trials by start year, the countries, conditions and drugs with the most
    trials, and how many are randomized, have a results paper, or have a
    comparison at p < 0.05.
    """
    return _json(q.trial_stats(**query.model_dump()))


@api_blueprint.get(
    "/trials/<trial>",
    tags=[trials_tag],
    responses={200: ClinicalTrial, 404: Error},
)
def get_trial(path: TrialPath):
    """Get a registry trial: title, status, phase, design and dates"""
    return _found(q.get_trial(path.trial))


@api_blueprint.get(
    "/trials/<trial>/drugs",
    tags=[trials_tag],
    responses={200: _list(BioEntity)},
)
def get_trial_drugs(path: TrialPath):
    """Get the drugs a trial tests (registry interventions)"""
    return _json(q.get_drugs_for_trial(path.trial))


@api_blueprint.get(
    "/trials/<trial>/conditions",
    tags=[trials_tag],
    responses={200: _list(BioEntity)},
)
def get_trial_conditions(path: TrialPath):
    """Get the conditions a trial studies"""
    return _json(q.get_diseases_for_trial(path.trial))


@api_blueprint.get(
    "/trials/<trial>/sites",
    tags=[trials_tag],
    responses={200: _list(TrialSite)},
)
def get_trial_sites(path: TrialPath):
    """Get a trial's sites, by country and city

    Facility, city, state, country and the registry's latitude and
    longitude (missing when the registry has no geocode).
    """
    return _json(q.get_sites_for_trial(path.trial))


@api_blueprint.get(
    "/trials/<trial>/publications",
    tags=[trials_tag],
    responses={200: _list(PublicationLink)},
)
def get_trial_publications(path: TrialPath):
    """Get the papers linked to a trial

    One row each: the sources that linked it, their ref types, whether it
    is a results paper (PubMed links it to the trial, or the registry lists
    it as a result) and whether results were extracted from the abstract. Papers
    with extracted results come first, results papers first among them.
    """
    return _json(q.get_publications_for_trial(path.trial))


@api_blueprint.get(
    "/trials/<trial>/results",
    tags=[trials_tag],
    responses={200: _list(TrialResult)},
)
def get_trial_results(path: TrialPath):
    """Get the trial result extracted from a trial's registry record"""
    return _json(q.get_trial_result_for_trial(path.trial))


@api_blueprint.get(
    "/sites/countries",
    tags=[trials_tag],
    responses={200: _list(SiteCountry)},
)
def list_site_countries():
    """List every country with trial sites, most sites first

    The trials filter matches country names exactly as given here.
    """
    return _json(q.get_site_countries())


@api_blueprint.get(
    "/criteria", tags=[trials_tag], responses={200: _list(CriterionHit)}
)
def search_criteria(query: CriterionSearch):
    """Search eligibility criteria for a phrase (full-text match)"""
    return _json(q.search_criteria(query.text, query.limit))


@api_blueprint.get(
    "/search", tags=[trials_tag], responses={200: _list(MeaningHit)}
)
def search_by_meaning(query: MeaningSearch):
    """Find trials and papers closest in meaning to free text

    Matches trial titles and summaries, and paper abstracts. Papers carry
    no title in the graph.
    """
    return _json(q.search_by_meaning(query.text, query.limit))


# Trial results


@api_blueprint.get(
    "/publications/<pmid>/results",
    tags=[results_tag],
    responses={200: _list(TrialResult)},
)
def get_publication_results(path: PmidPath):
    """Get the trial result extracted from a paper's abstract"""
    return _json(q.get_trial_result_for_pmid(path.pmid))


@api_blueprint.get(
    "/publications/<pmid>/full-result",
    tags=[results_tag],
    responses={200: FullTrialResult, 404: Error},
)
def get_full_trial_result(path: PmidPath, query: ArmQuery):
    """Get everything extracted from a paper

    Arms, metrics, adverse events, criteria, outcomes, comparisons and
    genes. With arm, only that arm's metrics.
    """
    return _found(q.get_full_trial_result(path.pmid, query.arm))


@api_blueprint.get(
    "/results/<trial_result>/arms",
    tags=[results_tag],
    responses={200: _list(TrialArm)},
)
def get_result_arms(path: ResultPath):
    """Get the arms (planned groups) of a trial result"""
    return _json(q.get_arms_for_trial_result(path.trial_result))


@api_blueprint.get(
    "/results/<trial_result>/as-run-arms",
    tags=[results_tag],
    responses={200: _list(TrialAsRunArm)},
)
def get_result_as_run_arms(path: ResultPath):
    """Get the arms of a trial result as actually run

    Drug, dose, route and schedule; registry results only.
    """
    return _json(q.get_as_run_arms_for_trial_result(path.trial_result))


@api_blueprint.get(
    "/results/<trial_result>/metrics",
    tags=[results_tag],
    responses={200: _list(TrialMetric)},
)
def get_result_metrics(path: ResultPath, query: ArmQuery):
    """Get the metrics of a trial result, or of one of its arms"""
    return _json(q.get_metrics_for_arm(path.trial_result, query.arm))


@api_blueprint.get(
    "/results/<trial_result>/adverse-events",
    tags=[results_tag],
    responses={200: _list(TrialAdverseEvent)},
)
def get_result_adverse_events(path: ResultPath):
    """Get the adverse events across all arms of a trial result"""
    return _json(q.get_adverse_events_for_trial(path.trial_result))


@api_blueprint.get(
    "/results/<trial_result>/criteria",
    tags=[results_tag],
    responses={200: _list(TrialCriterion)},
)
def get_result_criteria(path: ResultPath):
    """Get the inclusion and exclusion criteria of a trial result"""
    return _json(q.get_criteria_for_trial_result(path.trial_result))


@api_blueprint.get(
    "/results/<trial_result>/outcomes",
    tags=[results_tag],
    responses={200: _list(TrialOutcome)},
)
def get_result_outcomes(path: ResultPath):
    """Get the outcomes of a trial result

    Findings in the authors' words.
    """
    return _json(q.get_outcomes_for_trial_result(path.trial_result))


@api_blueprint.get(
    "/results/<trial_result>/comparisons",
    tags=[results_tag],
    responses={200: _list(TrialStatisticalComparison)},
)
def get_result_comparisons(path: ResultPath):
    """Get the statistical comparisons between a trial result's arms"""
    return _json(
        q.get_statistical_comparisons_for_trial_result(path.trial_result)
    )


@api_blueprint.get(
    "/results/<trial_result>/genes",
    tags=[results_tag],
    responses={200: _list(BioEntity)},
)
def get_result_genes(path: ResultPath):
    """Get the genes a trial result requires for inclusion"""
    return _json(q.get_genes_for_trial_result(path.trial_result))


@api_blueprint.get(
    "/arms/<arm>/adverse-events",
    tags=[results_tag],
    responses={200: _list(TrialAdverseEvent)},
)
def get_arm_adverse_events(path: ArmPath):
    """Get the adverse events reported for an arm"""
    return _json(q.get_adverse_events_for_arm(path.arm))


@api_blueprint.get(
    "/comparisons/<comparison>/metrics",
    tags=[results_tag],
    responses={200: _list(TrialMetric)},
)
def get_comparison_metrics(path: ComparisonPath):
    """Get the metrics (effect size, CI, p-value) of a comparison"""
    return _json(q.get_metrics_for_statistical_comparison(path.comparison))
