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
import re
import subprocess
import sys
import time
from pathlib import Path

from neo4j import GraphDatabase

from trialsynth.trialkg.db import config
from trialsynth.trialkg.db.queries import HAS_RESULT, TRIAL_RESULTS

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
                ("ClinicalTrial", "has_paper_result"),
                ("ClinicalTrial", "significant"),
                ("TrialMetric", "significant"),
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


# p < 0.05 flags precomputed at load. Patterns separate a stated plan
# ("significance was set at p < 0.05") from a reported result; the explorer's
# planned() mirrors them.
PLAN_RULE = ("(significance|p[- ]?values?|p ?[<≤=]|alpha|α|level)([^.;]|[.][0-9]){0,40}"
             "(^|[^a-z])(set (at|to)|fixed at|defined as|accepted as|will be|established)"
             "|would be (considered|deemed|regarded|classified|set|defined|accepted)"
             "|considered (statistically )?significant"
             "|level of (statistical )?significance|significance level (of|was|at|=)"
             "|significant level (was|at|=|is|set)"
             "|(^|[^a-z])(consider(ed)?|deemed|regarded|classified|accepted)( ([^.]|[.][0-9]){0,40})? "
             "(as )?(to be )?(statistically )?significan"
             "|significan[a-z]* (was|were|is|are) (considered|set|defined|established"
             "|determined (as|at|if|when|based on)|accepted|assumed)")
# Methods wording that also sits beside results ("two-sided", "analyzed with"),
# so it marks a plan only on a row named as a significance level.
PLAN_METHODS = ("(^|[^a-z])(set (at|to)|fixed at|defined as|accepted as|will be)"
                "|alpha (level|of|=)|α ?=|two-?(sided|tailed)|analy[sz]ed (using|with|by)"
                "|(statistical )?power (of|to detect|analysis|calculation)|[0-9]+ ?% power"
                "|power,? (0?[.][0-9]|1 ?- ?β)")
PLAN = {
    "threshold_name": ".*(p[- ]?values? (threshold|cut-?off)"
    "|(threshold|cut-?off|criterion) (for|of) (statistical )?significance"
    "|significance (threshold|cut-?off|criterion)).*",
    "plan_name": "(statistical )?significance (threshold|level|cut-?off).*"
    "|statistical (analysis|methods?)( parameters)?|.*p-?value threshold.*",
    "plan_rule": f"(?s).*({PLAN_RULE}).*",
    "plan_sentence": f"(?s).*({PLAN_RULE}|{PLAN_METHODS}).*",
    "observed": "(?s).*(significant(ly)?[^a-z]+([(].{0,20}[)][^a-z]+)?"
    "(higher|lower|differ|increase|decrease|improve|reduc|great|less|more"
    "|better|worse|larger|smaller|enhanced|stronger|weaker|longer|shorter)"
    "|(improv|increas|decreas|reduc)[a-z]* significantly).*",
    # A future or power clause keeps a sentence a plan even when it names a difference.
    "plan_clause": "(?s)(.*[^a-z])?(will|power(ed)? to detect|sample size)([^a-z].*)?",
    # Wording that reports a finding; on a row not named as a significance
    # level it outweighs the rule wording ("differences (p < 0.05) were found").
    "reported": "(?s)(.*[^a-z])?(found|revealed|showed|shows|achieved|met|reached|reaching|observed"
    "|findings?|statistically (better|worse)"
    "|(significance level|level of significance)( [^.]{0,120})? (is|was|were) less than)([^a-z].*)?",
    "plan_comparison": "(.*[^a-z])?(threshold|plan|planned|power|sample size"
    "|statistical (analysis|methods?|testing))([^a-z].*)?",
}


def _squeeze(x):
    """Cypher: x lower-cased with spaces and legend verbs gone, every bound as '<'."""
    for a, b in [(" ", ""), ("\u00a0", ""), ("indicates", ""), ("denotes", ""), ("lessthan", "<"), ("≤", "<"),
                 ("****", "*"), ("***", "*"), ("**", "*")]:
        x = f"replace({x}, '{a}', '{b}')"
    return x


def planned(strict=False, no_sentence="""EXISTS { MATCH (c:TrialStatisticalComparison)-[:has_metric]->(m)
                     WHERE toLower(coalesce(c.comparison_name, '')) =~ $plan_comparison }"""):
    """Cypher: metric m states a plan (see PLAN). Strict reads rule wording in a
    sentence that reports nothing and states at most one bound besides a figure
    legend's ("*P < 0.05, **P < 0.01") (a second "(P < 0.05)"
    after "P < 0.05 was considered significant" is a result)."""
    rule = "toLower(m.source_sentence) =~ $plan_sentence"
    reported = ""
    if strict:
        x = _squeeze("toLower(m.source_sentence)")
        bare = f"replace(replace(replace({x}, '*p<', ''), '#p<', ''), '†p<', '')"
        rule = "toLower(m.source_sentence) =~ $plan_rule"
        reported = (f"AND NOT toLower(m.source_sentence) =~ $reported"
                    f" AND size({bare}) - size(replace({bare}, '<', '')) <= 1")
    return f"""(EXISTS {{ MATCH (c:TrialStatisticalComparison)-[:has_metric]->(m)
                WHERE toLower(trim(coalesce(c.comparison_name, ''))) =~ $plan_name }}
         AND NOT toLower(coalesce(m.source_sentence, '')) =~ $observed
       OR CASE WHEN trim(coalesce(m.source_sentence, '')) <> ''
       THEN {rule}
            AND NOT (toLower(m.source_sentence) =~ $observed
                     AND NOT toLower(m.source_sentence) =~ $plan_clause)
            {reported}
       ELSE {no_sentence}
       END)"""


PLANNED = planned()
FLAGS = [
    """MATCH (m:TrialMetric)
       WHERE toLower(m.unit) =~ 'p([- ]?values?)?'
          OR toLower(m.name) =~ '(.*[^a-z])?p[- ]?values?([^a-z].*)?|.*statistical significance.*'
          OR replace(toLower(m.value_text), ' ', '') =~ 'p(-?values?)?(<|<=|≤|=).*'
       WITH m, toLower(trim(coalesce(m.name, ''))) AS n,
            replace(toLower(coalesce(m.value_text, '')), ' ', '') AS v
       WHERE NOT (n =~ $threshold_name
                  OR v =~ '(p(-?values?)?|α|alpha)?((<|<=|≤|=)?0?[.]05|(<|<=|≤)0?[.](01|025|10?))([^0-9].*)?'
                    AND (n =~ '.*(significance level|type i error).*' AND """ + PLANNED + """
                         OR """ + planned(True, "false") + """)
                  OR n =~ '.*statistical power.*|(alpha|power)( level| value| ?[(].*[)])?')
       // "P = 1.2 × 10−5" reads as "p = 1.2e-5"; a test name may lead or trail.
       WITH m, replace(replace(replace(replace(toLower(trim(coalesce(m.value_text,
            toString(m.value_numeric)))), '−', '-'), ' ', ''), '×10', 'x10'), '·', '.')
            AS s
       WITH m, replace(s, 'x10-', 'e-') AS s
       // One p-value, after words or test statistics and before words:
       // "t-test, p = .006", "χ2 = 10.2, p = 0.001", "p=0.03, Fisher's exact test".
       // Compound text ("p=0.11, p=0.04") is left unflagged.
       WITH m, [x IN split(s, ',')
                WHERE x =~ '(p(-?values?)?)?(<|<=|≤|=)?[0-9]*[.]?[0-9]+(e-[0-9]+)?'] AS ps, s
       WHERE size(ps) = 1
         AND s =~ '([^,0-9<>=≤≥]*,|[^,<>=≤≥]*=[-0-9.]+,)*(p(-?values?)?)?(<|<=|≤|=)?[0-9]*[.]?[0-9]+(e-[0-9]+)?(,[^0-9<>=≤≥]*)?'
       WITH m, replace(ps[0], '≤', '<=') AS pv
       WITH m, toFloat(last(split(replace(pv, '=', '<'), '<'))) AS p,
            pv CONTAINS '<' AND NOT pv CONTAINS '<=' AS below
       WHERE p < 0.05 OR (below AND p <= 0.05)
       CALL (m, p) { SET m.significant = true, m.p_value = p }
       IN TRANSACTIONS OF 10000 ROWS""",
    # Any value step 1 left unflagged that ends in one p-value: "Odds ratio = 3.60 (p = 0.007)",
    # "HR 0.8 (95% CI 0.6-1.0; p=0.04)". The explorer splits off the same tail.
    """MATCH (m:TrialMetric) WHERE m.value_text IS NOT NULL
         AND NOT coalesce(m.significant, false)
         AND NOT toLower(coalesce(m.name, '')) =~ $threshold_name
         AND NOT (toLower(coalesce(m.name, '')) =~ '.*significance level.*'
                  AND """ + PLANNED + """)
       WITH m, replace(replace(replace(replace(toLower(m.value_text), '−', '-'),
            ' ', ''), '×10', 'x10'), '·', '.') AS s
       WITH m, replace(s, 'x10-', 'e-') AS s
       WHERE s =~ '.+[(,;]p(-?values?)?(fortrend)?(<|<=|≤|=)[0-9]*[.]?[0-9]+(e-[0-9]+)?[)]?'
         AND NOT s =~ '.*p(-?values?)?(fortrend)?(<|<=|≤|≥|=|>)[0-9.].*p(-?values?)?(fortrend)?(<|<=|≤|≥|=|>)[0-9.].*'
       WITH m, replace(replace(replace(replace(replace(last(split(s, 'p')),
            'fortrend', ''), '-values', ''), '-value', ''), 'values', ''), ')', '') AS pv
       WITH m, replace(replace(pv, 'value', ''), '≤', '<=') AS pv
       WITH m, toFloat(last(split(replace(pv, '=', '<'), '<'))) AS p,
            pv CONTAINS '<' AND NOT pv CONTAINS '<=' AS below
       WHERE p < 0.05 OR (below AND p <= 0.05)
       CALL (m, p) { SET m.significant = true, m.p_value = p }
       IN TRANSACTIONS OF 10000 ROWS""",
]
# After mark_provenance: a trial's flags count only its own results.
TRIAL_FLAGS = [
    f"""MATCH (t:ClinicalTrial)
       WHERE EXISTS {{
           (t)-[r:has_publication]->(){HAS_RESULT}
           WHERE {TRIAL_RESULTS}
       }}
       CALL (t) {{ SET t.has_paper_result = true }}
       IN TRANSACTIONS OF 10000 ROWS""",
    f"""MATCH (m:TrialMetric {{significant: true}})
       MATCH (owner)-[:has_trial_result]->()
             -[:has_statistical_comparison]->()-[:has_metric]->(m)
       CALL (owner) {{
           WITH owner WHERE owner:ClinicalTrial RETURN owner AS t
           UNION
           MATCH (t:ClinicalTrial)-[r:has_publication]->(owner)
           WHERE {TRIAL_RESULTS}
           RETURN t
       }}
       WITH DISTINCT t
       CALL (t) {{ SET t.significant = true }}
       IN TRANSACTIONS OF 10000 ROWS""",
]


# ---------------------------------------------------------------------------
# Provenance: protocols and cited findings
# ---------------------------------------------------------------------------

# Protocol papers and cited findings are not the trial's own results, so
# their p < 0.05 flags are dropped.
_EARLY = r"(?! (and|with) (early|preliminary|initial|interim))"
# A paper that calls itself a protocol, not one that names a method protocol.
_PROTOCOL_SAYS = re.compile(
    r"(?<!methods )(?<!method )(?<!methodological )(?<!methodology )(?<!technical )\bprotocol (paper|article|manuscript)\b|\b(trial|rct|cct)\)?\s+protocol\b"
    r"|\bis a protocol (for|of)\b"
    # not a named protocol ("Protocol W", "Protocol ECU-COV-401", "Protocol 12") or a protocol biopsy
    rf"|^\s*(a |the )?(study |trial )?protocol(?![-‐‑–\w])(?!\s+(no\.?\s*)?[a-z]*-?\d)"
    rf"(?!\s+(?-i:[A-Z][A-Z0-9]*)(\b|-))(?!\s+biops){_EARLY}"
    r"|:\s*(a |the )?protocol (for|of) (a|an)\b", re.I)
# "study protocol", unless it is "the (approved) study protocol" a results
# paper followed.
_STUDY_PROTOCOL = re.compile(rf"\bstudy protocol(?![-‐‑–\w])(?!\s+(no\.?\s*)?[a-z]*\d){_EARLY}", re.I)
_FOLLOWED = re.compile(r"\b(the|to|per|completed)\s+(\S+\s+)?$", re.I)
_PROTOCOL_HINT = re.compile(
    rf"\bprotocol study\b|:\s*(a |the )?(study |trial )?protocol(?![-‐‑–\w]){_EARLY}"
    r"|\bprotocol (for|of) (a|an|the) (\S+\s+){0,8}(trial|study|experiment|evaluation)\b", re.I)
_PROTOCOL_PLAN = re.compile(
    r"\bwill be (randomi[sz]ed|enrolled|recruited|allocated|assigned)\b"
    r"|\b(the|this) (study |trial )?protocol (describes|outlines|reports|details|presents)\b", re.I)
# Scheduling words an interim or final report may also carry ("expected
# completion June 2020"): a plan only when the paper reports no test.
_PROTOCOL_SCHEDULE = re.compile(r"\bwill (include|enrol|enroll|recruit)\b|\bexpected completion\b", re.I)
# A target sample size is a plan unless the sentence says how enrolment went.
_PLANNED_N = re.compile(r"(?:[^.]|\.(?=\d))*\b(target|expected|planned) sample size (is|of)\b(?:[^.]|\.(?=\d))*", re.I)
_PAST = re.compile(
    r"\b(was|were|had|has been|before|reach(ed|ing)?|not (met|reached|achieved)|achiev\w*"
    r"|terminated|stopped|closed|enrolled|interrupted|prematurely|only|as of)\b", re.I)
_PMID = [(r"\s*\(\s*PMID:?\s*\d+\s*\)", ""), (r"(\(\s*)PMID:?\s*\d+[\s,;]+", r"\1"),
         (r"[\s,;]+PMID:?\s*\d+(?=\s*\))", ""), (r"\s*\bPMID:?\s*\d+[.:]?", ""),
         (r"\s+([.,;])", r"\1"), (r"\s{2,}", " ")]
_P_BOUND = re.compile(r"\bp\s*[<=>≤≥]", re.I)
_THRESHOLD_NAME = re.compile(
    r"p[- ]?values? (threshold|cut-?off)|(threshold|cut-?off|criterion) (for|of) (statistical )?significance"
    r"|significance (threshold|cut-?off|criterion)", re.I)
_BOUND = re.compile(r"(p(-?values?)?|α|alpha)?((<|<=|≤|=)?0?\.05|(<|<=|≤)0?\.(01|025|10?))(?!\d)", re.I)
_POWER_NAME = re.compile(r"statistical power|^\s*(alpha|power)(\s+(level|value)|\s*\(.*\))?\s*$", re.I)
# A comparison or measure named as another study's ("(referenced trial data)",
# "OLP versus NTC (prior IBS study)", "Intubation rate (from referenced trial)").
CITED_NAME = (r"(?s).*(\((from )?(referenced|cited)(?! to\b)[^a-z][^)]*\)|\((prior|previous|earlier) (?!to\b)[^)]*(stud(y|ies)|trials?)\)"
              r"|(^|[^a-z])(referenced|cited|previous|prior|earlier) (trial|study) (data|results?|findings?)([^a-z]|$)).*")
# A finding credited to a citation or an earlier study, unless it states a plan.
_ATTRIBUTED = re.compile(
    r"(?<![\d.])(?<![\d.] )\[\d+(\s*[,–-]\s*\d+)*\]|\bet al\b|\b(previous|prior|earlier|recent|pilot|another|published|that|second|third|one|a)"
    r" ([\w,-]+ ){0,4}?(study|studies|trial|trials|experiment|meta-analysis|review)\b", re.I)
_FINDING = re.compile(
    r"\b(found|showed|shows?|shown|reported|demonstrated|revealed|observed|produced|resulted|scored"
    r"|achieved|improved|reduced|increased|decreased|had|was|were)\b", re.I)
_PLAN_WORDS = re.compile(
    r"\b(will|would|shall|power|powered|sample size|planned|to detect|expect\w*|assum\w*|consider\w*"
    r"|hypothesi\w*|aim\w*|anticipat\w*|defined|measured|assessed|endpoints?|of interest|margin|determined|chosen|selected)\b", re.I)
# A comparison named after another study ("Aghdas et al. successful lactation", "ASSENT-2 trial major
# bleeding", "Qian et al 2017 meta-analysis", "... (developmental feasibility study)").
_EARLIER_NAME = re.compile(
    r"\bet al\b|\b(prior|previous|earlier|feasibility|pilot|preliminary)\b.*\b(stud(y|ies)|trials?|data)\b"
    r"|\bmeta-analys[ie]s\b|\b[a-z]+-\d+ (trial|study)\b")


def _is(key, text):
    return re.fullmatch(PLAN[key], text) is not None


def first_sentence(text):
    """The explorer's card snippet: up to the first '.' or ';' outside brackets."""
    if len(text) <= 160:
        return text
    head = text[:160]
    depth = lambda s: s.count("(") + s.count("[") - s.count(")") - s.count("]")
    cuts = [m.start() for m in re.finditer(r"[.;](?=\s)", head) if depth(head[: m.start()]) == 0]
    return head[: cuts[-1] + 1] if cuts else re.sub(r"\s+\S*$", "", text[:157]) + "…"


def study_info(text):
    for a, b in _PMID:
        text = re.sub(a, b, text, flags=re.I)
    return text.strip()


def planned_metric(m, name, strict=False):
    """Python twin of planned(): metric m of the comparison named name states a plan."""
    t = (m.get("source_sentence") or "").strip().lower()
    if _is("plan_name", name) and not _is("observed", t):
        return True
    if not t:
        return not strict and _is("plan_comparison", name)
    if strict:
        x = re.sub(r"\*+", "*", re.sub(r"\s|indicates|denotes", "", t).replace("lessthan", "<").replace("≤", "<"))
        rule = (_is("plan_rule", t) and not _is("reported", t)
                and re.sub(r"[*#†]p<", "", x).count("<") <= 1)
    else:
        rule = _is("plan_sentence", t)
    return rule and not (_is("observed", t) and not _is("plan_clause", t))


def threshold(m, name):
    """A row that states the significance threshold or power, not a test."""
    mname, value = m.get("name") or "", re.sub(r"\s", "", m.get("value_text") or "")
    return bool(
        _THRESHOLD_NAME.search(mname)
        or _BOUND.match(value)
        and planned_metric(m, name, not re.search("significance level|type i error", mname, re.I))
        or _POWER_NAME.search(mname))


def tested(comparisons):
    """The paper reports a test: a flagged p-value, or a p bound that is no threshold."""
    return any(m.get("significant") or _P_BOUND.search(m.get("value_text") or "") and not threshold(m, name)
               for name, ms in comparisons for m in ms)


def is_protocol(info, comparisons, protocol_phase=False):
    """Whether a paper is a study protocol, from its summary and comparisons
    [(lower-cased trimmed name, [metric dict])]."""
    info = info or ""
    first = first_sentence(study_info(info))
    says = _PROTOCOL_SAYS.search(first) or any(
        not _FOLLOWED.search(first[: m.start()]) for m in _STUDY_PROTOCOL.finditer(first))
    return bool(
        says
        or _PROTOCOL_HINT.search(first) and not tested(comparisons)
        or _PROTOCOL_PLAN.search(info)
        or _PROTOCOL_SCHEDULE.search(info) and not tested(comparisons)
        or not tested(comparisons) and any(not _PAST.search(m.group(0)) for m in _PLANNED_N.finditer(info))
        or protocol_phase)


def cited_in_protocol(name, ms):
    """A protocol's comparison quoted from an earlier study."""
    said = [m.get("source_sentence") or "" for m in ms]
    found = any(_ATTRIBUTED.search(s) and _FINDING.search(s) for s in said)
    plan = any(_PLAN_WORDS.search(s) for s in said)
    if _PLAN_WORDS.search(name):
        return False
    # Named after earlier work: cited unless its sentences state a plan and credit no finding.
    if _EARLIER_NAME.search(name):
        return found or not plan
    return found and not plan


# Papers is_protocol may call protocols: their summary has the words its
# patterns need, or a value says "protocol phase".
_CANDIDATES = """
MATCH (x:TrialResult) WHERE x.id STARTS WITH 'pubmed:'
  AND (toLower(x.study_info) CONTAINS 'protocol' OR toLower(x.study_info) CONTAINS 'will '
       OR toLower(x.study_info) CONTAINS 'expected completion'
       OR toLower(x.study_info) CONTAINS 'sample size')
RETURN x.id AS id
UNION
MATCH (m:TrialMetric) WHERE m.id STARTS WITH 'pubmed:' AND toLower(m.value_text) CONTAINS 'protocol phase'
RETURN split(m.id, '#')[0] + '#result' AS id"""
_PAPER = """
UNWIND $ids AS id MATCH (x:TrialResult {id: id})
CALL (x) {
  OPTIONAL MATCH (x)-[:has_statistical_comparison]->(c)
  OPTIONAL MATCH (c)-[:has_metric]->(m)
  WITH c, collect(m {.name, .value_text, .source_sentence, .significant}) AS ms
  RETURN collect([c.id, toLower(trim(coalesce(c.comparison_name, ''))), ms, coalesce(c.cited, false)]) AS cs
}
RETURN x.id AS id, x.study_info AS info, cs,
       EXISTS { (x)-[:has_arm|has_statistical_comparison]->()-[:has_metric]->(m)
                WHERE toLower(m.value_text) CONTAINS 'protocol phase' } AS phase"""
# Neither is the trial's own result, so neither sets its p < 0.05 flags.
_UNFLAG = """
MATCH (m:TrialMetric {significant: true})
WHERE m.cited OR EXISTS { (x:TrialResult)-[:has_arm|has_statistical_comparison]->(c)-[:has_metric]->(m)
                          WHERE c.cited OR x.protocol }
CALL (m) { REMOVE m.significant, m.p_value } IN TRANSACTIONS OF 10000 ROWS"""


def mark_provenance(session, batch=2000):
    """Mark protocol papers and cited comparisons and measures, and drop their p < 0.05 flags.

    Runs after the metric flags (is_protocol reads them) and before the trial flags.
    """
    session.run("""MATCH (c:TrialStatisticalComparison) WHERE toLower(c.comparison_name) =~ $cited_name
                   CALL (c) { SET c.cited = true } IN TRANSACTIONS OF 10000 ROWS""",
                cited_name=CITED_NAME).consume()
    session.run("""MATCH (m:TrialMetric) WHERE toLower(m.name) =~ $cited_name
                   CALL (m) { SET m.cited = true } IN TRANSACTIONS OF 10000 ROWS""",
                cited_name=CITED_NAME).consume()
    ids = [r["id"] for r in session.run(_CANDIDATES)]
    protocols, cited = [], []
    for i in range(0, len(ids), batch):
        for r in session.run(_PAPER, ids=ids[i:i + batch]):
            cs = [(cid, name, ms) for cid, name, ms, by_name in r["cs"] if cid and not by_name]
            if is_protocol(r["info"], [(n, ms) for _, n, ms in cs], r["phase"]):
                protocols.append(r["id"])
                cited += [cid for cid, n, ms in cs if cited_in_protocol(n, ms)]
    session.run("UNWIND $ids AS id MATCH (x:TrialResult {id: id}) SET x.protocol = true", ids=protocols).consume()
    session.run("UNWIND $ids AS id MATCH (c:TrialStatisticalComparison {id: id}) SET c.cited = true", ids=cited).consume()
    session.run(_UNFLAG).consume()
    logger.info("Marked %d protocols and %d cited comparisons", len(protocols), len(cited))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def compose(*args, release: Path):
    """Run a docker compose command against docker/docker-compose.yml.

    Parameters
    ----------
    *args :
        The docker compose arguments.
    release :
        The release folder, mounted into the containers as RELEASE_DIR.
    """
    env = {
        **os.environ,
        "RELEASE_DIR": str(release),
        "NEO4J_PASSWORD": config.NEO4J_PASSWORD,
    }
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
    compose("stop", "neo4j", release=release)
    compose(
        "run",
        "--rm",
        "--no-deps",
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
        release=release,
    )
    compose("up", "-d", "neo4j", release=release)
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
        # IN TRANSACTIONS needs an auto-commit transaction, so session.run.
        with driver.session() as session:
            for stmt in FLAGS:
                session.run(stmt, PLAN).consume()
            mark_provenance(session)
            for stmt in TRIAL_FLAGS:
                session.run(stmt).consume()
        driver.execute_query("CALL db.awaitIndexes(7200)")
    # Running services cache counts from the old graph; does nothing to a
    # service that is not up.
    compose("restart", "app", release=release)
    logger.info(
        "Loaded release %s in %.0fs", manifest["release_id"], time.time() - t0
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    load(Path(sys.argv[1]))
