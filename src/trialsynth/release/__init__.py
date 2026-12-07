"""Build a trialkg release: neo4j-admin import files plus a manifest.

    releases/<release_id>/
        manifest.json   file hashes, row counts, input folders
        thin/           registry graph, shared by CoGEx and trialkg
        full/           extraction graph, trialkg only

thin/ holds ClinicalTrial, BioEntity and Publication nodes and the
has_condition, has_intervention and has_publication edges, normalized the way
INDRA CoGEx does it (indra_cogex.sources.clinicaltrials.download). full/ holds
one TrialResult per extraction with its arms, criteria, outcomes, comparisons,
metrics, adverse events and gene markers (logic from trialkg-db-bench). full/
points at thin/ nodes and only adds the BioEntity and Publication nodes thin/
lacks, so both parts load into one database without duplicate ids. full/ also
holds a TextEmbedding node per trial summary and paper abstract, linked by
has_embedding; the vectors stay out of thin/ because CoGEx loads it too.

Every file is a gzipped TSV whose first row is the neo4j-admin header. Child ids
are built from their parent's id (clinicaltrials:NCT1#inc0,
pubmed:123#arm0.ae2), inputs are read in sorted order and gzip timestamps are
zeroed, so the same inputs always give the same bytes and the same release_id.
"""

import csv
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import time
from functools import lru_cache
from itertools import chain, islice
from multiprocessing import Pool
from pathlib import Path

import bioregistry

csv.field_size_limit(sys.maxsize)

# Node label -> property columns after id:ID and :LABEL.
NODE_PROPS = {
    "ClinicalTrial": ["title", "study_type", "randomized:boolean", "status", "phase:int",
                      "why_stopped", "start_year:int", "start_year_anticipated:boolean",
                      "completion_year:int", "completion_year_anticipated:boolean",
                      "last_update_year:int"],
    "BioEntity": ["name"],
    "Publication": [],
    "TrialResult": ["study_info", "genetic_reasoning", "randomization_ratio",
                    "randomization_stratification_factors", "recruitment_window",
                    "recruitment_channel"],
    "TrialArm": ["arm_name", "arm_type", "n:int", "dosage", "source_sentence"],
    "TrialAsRunArm": ["group_label", "intervention", "dosage", "route", "schedule",
                      "evidence_text"],
    "TrialCriterion": ["criterion_type", "text", "evidence_text"],
    "TrialOutcome": ["text", "evidence_text"],
    "TrialStatisticalComparison": ["comparison_name"],
    "TrialMetric": ["name", "value_numeric:float", "unit", "value_text", "source_sentence"],
    "TrialAdverseEvent": ["event_name", "incidence_numeric:float", "unit", "value_text",
                          "source_sentence"],
    "TextEmbedding": ["embedding:float[]"],
    "TrialSite": ["facility", "city", "state", "country", "latitude:float", "longitude:float"],
}
# Relationship type -> property columns after :START_ID, :END_ID and :TYPE.
EDGE_PROPS = {
    "has_condition": ["ctgov:boolean", "gilda:boolean"],
    "has_intervention": ["ctgov:boolean", "gilda:boolean"],
    "has_publication": ["ref_type", "source"],
    "has_trial_result": [],
    "has_arm": [],
    "has_as_run_arm": [],
    "has_inclusion_criterion": [],
    "has_exclusion_criterion": [],
    "has_outcome": [],
    "has_statistical_comparison": [],
    "has_metric": [],
    "has_adverse_event": [],
    "has_genetic_marker": ["role", "text", "variant", "evidence_text"],
    "has_genetic_criterion": [],
    "criterion_grounded_as": [],
    "adverse_event_grounded_as": [],
    "has_embedding": [],
    "has_site": [],
}

# ClinicalTrials.gov arm types, lowercased. The model's other values become null.
ARM_TYPES = {"experimental", "active comparator", "placebo comparator", "sham comparator",
             "no intervention", "other"}
# Intervention labels CoGEx keeps; other interventions stay only if grounded to ChEBI.
INTERVENTION_LABELS = {"DRUG", "DIETARY_SUPPLEMENT"}
STUDY_TYPES = ("interventional", "observational", "expanded access")


@lru_cache(maxsize=None)
def norm(curie):
    """CoGEx node id: chebi:CHEBI:15365 -> chebi:15365, UP:P04637 -> uniprot:P04637."""
    prefix, _, id_ = curie.partition(":")
    return bioregistry.normalize_curie(curie) or f"{prefix.lower()}:{id_}"


@lru_cache(maxsize=None)
def map_intervention(curie):
    """MeSH -> DrugBank, else ChEBI, else unchanged; returns (curie, ontology name).

    MeSH has no direct DrugBank mapping, so this goes MESH -> CHEBI -> DRUGBANK,
    as CoGEx's _mesh_to_chebi does.
    """
    prefix, _, id_ = curie.partition(":")
    if prefix.lower() != "mesh":
        return curie, None
    from indra.databases import drugbank_client
    from indra.ontology.bio import bio_ontology

    chebi = bio_ontology.map_to("MESH", id_, "CHEBI")
    if not chebi:
        return curie, None
    if drugbank := drugbank_client.get_drugbank_id_from_chebi_id(chebi[1]):
        return f"DRUGBANK:{drugbank}", bio_ontology.get_name("DRUGBANK", drugbank)
    return chebi[1], bio_ontology.get_name(*chebi)


def clean(text):
    return " ".join(str(text).split()) if text not in (None, "") else None


def num(v):
    """A number, or None for anything else the model wrote there."""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def whole(v):
    """An integer count, or None (neo4j-admin rejects 4.5 for an int column)."""
    v = num(v)
    return int(v) if v is not None and float(v).is_integer() else None


def arm_type(v):
    v = clean(v)
    v = v.lower().replace("_", " ") if v else None
    return v if v in ARM_TYPES else None


def boolean(v):
    return None if v is None else "true" if v else "false"


def phase(phases):
    """Highest phase number in 'phase1;phase2', -1 if none (CoGEx's rule)."""
    return max((int(p[-1]) for p in phases.split(";") if p[-1:].isdigit()), default=-1)


def study_type(labels):
    labels = labels.lower().replace("_", " ")
    return next((t for t in STUDY_TYPES if t in labels), "unknown")


def year(v):
    return int(v) if v else None


class Part:
    """Writes one release part: a gzipped TSV per node label and relationship type."""

    def __init__(self, path):
        self.path = path
        self.files, self.writers, self.counts, self.raw = {}, {}, {}, []
        path.mkdir(parents=True)

    def write(self, name, rows):
        if not rows:
            return
        if name not in self.writers:
            node = name in NODE_PROPS
            stem = f"nodes_{name}" if node else f"edges_{name}"
            raw = open(self.path / f"{stem}.tsv.gz", "wb")
            self.raw.append(raw)
            # mtime=0 and no file name keep the gzip bytes the same on every build.
            self.files[name] = io.TextIOWrapper(
                gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0),
                encoding="utf-8", newline="")
            self.writers[name] = csv.writer(self.files[name], delimiter="\t", lineterminator="\n")
            self.writers[name].writerow(
                ["id:ID", ":LABEL", *NODE_PROPS[name]] if node
                else [":START_ID", ":END_ID", ":TYPE", *EDGE_PROPS[name]])
            self.counts[name] = 0
        if name in NODE_PROPS:
            self.writers[name].writerows((r[0], name, *r[1:]) for r in rows)
        else:
            self.writers[name].writerows((r[0], r[1], name, *r[2:]) for r in rows)
        self.counts[name] += len(rows)

    def close(self):
        # GzipFile leaves the file it wraps open.
        for f in chain(self.files.values(), self.raw):
            f.close()


def tsv(path):
    """Rows of a registry file as dicts keyed by column name without its type."""
    with gzip.open(path, "rt", newline="") as f:
        rows = csv.reader(f, delimiter="\t")
        header = [c.split(":")[0] for c in next(rows)]
        for row in rows:
            yield dict(zip(header, row))


def build_thin(registry, part):
    """Registry graph in CoGEx's ClinicaltrialsProcessor format.

    Returns the trial ids, entity ids and publication ids written, which
    build_full uses to attach to them without writing them again.
    """
    trials = set()
    rows = []
    for r in tsv(registry / "nodes_Trial.tsv.gz"):
        if r["curie"] in trials:
            continue
        trials.add(r["curie"])
        rows.append((
            r["curie"], clean(r["title"]), study_type(r["labels"]),
            # The allocation is in the design column, not in labels where CoGEx looks.
            boolean("Allocation: RANDOMIZED" in r["design"]), clean(r["status"]),
            phase(r["phases"]), clean(r["why_stopped"]), year(r["start_year"]),
            boolean(r["start_year_anticipated"] == "true") if r["start_year_anticipated"] else None,
            year(r["completion_year"]),
            boolean(r["completion_year_type"] == "estimated") if r["completion_year_type"] else None,
            year(r["last_update_submit_year"])))
    part.write("ClinicalTrial", rows)

    # Registry names, and the interventions CoGEx keeps: labeled DRUG or
    # DIETARY_SUPPLEMENT in that trial, or grounded to ChEBI.
    names, kept = {}, set()
    for r in tsv(registry / "nodes_BioEntity.tsv.gz"):
        names.setdefault(r["curie"], clean(r["term"]))
        if INTERVENTION_LABELS & set(r["labels"].split(";")):
            kept.add((r["trial"], r["curie"]))

    # (trial, entity, rel) -> grounding source bits (1 = ctgov/mesh, 2 = gilda).
    edges, entities = {}, {}
    for r in tsv(registry / "edges.tsv.gz"):
        trial, raw, rel = r["from"], r["to"], r["rel_type"]
        if trial not in trials:
            continue
        name = names.get(raw)
        if rel == "has_intervention":
            if (trial, raw) not in kept and not raw.lower().startswith("chebi:"):
                continue
            raw, mapped_name = map_intervention(raw)
            name = mapped_name or name
        eid = norm(raw)
        entities.setdefault(eid, name or eid)
        sources = set(r["grounding_sources"].split(";"))
        key = (trial, eid, rel)
        edges[key] = edges.get(key, 0) | ("mesh" in sources) | ("gilda" in sources) << 1
    for rel in ("has_condition", "has_intervention"):
        part.write(rel, [(t, e, boolean(bits & 1), boolean(bits & 2))
                         for (t, e, r), bits in edges.items() if r == rel])
    part.write("BioEntity", list(entities.items()))

    # One edge per distinct way a paper is linked: PubMed's link and the registry's
    # RESULT reference can both exist, and either marks a results paper.
    links = {}
    for r in tsv(registry / "trial_publication_edges.tsv.gz"):
        # CoGEx skips links to trials missing from the registry dump.
        if r["trial_id"] in trials:
            links[(r["trial_id"], f"pubmed:{r['pmid']}", clean(r["ref_type"]),
                   clean(r["source"]))] = None
    part.write("has_publication", list(links))
    pubs = list(dict.fromkeys(p for _, p, _, _ in links))
    part.write("Publication", [(p,) for p in pubs])
    return trials, set(entities), set(pubs)


def empty():
    return {name: [] for name in chain(NODE_PROPS, EDGE_PROPS)}


def markers_and_criteria(owner, rid, d, rows, names):
    """Parts shared by ctgov and PubMed extractions, attached to the TrialResult."""
    for m in (d.get("genetic") or {}).get("grounded_markers") or []:
        # A compound marker like BCR-ABL1 grounds to both genes.
        for g in m.get("groundings") or []:
            info = g["info"]
            eid = norm(f"{info['db']}:{info['id']}")
            names.setdefault(eid, g.get("symbol") or info.get("entry_name"))
            rows["has_genetic_marker"].append((rid, eid, m.get("role"), clean(m.get("text")),
                                               clean(m.get("variant")),
                                               clean(m.get("evidence_text"))))
            # CoGEx's has_genetic_criterion: genes required for inclusion.
            if m.get("role") == "inclusion" and info["db"] == "HGNC":
                rows["has_genetic_criterion"].append((rid, eid))
    for kind in ("inclusion", "exclusion"):
        for i, c in enumerate(d.get(f"grounded_{kind}_criteria") or []):
            cid = f"{owner}#{kind[:3]}{i}"
            rows["TrialCriterion"].append((cid, kind, clean(c.get("text")),
                                           clean(c.get("evidence_text"))))
            rows[f"has_{kind}_criterion"].append((rid, cid))
            if g := c.get("grounding"):
                eid = norm(f"{g['db']}:{g['id']}")
                names.setdefault(eid, g.get("entry_name"))
                rows["criterion_grounded_as"].append((cid, eid))


def metrics(parent, ms, rows):
    for j, m in enumerate(ms or []):
        mid = f"{parent}.m{j}"
        rows["TrialMetric"].append((mid, clean(m.get("name")), num(m.get("value_numeric")),
                                    clean(m.get("unit")), clean(m.get("value_text")),
                                    clean(m.get("source_sentence"))))
        rows["has_metric"].append((parent, mid))


def read_ctgov(path):
    d = json.loads(path.read_text())
    tid = f"clinicaltrials:{path.stem}"
    rid = f"{tid}#result"
    rows, names = empty(), {}
    r, rc = d.get("randomization") or {}, d.get("recruitment") or {}
    rows["TrialResult"].append((
        rid, clean(d.get("study_info")), clean((d.get("genetic") or {}).get("reasoning")),
        clean(r.get("ratio")), clean("; ".join(r.get("stratification_factors") or [])),
        clean(rc.get("window")), clean(rc.get("channel"))))
    rows["has_trial_result"].append((tid, rid))
    markers_and_criteria(tid, rid, d, rows, names)
    for i, a in enumerate(d.get("arms") or []):
        aid = f"{tid}#arm{i}"
        rows["TrialArm"].append((aid, clean(a.get("arm_name")), arm_type(a.get("arm_type")), None,
                                 clean(a.get("dosage")), clean(a.get("source_sentence"))))
        rows["has_arm"].append((rid, aid))
    for i, a in enumerate(d.get("as_run_arms") or []):
        aid = f"{tid}#run{i}"
        rows["TrialAsRunArm"].append((aid, clean(a.get("group_label")), clean(a.get("drug")),
                                      clean(a.get("dose")), clean(a.get("route")),
                                      clean(a.get("schedule")), clean(a.get("evidence_text"))))
        rows["has_as_run_arm"].append((rid, aid))
    return tid, rows, names


def read_pub(path):
    d = json.loads(path.read_text())
    pid = f"pubmed:{path.stem}"
    rid = f"{pid}#result"
    rows, names = empty(), {}
    rows["TrialResult"].append((rid, clean(d.get("study_info")),
                                clean((d.get("genetic") or {}).get("reasoning")),
                                None, None, None, None))
    rows["has_trial_result"].append((pid, rid))
    markers_and_criteria(pid, rid, d, rows, names)
    for i, a in enumerate(d.get("arms") or []):
        aid = f"{pid}#arm{i}"
        rows["TrialArm"].append((aid, clean(a.get("arm_name")), None, whole(a.get("n")),
                                 clean(a.get("dosage")), clean(a.get("source_sentence"))))
        rows["has_arm"].append((rid, aid))
        metrics(aid, a.get("metrics"), rows)
        for j, e in enumerate(a.get("adverse_events") or []):
            eid = f"{aid}.ae{j}"
            rows["TrialAdverseEvent"].append((eid, clean(e.get("event_name")),
                                              num(e.get("incidence_numeric")), clean(e.get("unit")),
                                              clean(e.get("value_text")),
                                              clean(e.get("source_sentence"))))
            rows["has_adverse_event"].append((aid, eid))
            if g := e.get("grounding"):
                gid = norm(f"{g['db']}:{g['id']}")
                names.setdefault(gid, g.get("name"))
                rows["adverse_event_grounded_as"].append((eid, gid))
    for i, x in enumerate(d.get("results") or []):
        oid = f"{pid}#out{i}"
        rows["TrialOutcome"].append((oid, clean(x.get("text")), clean(x.get("evidence_text"))))
        rows["has_outcome"].append((rid, oid))
    for i, c in enumerate(d.get("statistical_comparisons") or []):
        cid = f"{pid}#cmp{i}"
        rows["TrialStatisticalComparison"].append((cid, clean(c.get("comparison_name"))))
        rows["has_statistical_comparison"].append((rid, cid))
        metrics(cid, c.get("metrics"), rows)
    return pid, rows, names


ENTITY_EDGES = ("has_genetic_marker", "has_genetic_criterion", "criterion_grounded_as",
                "adverse_event_grounded_as")


def build_full(ctgov_dirs, pubmed_dir, part, trials, entities, pubs, processes=None):
    """Extraction graph. Adds only the BioEntity and Publication nodes thin/ lacks."""
    names = {}

    def emit(rows, found):
        for name, rs in rows.items():
            part.write(name, rs)
        for r in chain.from_iterable(rows[t] for t in ENTITY_EDGES):
            if r[1] not in entities:
                names.setdefault(r[1], found.get(r[1]) or r[1])

    # imap keeps input order, so output order (and bytes) is the same every run.
    with Pool(processes) as pool:
        seen = set()
        paths = chain.from_iterable(sorted(Path(d).glob("NCT*.json")) for d in ctgov_dirs)
        for tid, rows, found in pool.imap(read_ctgov, paths, chunksize=256):
            # Skip trials the registry lacks, and a later folder's copy of a trial.
            if tid in trials and tid not in seen:
                seen.add(tid)
                emit(rows, found)
        extracted = []
        for pid, rows, found in pool.imap(read_pub, sorted(Path(pubmed_dir).glob("*.json")),
                                          chunksize=256):
            extracted.append(pid)
            emit(rows, found)
    part.write("Publication", [(p,) for p in extracted if p not in pubs])
    part.write("BioEntity", list(names.items()))
    stats = {"ctgov_extractions": len(seen), "pubmed_extractions": len(extracted)}
    return stats, extracted


def build_sites(registry, part, trials):
    """Trial sites with the registry's geocode, for registry trials in thin/."""
    sites, edges, counter = [], [], {}
    for r in tsv(registry / "trial_locations.tsv.gz"):
        trial = r["trial_id"]
        if trial not in trials:
            continue
        i = counter[trial] = counter.get(trial, -1) + 1
        site = f"{trial}#site{i}"
        sites.append((site, clean(r["facility"]), clean(r["city"]), clean(r["state"]),
                      clean(r["country"]), r["latitude"] or None, r["longitude"] or None))
        edges.append((trial, site))
    part.write("TrialSite", sites)
    part.write("has_site", edges)


def texts(registry, pubs, pmid_texts):
    """(owner id, text) to embed: trial title + brief summary, paper title + abstract."""
    seen = set()
    for r in tsv(registry / "nodes_Trial.tsv.gz"):
        if r["curie"] not in seen:
            seen.add(r["curie"])
            if text := clean(" ".join(filter(None, (r["title"], r["brief_summary"])))):
                yield r["curie"], text
    with gzip.open(pmid_texts, "rt", encoding="utf-8") as f:
        cache = json.load(f)
    for p in pubs:
        rec = cache.get(p.removeprefix("pubmed:")) or {}
        if text := clean(" ".join(filter(None, (rec.get("title"), rec.get("abstract"))))):
            yield p, text


def embed_part(part, items, model_id, chunk=50_000):
    """Write a TextEmbedding node and has_embedding edge per (owner id, text).

    Vectors are normalized and rounded to 4 decimals. The same device gives the
    same output on every run; CPU and MPS differ in the 4th decimal, so the
    manifest records the device.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id)
    items = iter(items)
    # Chunks let encode sort by length (less padding) without holding every text.
    while batch := list(islice(items, chunk)):
        ids, docs = zip(*batch)
        vectors = model.encode(list(docs), batch_size=256, normalize_embeddings=True)
        part.write("TextEmbedding", [(f"{i}#emb", ";".join(map("{:.4f}".format, v.tolist())))
                                     for i, v in zip(ids, vectors)])
        part.write("has_embedding", [(i, f"{i}#emb") for i in ids])
    return {"embedding_model": model_id,
            "embedding_dims": model.get_sentence_embedding_dimension(),
            "embedding_device": str(model.device)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build(out_root, registry, ctgov_dirs, pubmed_dir, pmid_texts, embed_model, processes=None):
    """Write releases/<release_id>/ and return its path."""
    out_root = Path(out_root)
    tmp = out_root / f".building-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    t0 = time.time()

    thin, full = Part(tmp / "thin"), Part(tmp / "full")
    trials, entities, pubs = build_thin(Path(registry), thin)
    thin.close()
    print(f"thin: {thin.counts} ({time.time() - t0:.0f}s)", flush=True)
    extractions, extracted = build_full(ctgov_dirs, pubmed_dir, full, trials, entities, pubs,
                                        processes)
    build_sites(Path(registry), full, trials)
    print(f"full: {full.counts} ({time.time() - t0:.0f}s)", flush=True)
    embedding = embed_part(full, texts(Path(registry), sorted(pubs.union(extracted)), pmid_texts),
                           embed_model)
    full.close()
    print(f"embeddings: {full.counts.get('TextEmbedding', 0)} ({time.time() - t0:.0f}s)", flush=True)

    files = {str(p.relative_to(tmp)): sha256(p) for p in sorted(tmp.rglob("*.tsv.gz"))}
    release_id = hashlib.sha256(
        "".join(f"{k}\t{v}\n" for k, v in files.items()).encode()).hexdigest()[:12]
    manifest = {
        "release_id": release_id,
        **embedding,
        "inputs": {"registry": str(registry), "ctgov": [str(d) for d in ctgov_dirs],
                   "pubmed": str(pubmed_dir), "pmid_texts": str(pmid_texts), **extractions},
        "counts": {"thin": thin.counts, "full": full.counts},
        "files": files,
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    final = out_root / release_id
    if final.exists():  # Same inputs as an earlier build: identical files.
        shutil.rmtree(tmp)
    else:
        tmp.rename(final)
    print(f"release {release_id} at {final} ({time.time() - t0:.0f}s)", flush=True)
    return final
