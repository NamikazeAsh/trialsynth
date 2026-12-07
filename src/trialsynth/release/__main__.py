"""python -m trialsynth.release build"""

import click

from trialsynth.base.extract.paths import (
    CLINICALTRIALS_DIR,
    PMID_TEXTS_CACHE,
    RESULTS_GROUNDED_CTGOV_DIR,
    RESULTS_GROUNDED_DIR,
    TRIALSYNTH_BASE,
)
from trialsynth.trialkg.db.config import EMBED_MODEL

from . import build as build_release


@click.group()
def main():
    """Build trialkg releases."""


@main.command()
@click.option("--registry-dir", type=click.Path(exists=True, file_okay=False),
              default=str(CLINICALTRIALS_DIR.base), show_default=True,
              help="Folder with nodes_Trial, nodes_BioEntity, edges, "
                   "trial_publication_edges and trial_locations .tsv.gz files.")
@click.option("--ctgov-dir", "ctgov_dirs", multiple=True,
              type=click.Path(exists=True, file_okay=False),
              default=[str(TRIALSYNTH_BASE.base / "ctgov-s3-batch-11-17" / "processed"),
                       str(RESULTS_GROUNDED_CTGOV_DIR.base)], show_default=True,
              help="Grounded ctgov extraction folders. Repeatable; when a trial is "
                   "in several, the first folder wins.")
@click.option("--pubmed-dir", type=click.Path(exists=True, file_okay=False),
              default=str(RESULTS_GROUNDED_DIR.base / "output-grounded"), show_default=True,
              help="Grounded PubMed extraction folder.")
@click.option("--pmid-texts", type=click.Path(exists=True, dir_okay=False),
              default=str(PMID_TEXTS_CACHE), show_default=True,
              help="PMID text cache (title, abstract) for paper embeddings.")
@click.option("--embed-model", default=EMBED_MODEL, show_default=True,
              help="Sentence-transformers model; trialkg must use the same.")
@click.option("--out", type=click.Path(file_okay=False),
              default=str(TRIALSYNTH_BASE.base / "releases"), show_default=True,
              help="Releases folder; the release is written to <out>/<release_id>/.")
@click.option("--processes", type=int, default=None, help="Worker processes (default: all cores).")
def build(registry_dir, ctgov_dirs, pubmed_dir, pmid_texts, embed_model, out, processes):
    """Write a release folder from registry files and grounded extractions."""
    build_release(out, registry_dir, list(ctgov_dirs), pubmed_dir, pmid_texts, embed_model,
                  processes)


if __name__ == "__main__":
    main()
