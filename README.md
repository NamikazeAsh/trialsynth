# Trial Synth

Interpretation and integration of clinical trials data from multiple registries in a computable form

## Adding registries and processors

Getting data of each registry happens via a corresponding `Processor` object, its components, and relevant methods and functions.
Users create a `Processor` by composition; some require different work than others.

Some common components include:

- Fetcher: get raw data from a source (e.g. a REST API)
- Transformer: change the data into a desired format for downstream use
- Storer: save the data to some location(s)
- Validator: check the data for quality
- Configuration: management of processor behaviors
- CLI: entrypoint for downstream use

![Processor with common components](./composition.svg)

A user can add a registry and `Processor` by test-driven development. A pattern for doing this looks like:

- Get a sample response from the API and save it to a file
- Write the test for API stability
  - This can detect unexpected API behavior (e.g. changes or outages)
- Add the file to the imposter to use as a stubbed response
  - Add a new port for the stubbed service to the imposter and compose files
- Write the test for the processor's end-to-end behaviors
  - The input is the sample response
- Write the components and functions to make the test pass
  - Set the `url` environment variable for the `Processor` to the stub's port

## Installation

Run the following to install this repository's package in editable mode:

```bash
$ git clone https://github.com/gyorilab/trialsynth
$ cd trialsynth
$ uv venv --python 3.11
$ uv sync --all-groups
```

## Local run

Users can run all system components on their computers via the compose stack, wrapped by a shell script:

```bash
./run_e2e.sh
```

## Testing

Users can run all the suite of full system tests on their computers via the compose stack, wrapped by a shell script:

```bash
./test_e2e.sh
```

## trialkg

Clinical trial results graph served at trials.indra.bio, in
`src/trialsynth/trialkg`. `python -m trialsynth.release build` writes a release
folder; trialkg loads it into Neo4j and serves it.

The web app (gunicorn, port 8000) serves the trial results page
(`/trial-results`) and the REST API (`/api/trials`, `/api/trials/<id>`,
`/api/results/<id>/arms`, ...; docs at `/openapi`). Every API route reads through
one function in `trialsynth/trialkg/db/queries.py`.

```bash
docker compose -f docker/docker-compose.yml up -d --build          # run Neo4j + app
python -m trialsynth.trialkg.db.load ~/.data/trialsynth/releases/<release_id>   # load a release
# web: http://localhost:8000
```

Loading replaces the whole database and restarts the app; to roll back, load
the previous release. Settings are read with pystow: set
`TRIALSYNTH_NEO4J_URL`, `TRIALSYNTH_NEO4J_USER`, `TRIALSYNTH_NEO4J_PASSWORD`
and `TRIALSYNTH_EMBED_MODEL`, or the same keys (`neo4j_url`, ...) under
`[trialsynth]` in `~/.config/trialsynth.ini`. The release builder and the
loader both use `embed_model`, and the loader refuses a release embedded with
another model.

Development: install the `trialkg` dependency group, then
`python -m trialsynth.trialkg.web.app --debug`.

## References

[Test-driven development](https://tidyfirst.substack.com/p/canon-tdd)
[Mountebank](https://www.mbtest.org/)
