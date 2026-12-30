# Memweave Core

Local hybrid search for Python applications. Supply records and an embedding
provider. Get ranked IDs, text, and the evidence behind each score. No daemon,
cloud account, or monitoring endpoint required.

## Quick start

From a checkout, run `uv sync` or `pip install .`. Use Python 3.11+ with SQLite
FTS5 and loadable extension support. The example assumes an Ollama endpoint
you control with `bge-m3` already pulled.

```python
from pathlib import Path
from memweave_core import Index, Ollama, Record

index = Index(Path("catalog.sqlite"), Ollama("http://localhost:11434"))
index.upsert(
    [
        Record("a", "manuals", "Open the battery compartment."),
        Record("b", "manuals", "Replace both cells."),
    ]
)
for hit in index.search("battery", scope="manuals", limit=5):
    print(hit.id, hit.score, hit.explain)
related = index.similar("a", scope="manuals")  # no provider request
index.delete(["b"])
```

Applications own ingest, chunking, permissions, freshness and presentation.
Give each tenant a separate directory, SQLite path and access boundary. Never
take a path or endpoint from a search request. Scope is a retrieval filter,
**not** authorization. Omitting it searches the entire database. Record IDs
must be unique within a database, not just within a scope. Verify source
access and revisions before displaying results.

## How it works

- Upserts reuse unchanged ID/text embeddings. Each call embeds missing distinct
  texts as one batch outside the write lock. Bound batch size in the caller.
  A custom provider exposes a stable `fingerprint: str` and
  `embed(list[str]) -> list[list[float]]` in input order. Changing endpoint or
  model requires a fresh index. Rebuild on in-place model changes, too.
- Text, FTS and vector changes commit together. Use one ordered writer per
  collection. WAL readers see committed snapshots. `readonly=True` opens an
  existing database without initialization; keep SQLite WAL sidecars accessible.
  Use local storage, not a network filesystem. Deletes remove logical records,
  not forensic copies in journals or backups. Store and protect indexes as
  plaintext. Text and queries go to the configured provider.
- Search combines BM25 and cosine ranks with reciprocal rank fusion. A hit gets
  `0.5 × 61 / (60 + rank)` per list, starting at rank one. Missing lists
  contribute zero. Scores are not probabilities. Similarity uses cosine only.
  The lower-level ranking API also supports score weights, eligibility and
  record boosts. Scopes restrict both candidate lists before ranking.
- Starting at 4,096 records, binary signs shortlist up to eight times the
  candidate pool (max 4,096), then sqlite-vec reranks full vectors. This can
  miss neighbors. Small scopes, pending signatures and unavailable acceleration
  fall back to exact search. Set `exact=True` for a baseline.
- For rebuilds, serialize writers. Call `generations.prepare_generation(root,
  fingerprint)` with an existing root. Build or resume in the returned
  directory. Validate completeness before `publish_generation(root, path)`;
  readers resolve `active_cache(root)` once per request. Keep old generations
  until all readers have closed. Never replace an open SQLite file.

## Optional monitoring

Off by default. Set `MEMWEAVE_TELEMETRY=1` to write JSON lines to stderr, or
add `MEMWEAVE_TELEMETRY_FILE` with a dedicated absolute path in an existing
writable directory. One writer per file; rotates at 2 MiB, keeping one backup.
Configure your own collector (for example Grafana Alloy) to forward only
this file to your Loki instance. In Grafana, select your Loki data source and
parse lines with `| json`. No destination, credentials or network exporter
ship here. Alternatively pass `observer=callable` to receive these events
instead of environment-configured output.

Events contain only component, operation (embed, upsert, delete or search),
status, duration_ms and count. Search counts returned hits; writes and
embedding calls count inputs. No text, IDs, exception strings, paths or
provider settings. Telemetry is best effort and never required for retrieval.

## Development and provenance

Run `uv run pytest`, `uv run ruff check .`, and `uv build`. Tests use synthetic
records and local SQLite, no model server. Derived from the MIT-licensed
[Memweave](https://github.com/sachinsharma9780/memweave) fork snapshot
`93d729a658b95fc6d78166eb2d007941c9c8e0d3`, retaining compatible row types,
cache fingerprints, keyword conversion and native chunk queries. The record
adapter uses a dedicated schema; use the lower-level APIs for legacy stores,
not the record constructor. See [LICENSE](LICENSE).

## Versioning

After checks pass on `main`, CI bumps the patch version, updates `uv.lock`,
builds the package and pushes the release commit and `vX.Y.Z` tag together.
For a minor or major release, run `uv version --bump minor` or
`uv version --bump major` and commit both files. CI keeps that version.
