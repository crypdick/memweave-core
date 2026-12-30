import asyncio
import json
import sqlite3
import struct
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import aiosqlite
import pytest
import sqlite_vec

from memweave_core import Index, Ollama, Record, vectors
from memweave_core.generations import active_cache, prepare_generation, publish_generation
from memweave_core.primitives import RawSearchRow, build_fts_query
from memweave_core.ranking import fuse
from memweave_core.telemetry import observe


class FixtureProvider:
    fingerprint = "fixture"

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return [[1.0 if "sun" in text else -1.0] * 8 for text in texts]


def test_record_isolation_and_immutable_provider(tmp_path):
    p = FixtureProvider()
    a = Index(tmp_path / "one", p)
    b = Index(tmp_path / "two", p)
    a.delete(["1"])
    assert a.search("sun") == [] and a.similar("1") == []
    records = [Record("1", "A", "sun"), Record("2", "B", "sun"), Record("3", "B", "cloud")]
    a.upsert(records)
    a.upsert(records)
    assert p.calls == [["sun", "cloud"]]
    assert b.count() == 0
    assert a.count("B") == 2
    assert a.search("sun", scope="A")[0].score == 1
    assert a.search("sun", scope="A")[0].explain["text_rank"] == 1
    assert [h.id for h in a.search("sun", scope="B")] == ["2", "3"]
    assert a.similar("1", scope="B") == []
    before = len(p.calls)
    assert a.similar("2", scope="B")[0].id == "3"
    assert len(p.calls) == before
    with pytest.raises(ValueError):
        a.search("sun", scope="")
    with pytest.raises(ValueError):
        a.upsert([records[0]] * 2)
    a.upsert([Record("2", "B", "cloud")])
    assert all(h.explain["text_rank"] is None for h in a.search("sun", scope="B"))
    a.delete(["1"])
    assert a.count() == 2
    with a._open() as db:
        assert not db.execute("select * from chunks_vec where id='1'").fetchall()
        assert not db.execute("select * from chunks_fts where chunks_fts match 'sun'").fetchall()
    p.fingerprint = "new"
    with pytest.raises(ValueError):
        Index(tmp_path / "one", p)


def test_atomicity(tmp_path):
    p = FixtureProvider()
    i = Index(tmp_path / "db", p)
    i.upsert([Record("a", "x", "sun")])
    with closing(sqlite3.connect(i.path)) as db:
        db.executescript("""CREATE TRIGGER reject BEFORE INSERT ON chunks WHEN new.id='b'
        BEGIN SELECT RAISE(ABORT,'bad batch'); END;""")
    with pytest.raises(sqlite3.IntegrityError):
        i.upsert([Record("a", "x", "cloud"), Record("b", "x", "sun")])
    assert i.search("sun")[0].text == "sun"
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda n: i.upsert([Record(str(n), "x", str(n))]), range(10)))
    assert i.count() == 11


def test_automatic_and_async(tmp_path):
    i = Index(tmp_path / "db", FixtureProvider())
    i.upsert(Record(str(n), "x", "cloud" if n else "sun") for n in range(4096))
    hit = i.search("sun")[0]
    assert hit.explain["accelerator"] == "ann"
    exact = Index(i.path, i.provider, exact=True).search("sun")[0]
    assert exact.explain["accelerator"] == "exact"
    assert (hit.id, hit.score) == (exact.id, exact.score)

    async def verify():
        async with aiosqlite.connect(i.path) as db:
            await db.enable_load_extension(True)
            await db.load_extension(sqlite_vec.loadable_path())
            blob = struct.pack("<8f", *[8**-0.5] * 8)
            ids = await vectors.shortlist(db, blob, 10, i.model, "x", "")
            assert len(json.loads(ids)) == 80
            rows = await vectors.read_vectors(db, blob, 10, i.model, "x", "", ids)
            assert rows[0].path == "0"
            assert await vectors.centroid(db, "0", i.model) == pytest.approx([8**-0.5] * 8)
            with pytest.raises(ValueError):
                await vectors.centroid(db, "unknown", i.model)

    asyncio.run(verify())
    i.delete(["0"])
    with i._open() as db:
        assert not db.execute("SELECT id FROM ann_signs WHERE id='0'").fetchall()


def test_generation(tmp_path):
    assert active_cache(tmp_path) is None
    path, created = prepare_generation(tmp_path, "A")
    assert created and prepare_generation(tmp_path, "A") == (path, False)
    publish_generation(tmp_path, path)
    next_path, created = prepare_generation(tmp_path, "B")
    assert created and active_cache(tmp_path) == path
    publish_generation(tmp_path, next_path)
    assert active_cache(tmp_path) == next_path
    with pytest.raises(ValueError):
        publish_generation(tmp_path, tmp_path / "../generation-escape")
    (tmp_path / "current-generation").write_text("../generation-escape")
    with pytest.raises(ValueError):
        active_cache(tmp_path)


def test_rank():
    def row(key, score):
        return RawSearchRow(key, key, "", 1, 1, "", score)

    semantic = [row("hidden", 1), row("x", 0.8), row("x", 0.7)]
    lexical = [row("x", 0.4)]
    result = fuse(semantic, lexical, keep=lambda key: key != "hidden")
    assert result.vector_ranks == {"x": 1}
    assert result.rows[0].score == 1
    assert fuse(semantic, lexical, weights=(0.5, 0.5), boost=lambda *_: 2).rows[
        0
    ].score == pytest.approx(1.2)
    extra = [row("hidden", 1), row("y", 99), row("y", 98), row("x", 1)]
    extended = fuse(semantic, lexical, extra=extra, keep=lambda key: key != "hidden")
    assert extended.extra_ranks == {"y": 1, "x": 2}
    both, only = extended.rows
    assert both.score == pytest.approx(1 + 0.5 * 61 / 62)
    assert only.path == "y" and only.score == 0.5
    assert only.vector_score is None and only.text_score is None
    for options in ({"weights": (0.7, 0.3)}, {"vector_only": True}):
        assert fuse(semantic, lexical, extra=extra, **options) == fuse(semantic, lexical, **options)
    assert build_fts_query('a" OR ?') == '"a" AND "OR"'


def test_telemetry(tmp_path, monkeypatch, capsys):
    i = Index(tmp_path / "db", FixtureProvider())
    monkeypatch.delenv("MEMWEAVE_TELEMETRY", raising=False)
    monkeypatch.delenv("MEMWEAVE_TELEMETRY_FILE", raising=False)
    i.upsert([Record("canary", "canary", "canary")])
    assert not capsys.readouterr().err
    monkeypatch.setenv("MEMWEAVE_TELEMETRY", "1")
    i.search("canary")
    lines = capsys.readouterr().err.splitlines()
    assert [json.loads(line)["operation"] for line in lines] == ["embed", "search"]
    assert "canary" not in str(lines)
    path = tmp_path / "events"
    monkeypatch.setenv("MEMWEAVE_TELEMETRY_FILE", str(path))
    path.write_bytes(b"x" * (2 * 1024 * 1024))
    with pytest.raises(ValueError), observe("search"):
        raise ValueError("canary")
    with observe("canary"):
        pass
    assert json.loads(path.read_text())["status"] == "error"
    assert "canary" not in path.read_text()
    monkeypatch.setenv("MEMWEAVE_TELEMETRY_FILE", str(tmp_path))
    i.delete(["canary"])


@pytest.mark.parametrize("bad", [[], [[0]], [[float("inf")]], [[1], [1]]])
def test_bad_embedding(tmp_path, bad):
    p = FixtureProvider()
    p.embed = lambda _: bad
    i = Index(tmp_path / "db", p)
    with pytest.raises(ValueError):
        i.upsert([Record("a", "A", "sun")])
    assert i.count() == 0


def test_ollama(monkeypatch):
    import httpx

    def endpoint(url, **kwargs):
        assert url == "http://localhost:11434/api/embed"
        assert kwargs["json"] == {"model": "bge-m3", "input": ["sun"], "truncate": False}
        return httpx.Response(200, json={"embeddings": [[1.0]]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", endpoint)
    p = Ollama("http://localhost:11434/")
    assert p.fingerprint == Ollama("http://localhost:11434").fingerprint
    assert p.embed(["sun"]) == [[1.0]]


def test_readonly_and_pending(tmp_path):
    p = FixtureProvider()
    i = Index(tmp_path / "db", p)
    i.upsert([Record("a", "A", "sun")])
    reader = Index(i.path, p, readonly=True)
    assert reader.search("sun")[0].id == "a"
    with pytest.raises(PermissionError):
        reader.delete(["a"])
    with pytest.raises(PermissionError):
        reader.upsert([Record("b", "A", "sun")])
    with i._open(write=True) as db:
        db.commit()
        vectors.refresh(db, 1)
        db.execute("UPDATE ann_signs SET bits=NULL")
    assert reader.search("sun")[0].explain["accelerator"] == "exact"
    with i._open(write=True) as db:
        db.commit()
        vectors.refresh(db, 1)
    with pytest.raises(ValueError):
        i.similar("a", scope="")
    assert i.search("sun", limit=4096)
    assert i.search("!!!")[0].explain["text_rank"] is None
    with closing(sqlite3.connect(tmp_path / "other")) as db:
        db.execute("CREATE TABLE other(id)")
    with pytest.raises(ValueError):
        Index(tmp_path / "other", p)
