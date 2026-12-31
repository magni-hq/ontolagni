import ast, glob, hashlib, json, os, pathlib, subprocess, sys, time
import pytest
from ontolagni import build, write, Onto, verify

ROOT = os.path.dirname(os.path.dirname(__file__))


def catalog():
    L = []
    def add(p, size, keys=None):
        L.append(json.dumps({"path": p, "sha": hashlib.sha256(p.encode()).hexdigest(), "size": size,
                             "meta": {"keys": keys} if keys else {}}))
    for c in ["deepseek-h100-20260115", "llama-mmlu-a100-20260203", "gemma-2b-l4", "phi-a100-20260301"]:
        for j in range(30):
            add(f"logs/{c}/dispatch/jobs/b2-t{j}-01/vllm.log", 1000 + j)
            add(f"logs/{c}/probe/census/nodes-w{j}.csv", 500)
        add(f"research/{c}/dialogs/agent.jsonl", 9000, ["kind", "role", "text"])
    add("data/sample-h100/batch-v1/prompts.jsonl", 4_000_000, ["prompt", "id"])
    return L


@pytest.fixture(scope="module")
def onto(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("o"))
    nodes, meta = build(catalog())
    write(nodes, meta, d)
    return Onto(d), d


OPTIONAL = {"boto3"}  # imported lazily by publish.py for s3:// destinations (documented optional dependency)


def test_siloed_no_store_imports():
    """ontolagni never imports the store (traceDB); everything else is stdlib, plus lazily imported optional deps."""
    bad = []
    for f in glob.glob(f"{ROOT}/ontolagni/*.py"):
        tree = ast.parse(pathlib.Path(f).read_text())
        top = set(map(id, tree.body))
        for n in ast.walk(tree):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                   [n.module or ""] if isinstance(n, ast.ImportFrom) and n.level == 0 else []
            for m in (x.split(".")[0] for x in mods):
                if m == "tracedb" or (m not in sys.stdlib_module_names and m != "ontolagni"
                                      and (m not in OPTIONAL or id(n) in top)):
                    bad.append((f, m))
    assert not bad, bad


def test_derived_fields(onto):
    o, _ = onto
    n = o.nodes["logs/deepseek-h100-20260115"]
    assert n["model"] == "deepseek" and n["chip"] == "h100" and n["date"] == "20260115" and n["kind"] == "logs"
    assert o.nodes["logs/llama-mmlu-a100-20260203"]["chip"] == "a100"
    assert "date" not in o.nodes["logs/gemma-2b-l4"]  # nothing invented


def test_find_ranks_and_filters(onto):
    o, _ = onto
    r = o.find("deepseek vllm logs")
    assert r[0]["id"].startswith("logs/deepseek-h100-20260115")
    assert all(x["chip"] == "a100" for x in o.find("", chip="a100", depth=2) if "chip" in x)
    assert o.find("dialogs agent")[0]["id"].endswith("dialogs") or "dialogs" in o.find("dialogs agent")[0]["id"]
    assert o.find("prompt")[0]["id"].startswith("data/sample-h100")  # matched via schema keys
    miss = o.find("zzzznotthere")  # never an empty answer: one hint card saying where to look next
    assert len(miss) == 1 and miss[0]["kind"] == "hint" and miss[0]["id"] is None and "search" in miss[0]["next"]


def test_where_longest_prefix(onto):
    o, _ = onto
    w = o.where("logs/deepseek-h100-20260115/dispatch/jobs/b2-t3-01/vllm.log")
    ids = [x["id"] for x in w]
    assert ids[0] == "logs/deepseek-h100-20260115/dispatch/jobs"  # deepest owner (max_depth=4)
    assert ids[-2:] == ["logs/deepseek-h100-20260115", "logs"]
    assert o.where("nonexistent/x") == []


def test_cards_always_carry_cost_and_plan_first(onto):
    o, _ = onto
    c = o.find("deepseek")[0]
    assert c["next"]["est_raw_bytes"] == c["bytes"] and "tracedb ls" in c["next"]["list"]


def test_verify_correct_then_detects_drift(onto):
    o, d = onto
    assert verify(o, catalog())["ok"]
    drift = catalog()
    r = json.loads(drift[0]); r["sha"] = "0" * 64; drift[0] = json.dumps(r)
    v = verify(o, drift)
    assert not v["ok"] and "logs/deepseek-h100-20260115" in v["bad"]
    v2 = verify(o, catalog()[:-1])
    assert not v2["ok"]


def test_quick_load_and_query(tmp_path, monkeypatch):
    # 40k-node scale (10x real: ~3.8k; field-weighted index build is part of load) must still load+query fast
    lines = []
    for c in range(400):
        for j in range(50):
            p = f"logs/camp{c}-b300-2026{(c%12)+1:02d}01/seat{j}/jobs/job{j}/x.log"
            lines.append(json.dumps({"path": p, "sha": hashlib.sha256(p.encode()).hexdigest(), "size": 10}))
    nodes, meta = build(lines); write(nodes, meta, str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("ONTOLAGNI_CACHE", "0")
    t = time.process_time(); o = Onto(str(tmp_path)); load = time.process_time() - t  # CPU time: robust to a loaded box
    monkeypatch.setenv("ONTOLAGNI_CACHE", "1")
    Onto(str(tmp_path))  # builds and writes the cache
    t = time.process_time(); oc = Onto(str(tmp_path)); cached = time.process_time() - t
    assert cached < load / 2 and oc.find("camp77 seat3 x log") == o.find("camp77 seat3 x log"), (cached, load)
    t = time.process_time()
    for _ in range(50): o.find("camp77 seat3 x log")
    q = (time.process_time() - t) / 50
    assert load < 1.5 and q < 0.02, (load, q, len(o.nodes))


def test_cli_roundtrip(tmp_path):
    cat = tmp_path / "c.jsonl"; cat.write_text("\n".join(catalog()))
    env = {**os.environ, "PYTHONPATH": ROOT}
    run = lambda *a: subprocess.run([sys.executable, "-m", "ontolagni.cli", "--dir", str(tmp_path / "o"), *a],
                                    capture_output=True, text=True, env=env)
    assert run("build", str(cat)).returncode == 0
    assert run("verify", str(cat)).returncode == 0
    out = json.loads(run("find", "deepseek").stdout)
    assert out and out[0]["id"].startswith("logs/deepseek")


def test_profile_fields_flow_to_nodes_and_agent_index(tmp_path):
    import json
    from ontolagni.build import build
    from ontolagni.render import render
    cat = [json.dumps({"path": "repos/p/a.py", "sha": "a" * 64, "size": 3, "meta": {"mtime": 1_700_000_000}}),
           json.dumps({"path": "repos/p/b.py", "sha": "b" * 64, "size": 3, "meta": {"mtime": 1_700_900_000}})]
    nodes, meta = build(cat, describe={"repos/p": {"summary": "P. does x.", "status": ["works"], "metrics": ["10 tok/s"]}})
    p = next(n for n in nodes if n["id"] == "repos/p")
    assert p["mtime_min"] == 1_700_000_000 and p["mtime_max"] == 1_700_900_000 and p["status"] == ["works"] and p["weekly"]
    render(nodes, meta, str(tmp_path))
    ai = json.loads((tmp_path / "agent_index.json").read_text())["projects"]["repos/p"]
    assert ai["status"] == ["works"] and ai["metrics"] == ["10 tok/s"] and ai["mtime_max"] == 1_700_900_000


def test_find_never_returns_empty_and_points_to_full_text(onto):
    o, _ = onto
    r = o.find("zzqx nonexistentthing")
    assert len(r) == 1 and r[0]["kind"] == "hint"
    assert r[0]["next"]["search"] == "tracedb search 'zzqx nonexistentthing' --limit 20"
    assert r[0]["next"]["runbook"] == "ontolagni find ops search"


def test_ui_and_usage_words_find_each_other(tmp_path):
    L = [json.dumps({"path": p, "sha": hashlib.sha256(p.encode()).hexdigest(), "size": 10, "meta": {}})
         for p in ("ops/rsi-vis/README.md", "rsi/usage/gap-lanes.json", "logs/other/x.log")]
    nodes, meta = build(L)
    write(nodes, meta, str(tmp_path))
    o = Onto(str(tmp_path))
    for q in ("visualization", "dashboard", "viz"):
        assert o.find(q)[0]["id"] == "ops/rsi-vis", q
    assert o.find("claude spend")[0]["id"] == "rsi/usage"


class _GcState:  # unpickles to gc.isenabled() as it is DURING the cache load
    def __reduce__(self):
        import gc
        return (gc.isenabled, ())


def _cache_with(tmp_path, monkeypatch, meta):
    import pickle
    nodes, m = build([json.dumps({"path": "logs/a/x.log", "sha": "0" * 64, "size": 1})]); write(nodes, m, str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("ONTOLAGNI_CACHE", "1")
    p = Onto._cache_path(str(tmp_path))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(meta if isinstance(meta, bytes) else pickle.dumps({"meta": meta}))


def test_cache_load_runs_with_gc_off_and_restores_it(tmp_path, monkeypatch):
    import gc
    _cache_with(tmp_path, monkeypatch, _GcState())
    assert gc.isenabled()
    assert Onto(str(tmp_path)).meta is False
    assert gc.isenabled() is True


def test_cache_load_leaves_a_callers_disabled_gc_disabled(tmp_path, monkeypatch):
    import gc
    _cache_with(tmp_path, monkeypatch, _GcState())
    gc.disable()
    try:
        assert Onto(str(tmp_path)).meta is False
        assert gc.isenabled() is False
    finally:
        gc.enable()


def test_corrupt_cache_rebuilds_and_restores_gc(tmp_path, monkeypatch):
    import gc
    _cache_with(tmp_path, monkeypatch, b"not a pickle")
    o = Onto(str(tmp_path))
    assert gc.isenabled() is True
    assert sorted(o.nodes) == ["logs", "logs/a"]  # rebuilt from ontology.jsonl


def _build_onto(tmp_path, paths):
    lines = [json.dumps({"path": p, "sha": hashlib.sha256(p.encode()).hexdigest(), "size": 10, "meta": {}})
             for p in paths]
    nodes, meta = build(lines)
    write(nodes, meta, str(tmp_path))
    return Onto(str(tmp_path))


def test_repair_vblob_matches_joined_edges_and_200_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    o = _build_onto(tmp_path / "edge", [
        "logs/kv/a.log", "logs/opt/a.log", "logs/x/a.log", "logs/zz/a.log", "logs/cache/a.log",
        "logs/kvcache/a.log", "logs/kvcacheopt/a.log", "logs/kvcachezz/a.log", "logs/zzcache/a.log",
        "logs/cachekv/a.log", "logs/cachekvcache/a.log",
        "logs/xcache/a.log", "logs/kvcachex/a.log",
        "logs/unkcache/a.log", "logs/kvcacheunk/a.log",
    ])
    got = o._repair("cache")
    assert got == [("kvcache", 0.5), ("kvcacheopt", 0.5), ("kvcachezz", 0.5), ("zzcache", 0.5)]
    blob = o._vblob
    assert o._repair("cache") == got
    assert o._vblob is blob

    p200 = ["logs/cache/a.log"] + [f"logs/p{i:03d}/a.log" for i in range(200)] + [
        f"logs/p{i:03d}cache/a.log" for i in range(200)
    ]
    o200 = _build_onto(tmp_path / "cap200", p200)
    r200 = o200._repair("cache")
    assert r200 == [(f"p{i:03d}cache", 0.5) for i in range(48)]

    o201 = _build_onto(tmp_path / "cap201", p200 + ["logs/p200/a.log", "logs/p200cache/a.log"])
    assert o201._repair("cache") == []


def test_find_dedup_hit_count_prefix_post_and_top_k(tmp_path, monkeypatch):
    import math
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    # 1) Compound repair ("kvcache") yields ("kv", 1.0) + ("cache", 1.0), duplicating query word "kv":
    #    hit_cnt must count "kv" once (set semantics), matching exact reference math.
    paths = [
        "logs/kv/a.log", "logs/kv/b.log", "logs/kv/c.log",
        "logs/cache/a.log", "logs/cache/b.log", "logs/cache/c.log",
        "logs/kv-only/a.log", "logs/kv-cache-both/a.log",
        "logs/deepalpha-deepbeta/a.log", "logs/deepgamma/a.log",
        "logs/20261001/a.log", "logs/20261002/a.log", "logs/20261001-20261002/a.log",
    ] + [f"logs/filler{i:02d}/a.log" for i in range(45)]
    o = _build_onto(tmp_path, paths)

    # Exact reference computation for a query (mirrors pre-optimization set-based hit_terms + full sort)
    def ref_find(q, limit=10):
        terms, words = o._parse(q)
        N = len(o.nodes)
        sc = {}; ht = {}
        nterms = 0; multi = len(words) > 1
        want_kind = {k for w in words for k in ({"logs": "logs", "log": "logs"}.get(w), ) if k}
        for term, w in terms:
            if term.startswith("~"):
                post, tw = [(i, c) for k in o._prefix_terms(term[1:]) for i, c in o._inv[k]], w
            else:
                post, tw = o._inv.get(term), w
                if not post and len(term) >= 3 and w >= 1.0:
                    post = [(i, c) for k in o._prefix_terms(term) for i, c in o._inv[k]]
                    tw = w * 0.7
            if not post: continue
            if w >= 1.0: nterms += 1
            if len(post) > 0.3 * N and multi: continue
            k = tw * math.log(1 + (N - len(post) + 0.5) / (len(post) + 0.5))
            for i, c in post:
                sc[i] = sc.get(i, 0.0) + k * c
                if w >= 1.0:
                    ht.setdefault(i, set()).add(term)
        out = []
        for i, s in sc.items():
            n = o.nodes[i]
            if n["depth"] == 1: continue
            if s > 0:
                cov = len(ht.get(i, ())) / max(nterms, 1)
                s *= (0.4 + 0.6 * cov * cov) * o._sz[i]
                if want_kind and n.get("kind") in want_kind: s *= 1.3
                if n.get("kind") == "ops": s *= 1.6
            out.append((-s, n["depth"], i))
        out.sort()
        out = out[:max(limit, 40)]
        nw = len(words)
        for idx, (ms, d, i) in enumerate(out):
            s = -ms
            if nw and nw <= len(o._idt[i]) and all(w in o._idt[i] for w in words):
                s *= 1.25
            out[idx] = (-s, d, i)
        out.sort()
        return [(i, round(-s, 3)) for s, _, i in out[:limit]]

    for q in ("kvcache kv", "deep logs", "october logs", "filler", "dee", "xx kv"):
        got = [(r["id"], r["score"]) for r in o.find(q, limit=10)]
        assert got == ref_find(q, limit=10), (q, got, ref_find(q, limit=10))
    assert any("deep" in r["id"] for r in o.find("dee", limit=10))
    assert any("kv" in r["id"] for r in o.find("xx kv", limit=10))

    # Boundary: plen == 0.3 * N in a multi-word query must NOT be skipped (strictly > 0.3 * N).
    # 1 root ("logs") + 9 depth-2 nodes = 10 nodes; "tag" in 3 nodes -> plen=3 == 0.3*10.
    bpaths = [f"logs/tag{i}/a.log" for i in range(3)] + [f"logs/other{i}/a.log" for i in range(6)]
    ob = _build_onto(tmp_path / "b30", bpaths)
    assert len(ob.nodes) == 10 and len(ob._inv["tag"]) == 3
    res_b = ob.find("tag other0", limit=10)
    assert any("tag0" in r["id"] for r in res_b)

    # Boundary: shortlist size max(limit, 40) boosts rank #40 (idx 39) into top 5, but NOT rank #41 (idx 40).
    sl_lines = []
    for k in range(39):
        for fn in range(5):
            p = f"logs/m{k:02d}/f{fn}.log"
            sl_lines.append(json.dumps({"path": p, "sha": hashlib.sha256(p.encode()).hexdigest(), "size": 10, "meta": {}}))
    for name in ("z39-alpha", "z40-alpha"):
        p = f"logs/{name}/x.log"
        sl_lines.append(json.dumps({"path": p, "sha": hashlib.sha256(p.encode()).hexdigest(), "size": 10, "meta": {}}))
    nodes_s, meta_s = build(sl_lines)
    for n in nodes_s:
        if n["id"].startswith("logs/m"):
            n["topic"] = "alpha"
            n["summary"] = "alpha"
        elif n["id"].startswith("logs/z"):
            n["summary"] = "pad " * 12
    write(nodes_s, meta_s, str(tmp_path / "sl40"))
    os4 = Onto(str(tmp_path / "sl40"))
    ids4 = [r["id"] for r in os4.find("alpha", limit=5)]
    assert "logs/z39-alpha" in ids4 and "logs/z40-alpha" not in ids4, ids4
