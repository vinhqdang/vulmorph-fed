"""Build program graphs and node-label views for the abstraction-metric pilot.

Graphs are rebuilt from colab_data/{corpus}.json.gz, which holds the exact
deduplicated sample and project-disjoint folds of the main study, so trained
AUCs are comparable with the earlier runs. Every view maps each node to one
string; ids are corpus-wide here and cut to training-only per fold later.
"""
import gzip, json, random, re, sys, zlib
from collections import Counter
import torch
sys.path.insert(0, ".")
from data.loaders.ast_graphs import code_to_ast_graph, C_LANGUAGE

corpus = sys.argv[1] if len(sys.argv) > 1 else "bigvul"
d = json.load(gzip.open(f"colab_data/{corpus}.json.gz"))
vocab, anon = {"<UNK>": 0}, {"<UNK>": 0}
graphs, keep = [], []
for i, code in enumerate(d["codes"]):
    g = code_to_ast_graph(code, vocab, max_nodes=200, taxonomy_size=8,
                          anon_vocab=anon, grow_vocab=True)
    if g is not None:
        graphs.append(g); keep.append(i)
assert len(graphs) == len(d["codes"]), (len(graphs), len(d["codes"]))
inv_lex = {v: k for k, v in vocab.items()}
inv_anon = {v: k for k, v in anon.items()}
kname = lambda k: C_LANGUAGE.node_kind_for_id(int(k)) if k < C_LANGUAGE.node_kind_count else "FALLBACK"

def subtok(t):
    parts = re.split(r"[_\W]+|(?<=[a-z])(?=[A-Z])", t)
    parts = [p.lower() for p in parts if p]
    return parts[0] if parts else t

leaf_freq = Counter()
for g in graphs:
    for x in g.x_lex.tolist():
        t = inv_lex[x]
        if t != "<INTERNAL>":
            leaf_freq[t] += 1
top50 = {t for t, _ in leaf_freq.most_common(50)}
rng = random.Random(7)
all_kinds = list(range(C_LANGUAGE.node_kind_count + 1))
rand16 = {k: rng.randrange(16) for k in all_kinds}
IDENT = {"identifier", "field_identifier", "type_identifier",
         "statement_identifier"}

def numbucket(t):
    try:
        v = int(t.rstrip("uUlL"), 0)
    except Exception:
        return "NUMx"
    return "N0" if v == 0 else "N1" if v == 1 else "Nsmall" if abs(v) < 256 else "Nbig"

VIEWS = ["lexical", "anon", "kind", "op", "op_kind", "lex_kind", "anon_kind",
         "kind_parent", "kind_depth", "subtok", "hash64", "kind_rand16",
         "lex_top50", "kind_lit", "anon_flat", "kind_sib"]
strings = {v: [] for v in VIEWS}
for g in graphs:
    n = g.num_nodes
    parent = [-1] * n
    et, ei = g.edge_type, g.edge_index
    for s, t in ei[:, et == 0].t().tolist():
        parent[t] = s
    prev_sib = [-1] * n
    for s, t in ei[:, et == 2].t().tolist():
        prev_sib[t] = s
    depth = [0] * n
    for i in range(n):
        depth[i] = depth[parent[i]] + 1 if parent[i] >= 0 else 0
    K = [kname(k) for k in g.x_kind.tolist()]
    L = [inv_lex[x] for x in g.x_lex.tolist()]
    A = [inv_anon[x] for x in g.x_anon.tolist()]
    O = [str(x) for x in g.x_morph.tolist()]
    row = {v: [] for v in VIEWS}
    for i in range(n):
        k, l, a, o = K[i], L[i], A[i], O[i]
        leaf = l != "<INTERNAL>"
        row["lexical"].append(l)
        row["anon"].append(a)
        row["kind"].append(k)
        row["op"].append(o)
        row["op_kind"].append(k + "|" + o)
        row["lex_kind"].append(k + "|" + l)
        row["anon_kind"].append(k + "|" + a)
        row["kind_parent"].append(k + "|" + (K[parent[i]] if parent[i] >= 0 else "ROOT"))
        row["kind_depth"].append(k + "|" + str(min(depth[i] // 3, 4)))
        row["subtok"].append("W:" + subtok(l) if (leaf and k in IDENT) else k)
        row["hash64"].append("H%d" % (zlib.crc32(l.encode()) % 64) if leaf else k)
        row["kind_rand16"].append("R%d" % rand16[int(g.x_kind[i])])
        row["lex_top50"].append(l if (leaf and l in top50) else k)
        row["kind_lit"].append(numbucket(l) if k == "number_literal" else k)
        row["anon_flat"].append(re.sub(r"_\d+$", "", a) if leaf else k)
        row["kind_sib"].append(k + "|" + (K[prev_sib[i]] if prev_sib[i] >= 0 else "FIRST"))
    for v in VIEWS:
        strings[v].append(row[v])

ids = {}
for v in VIEWS:
    voc = {}
    ids[v] = [torch.tensor([voc.setdefault(s, len(voc) + 1) for s in r]) for r in strings[v]]
    print(v, "alphabet", len(voc))
torch.save({"graphs": graphs, "views": ids, "y": d["y"], "project": d["project"],
            "folds": d["folds"]}, f"experiments/pilot/{corpus}_views.pt")
