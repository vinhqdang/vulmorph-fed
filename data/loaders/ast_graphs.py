"""
AST-based graph construction (tree-sitter C).

Builds a syntax + def-use graph per C/C++ function:
  - nodes    : named AST nodes (pre-order, capped at `max_nodes`);
  - AST edges: bidirectional parent <-> child edges;
  - SIB edges: consecutive named siblings (source-order sequencing);
  - DU edges : def-use proxy linking successive occurrences of the same
               identifier leaf.

Node attributes stored on each PyG `Data` graph:
  - x_kind      : tree-sitter grammar node kind id in [0, NUM_AST_KINDS)
  - x_morph     : semantic operation taxonomy id in [0, |T| + 1)
  - lex_tokens  : per-node token strings preserving AST internal syntax labels
                  and raw project-specific leaf tokens (for fold-local vocab fitting)
  - norm_tokens : per-node token strings with per-function alpha-renaming of
                  user identifiers/literals (VAR1, FUN1, TYPE1, <NUM>, <STR>)
                  while retaining standard C keywords and libc/POSIX API names
  - x_lex       : integer tensor mapped from `lex_tokens`
  - x_norm      : integer tensor mapped from `norm_tokens`
"""

import collections
from typing import Dict, Iterable, List, Optional

import torch
from torch_geometric.data import Data

from data.morphology import get_taxonomy

try:
    import tree_sitter_c as _tsc
    from tree_sitter import Language as _Language, Parser as _Parser
    C_LANGUAGE = _Language(_tsc.language())
    _PARSER = _Parser(C_LANGUAGE)
    NUM_AST_KINDS = C_LANGUAGE.node_kind_count + 1   # +1 for FALLBACK_TOKEN
    FALLBACK_KIND = C_LANGUAGE.node_kind_count       # id used by token-graph fallback
    TS_AVAILABLE = True
except Exception:                                     # pragma: no cover
    C_LANGUAGE = _PARSER = None
    NUM_AST_KINDS, FALLBACK_KIND, TS_AVAILABLE = 364, 363, False

from data.loaders.api_classes import API_CLASSES, classify_api

STD_API_NAMES = frozenset().union(*API_CLASSES.values())
STD_CONSTANTS = frozenset({
    "NULL", "true", "false", "errno", "stdin", "stdout", "stderr",
    "EOF", "SIZE_MAX", "INT_MAX", "INT_MIN", "UINT_MAX",
})
_C_RESERVED = frozenset({
    "if", "else", "for", "while", "do", "switch", "case", "default", "break",
    "continue", "goto", "return", "sizeof", "struct", "union", "enum",
    "typedef", "static", "const", "extern", "register", "volatile", "inline",
    "int", "char", "float", "double", "long", "short", "unsigned", "signed",
    "void", "size_t", "ssize_t", "int8_t", "int16_t", "int32_t", "int64_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t", "bool", "uintptr_t",
    "intptr_t", "ptrdiff_t", "off_t",
})

_BINOP_TO_FINE = {
    "+": "ARITH_ADD", "-": "ARITH_ADD",
    "*": "ARITH_MUL", "/": "ARITH_MUL", "%": "ARITH_MOD",
    "&": "BITWISE_OP", "|": "BITWISE_OP", "^": "BITWISE_OP",
    "<<": "SHIFT_OP", ">>": "SHIFT_OP",
    "==": "COMPARISON_EQ", "!=": "COMPARISON_EQ",
    "<": "COMPARISON_REL", ">": "COMPARISON_REL",
    "<=": "COMPARISON_REL", ">=": "COMPARISON_REL",
    "&&": "LOGICAL_OP", "||": "LOGICAL_OP",
}

_KIND_TO_FINE = {
    "subscript_expression": "ARRAY_INDEX",
    "field_expression": "FIELD_ACCESS",
    "cast_expression": "CAST",
    "if_statement": "BRANCH_IF",
    "conditional_expression": "BRANCH_IF",
    "switch_statement": "BRANCH_SWITCH",
    "case_statement": "BRANCH_SWITCH",
    "for_statement": "LOOP_FOR",
    "while_statement": "LOOP_WHILE",
    "do_statement": "LOOP_WHILE",
    "break_statement": "JUMP_BREAK",
    "continue_statement": "JUMP_BREAK",
    "goto_statement": "JUMP_GOTO",
    "return_statement": "RETURN",
    "assignment_expression": "ASSIGN",
    "init_declarator": "ASSIGN",
    "update_expression": "ARITH_ADD",
}


def _classify_ast_node(node, src: bytes) -> str:
    """phi_type evaluated on an AST node -> fine-grained (|T|=32) label."""
    kind = node.type

    if kind == "call_expression":
        fn = node.child_by_field_name("function")
        name = src[fn.start_byte:fn.end_byte].decode("utf8", "replace") if fn else ""
        name = name.split("->")[-1].split(".")[-1].strip()
        cls = classify_api(name)
        if cls is not None:
            return cls
        return "CALL_SITE"

    if kind in _KIND_TO_FINE:
        return _KIND_TO_FINE[kind]

    if kind == "binary_expression":
        op = node.child_by_field_name("operator")
        text = (src[op.start_byte:op.end_byte].decode("utf8", "replace")
                if op else "")
        return _BINOP_TO_FINE.get(text, "ARITH_ADD")

    if kind == "pointer_expression":
        op = src[node.start_byte:node.start_byte + 1].decode("utf8", "replace")
        return "ADDR_OF" if op == "&" else "PTR_DEREF"

    if kind == "unary_expression":
        op = src[node.start_byte:node.start_byte + 1].decode("utf8", "replace")
        return "LOGICAL_OP" if op == "!" else "ARITH_ADD"

    return "UNKNOWN"


def _project(fine: str, taxonomy_size: int) -> str:
    from data.loaders.real_datasets import PROJECT_32_TO_16, PROJECT_16_TO_8
    t16 = PROJECT_32_TO_16[fine]
    if taxonomy_size == 32:
        return fine
    if taxonomy_size == 16:
        return t16
    return PROJECT_16_TO_8[t16]


def fit_token_vocab(graphs: List[Data], indices: Iterable[int],
                    field: str = "lex_tokens",
                    max_vocab: int = 10000) -> Dict[str, int]:
    """Fit a token vocabulary strictly on the training subset `indices`."""
    cnt = collections.Counter()
    for i in indices:
        toks = getattr(graphs[i], field, None)
        if toks is not None:
            cnt.update(toks)
    vocab = {"<UNK>": 0, "<PAD>": 1}
    for tok, _ in cnt.most_common(max_vocab - 2):
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def apply_token_vocab(graphs: List[Data], vocab: Dict[str, int],
                      field: str = "lex_tokens",
                      attr: str = "x_lex") -> None:
    """Map per-node string tokens to integer ids in `attr` using `vocab`."""
    for d in graphs:
        toks = getattr(d, field, None)
        if toks is not None:
            setattr(d, attr, torch.tensor([vocab.get(t, 0) for t in toks],
                                          dtype=torch.long))


def code_to_ast_graph(code: str, vocab: Optional[Dict[str, int]] = None,
                      max_nodes: int = 200,
                      taxonomy_size: int = 8) -> Optional[Data]:
    """Parse a C/C++ function into a PyG graph; None if unusable."""
    if not TS_AVAILABLE:
        return None
    src = code.encode("utf8", "replace")
    try:
        tree = _PARSER.parse(src)
    except Exception:
        return None
    root = tree.root_node
    if root is None or root.named_child_count == 0:
        return None

    _, morph_map = get_taxonomy(taxonomy_size)

    # Pre-order traversal over named nodes, capped at max_nodes.
    nodes, parent_of = [], []
    stack = [(root, -1)]
    while stack and len(nodes) < max_nodes:
        node, parent_idx = stack.pop()
        idx = len(nodes)
        nodes.append(node)
        parent_of.append(parent_idx)
        named = [c for c in node.children if c.is_named]
        for c in reversed(named):
            stack.append((c, idx))
    if len(nodes) < 3:
        return None

    # Identify callee leaf spans so alpha-renaming distinguishes FUNk vs VARk.
    callee_spans = set()
    for n in nodes:
        if n.type == "call_expression":
            fn = n.child_by_field_name("function")
            if fn is not None:
                callee_spans.add((fn.start_byte, fn.end_byte))
                # Handle member calls like obj->fn(...) where fn is field_identifier
                if fn.type == "field_expression":
                    fld = fn.child_by_field_name("field")
                    if fld is not None:
                        callee_spans.add((fld.start_byte, fld.end_byte))

    var_map: Dict[str, str] = {}
    fun_map: Dict[str, str] = {}
    type_map: Dict[str, str] = {}

    kind_ids, morph_ids = [], []
    lex_tokens, norm_tokens = [], []
    ident_positions: Dict[str, List[int]] = {}

    for i, n in enumerate(nodes):
        kind_ids.append(min(n.kind_id, NUM_AST_KINDS - 1))
        morph_ids.append(morph_map[_project(_classify_ast_node(n, src),
                                            taxonomy_size)])
        text = src[n.start_byte:n.end_byte].decode("utf8", "replace").strip()

        if n.named_child_count == 0:
            if n.type in ("string_literal", "char_literal", "system_lib_string"):
                lex_tok = text if len(text) <= 24 else "<STR>"
                norm_tok = "<STR>"
            elif n.type == "number_literal":
                lex_tok = text[:24]
                norm_tok = text if text in ("0", "1", "-1", "2") else "<NUM>"
            elif n.type == "type_identifier":
                lex_tok = text[:40]
                if text in _C_RESERVED:
                    norm_tok = text
                else:
                    if text not in type_map:
                        type_map[text] = f"TYPE{min(len(type_map) + 1, 32)}"
                    norm_tok = type_map[text]
            elif n.type in ("identifier", "field_identifier", "statement_identifier"):
                lex_tok = text[:40]
                if (text in _C_RESERVED or text in STD_API_NAMES
                        or text in STD_CONSTANTS):
                    norm_tok = text
                elif (n.start_byte, n.end_byte) in callee_spans:
                    if text not in fun_map:
                        fun_map[text] = f"FUN{min(len(fun_map) + 1, 32)}"
                    norm_tok = fun_map[text]
                else:
                    if text not in var_map:
                        var_map[text] = f"VAR{min(len(var_map) + 1, 64)}"
                    norm_tok = var_map[text]
            else:
                lex_tok = text[:30] if text else n.type
                norm_tok = lex_tok
        else:
            if n.type in ("binary_expression", "assignment_expression",
                          "update_expression"):
                op = n.child_by_field_name("operator")
                op_txt = (src[op.start_byte:op.end_byte].decode("utf8", "replace")
                          if op else "+")
                lex_tok = op_txt
                norm_tok = op_txt
            elif n.type in ("pointer_expression", "unary_expression"):
                op_txt = src[n.start_byte:n.start_byte + 1].decode("utf8", "replace")
                lex_tok = op_txt
                norm_tok = op_txt
            elif n.type == "subscript_expression":
                lex_tok = "["
                norm_tok = "["
            elif n.type == "field_expression":
                op = n.child_by_field_name("operator")
                op_txt = (src[op.start_byte:op.end_byte].decode("utf8", "replace")
                          if op else "->")
                lex_tok = op_txt
                norm_tok = op_txt
            elif n.type == "call_expression":
                fn = n.child_by_field_name("function")
                fn_txt = (src[fn.start_byte:fn.end_byte].decode("utf8", "replace").strip()
                          if fn else "(")
                fn_base = fn_txt.split("->")[-1].split(".")[-1].strip()[:40]
                lex_tok = fn_base if fn_base else "("
                if (fn_base in _C_RESERVED or fn_base in STD_API_NAMES
                        or fn_base in STD_CONSTANTS):
                    norm_tok = fn_base
                elif fn_base:
                    if fn_base not in fun_map:
                        fun_map[fn_base] = f"FUN{min(len(fun_map) + 1, 32)}"
                    norm_tok = fun_map[fn_base]
                else:
                    norm_tok = "("
            else:
                # First lexical token of the syntactic construct (e.g. 'if', 'for',
                # 'while', 'return', '{', 'int', 'struct'), never grammar kind name.
                cur = n
                while cur.child_count > 0:
                    cur = cur.children[0]
                head = src[cur.start_byte:cur.end_byte].decode("utf8", "replace").strip()[:30]
                lex_tok = head if head else "{"
                if (lex_tok in _C_RESERVED or lex_tok in STD_API_NAMES
                        or lex_tok in STD_CONSTANTS or not lex_tok[0].isalpha()):
                    norm_tok = lex_tok
                else:
                    norm_tok = "ID"

        lex_tokens.append(lex_tok)
        norm_tokens.append(norm_tok)
        if n.type == "identifier" and text:
            ident_positions.setdefault(text, []).append(i)

    srcs, dsts = [], []
    for i, p in enumerate(parent_of):
        if p >= 0:
            srcs += [p, i]
            dsts += [i, p]
    by_parent: Dict[int, List[int]] = {}
    for i, p in enumerate(parent_of):
        by_parent.setdefault(p, []).append(i)
    for sibs in by_parent.values():
        for a, b in zip(sibs, sibs[1:]):
            srcs.append(a)
            dsts.append(b)
    for positions in ident_positions.values():
        for a, b in zip(positions, positions[1:]):
            srcs.append(a)
            dsts.append(b)

    lex_ids = ([vocab.get(t, 0) for t in lex_tokens]
               if vocab is not None else [0] * len(nodes))
    unknown_id = morph_map["UNKNOWN"]
    data = Data(
        x_lex=torch.tensor(lex_ids, dtype=torch.long),
        x_norm=torch.zeros(len(nodes), dtype=torch.long),
        x_morph=torch.tensor(morph_ids, dtype=torch.long),
        x_kind=torch.tensor(kind_ids, dtype=torch.long),
        edge_index=torch.tensor([srcs, dsts], dtype=torch.long),
        num_nodes=len(nodes),
    )
    data.lex_tokens = lex_tokens
    data.norm_tokens = norm_tokens
    data.morph_known = int((data.x_morph != unknown_id).sum())
    return data
