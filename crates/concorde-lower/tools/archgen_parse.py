"""Parse core_arch's `extern "unadjusted"` declarations for aarch64: (link name, Rust name, params, return type)."""

import os
import re

FILES = [
    "arm_shared/neon/generated.rs",
    "aarch64/neon/generated.rs",
    "aarch64/sve/generated.rs",
    "aarch64/sve2/generated.rs",
    "aarch64/sve/mod.rs",
    "aarch64/mte.rs",
    "aarch64/rand.rs",
    "aarch64/prefetch.rs",
    "arm_shared/hints.rs",
]


def balanced(s, i, open_c, close_c):
    """Index just past the bracket that closes the one at `s[i]`."""
    depth = 0
    while i < len(s):
        c = s[i]
        if c == '"':
            i = s.index('"', i + 1) + 1
            continue
        if c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("unbalanced")


def cfg_true(cond):
    """Evaluates a cfg predicate for aarch64-apple-darwin (only what core_arch uses)."""
    cond = cond.strip()
    m = re.fullmatch(r'(any|all|not)\s*\((.*)\)', cond, re.S)
    if m:
        parts = split_top(m.group(2))
        vals = [cfg_true(p) for p in parts if p.strip()]
        return {"any": any(vals), "all": all(vals), "not": not vals[0]}[m.group(1)]
    m = re.fullmatch(r'(\w+)\s*=\s*"([^"]*)"', cond)
    if m:
        k, v = m.groups()
        if k == "target_arch":
            return v == "aarch64"
        if k == "target_endian":
            return v == "little"
        if k == "target_os":
            return v == "macos"
        if k == "target_feature":
            return True
        return False
    if cond in ("test", "doc"):
        return False
    return False


def split_top(s):
    out, depth, cur = [], 0, ""
    i = 0
    while i < len(s):
        c = s[i]
        if c == '"':
            j = s.index('"', i + 1)
            cur += s[i:j + 1]
            i = j + 1
            continue
        if c in "([<":
            depth += 1
        elif c in ")]>":
            depth -= 1
        if c == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += c
        i += 1
    if cur.strip():
        out.append(cur)
    return out


def link_name(attrs):
    for a in attrs:
        m = re.fullmatch(r'#\[\s*link_name\s*=\s*"([^"]+)"\s*\]', a, re.S)
        if m:
            return m.group(1)
        m = re.fullmatch(r'#\[\s*cfg_attr\s*\((.*)\)\s*\]', a, re.S)
        if m:
            parts = split_top(m.group(1))
            if len(parts) >= 2 and cfg_true(parts[0]):
                for p in parts[1:]:
                    mm = re.fullmatch(r'\s*link_name\s*=\s*"([^"]+)"\s*', p, re.S)
                    if mm:
                        return mm.group(1)
    return None


def decls(src_root):
    out = []
    for f in FILES:
        text = open(os.path.join(src_root, f)).read()
        for m in re.finditer(r'extern\s+"unadjusted"\s*\{', text):
            end = balanced(text, m.end() - 1, "{", "}")
            body = text[m.end():end - 1]
            i = 0
            attrs = []
            while i < len(body):
                if body[i].isspace():
                    i += 1
                    continue
                if body.startswith("//", i):
                    i = body.index("\n", i) + 1
                    continue
                if body[i] == "#":
                    j = balanced(body, i + 1, "[", "]")
                    attrs.append(body[i:j])
                    i = j
                    continue
                mm = re.compile(r'(?:pub(?:\([^)]*\))?\s+)?(?:safe\s+|unsafe\s+)?fn\s+(\w+)\s*\(').match(body, i)
                if not mm:
                    raise ValueError(f"{f}: unexpected {body[i:i + 60]!r}")
                name = mm.group(1)
                pe = balanced(body, mm.end() - 1, "(", ")")
                params = [p.strip() for p in split_top(body[mm.end():pe - 1]) if p.strip()]
                semi = body.index(";", pe)
                rest = body[pe:semi].strip()
                ret = rest[2:].strip() if rest.startswith("->") else "()"
                ln = link_name(attrs)
                if ln and "$" not in ln and "concat!" not in " ".join(attrs):
                    ptys = []
                    for p in params:
                        n, t = p.split(":", 1)
                        ptys.append(t.strip())
                    out.append({"link": ln, "name": name, "params": ptys, "ret": ret, "file": f,
                                "pos": m.end() + i})
                attrs = []
                i = semi + 1
    # `impl_internal_sve_predicate!` (sve/mod.rs) makes these with `concat!` link names.
    for name, elt in (("svbool2_t", 2), ("svbool4_t", 4), ("svbool8_t", 8)):
        for d, ps, r in (("to", [name], "svbool_t"), ("from", ["svbool_t"], name)):
            out.append({"link": f"llvm.aarch64.sve.convert.{d}.svbool.nxv{elt}i1", "name": f"convert_{d}_svbool",
                        "params": ps, "ret": r, "file": "aarch64/sve/mod.rs", "pos": 0})
    return out


if __name__ == "__main__":
    import sys
    root = sys.argv[1]
    ds = decls(root)
    links = {}
    for d in ds:
        links.setdefault(d["link"], set()).add((tuple(d["params"]), d["ret"]))
    print(len(ds), "decls,", len(links), "link names")
    tys = set()
    for d in ds:
        for t in d["params"] + [d["ret"]]:
            tys.add(t)
    print(sorted(tys))


# ---- immediate arguments ----------------------------------------------------------------------------------------

FN_RE = re.compile(r'\bfn\s+(\w+)\s*')


def fn_spans(text):
    """`(name, generics, params, body_lo, body_hi)` of every fn with a body in `text`."""
    out = []
    for m in FN_RE.finditer(text):
        i = m.end()
        gen = ""
        if i < len(text) and text[i] == "<":
            depth, j = 0, i
            while j < len(text):
                if text[j] == "<":
                    depth += 1
                elif text[j] == ">" and text[j - 1] != "-":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            gen = text[i + 1:j]
            i = j + 1
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text) or text[i] != "(":
            continue
        pe = balanced(text, i, "(", ")")
        params = text[i + 1:pe - 1]
        j = pe
        while j < len(text) and text[j] not in "{;":
            j += 1
        if j >= len(text) or text[j] == ";":
            continue
        be = balanced(text, j, "{", "}")
        out.append((m.group(1), gen, params, j, be))
    return out


def const_generics(gen):
    out = []
    for p in split_top(gen):
        m = re.fullmatch(r'\s*const\s+(\w+)\s*:\s*([\w:]+)\s*', p)
        if m:
            out.append((m.group(1), m.group(2)))
    return out


def param_names(params):
    out = []
    for p in split_top(params):
        if ":" in p:
            out.append(re.sub(r'^mut\s+', '', p.split(":", 1)[0].strip()))
    return out


def enum_values(src_root, name):
    text = open(os.path.join(src_root, "aarch64/sve/mod.rs")).read()
    m = re.search(r'pub enum ' + name + r'\s*\{(.*?)\n\}', text, re.S)
    return {k: int(v) for k, v in re.findall(r'(\w+)\s*=\s*(\d+)', m.group(1))}


def py_expr(e, env):
    e = re.sub(r'\bas\s+(i8|i16|i32|i64|u8|u16|u32|u64|usize|isize)\b', '', e)
    e = e.replace("&&", " and ").replace("||", " or ").replace("{", "(").replace("}", ")")
    e = re.sub(r'!(?!=)', ' not ', e)
    e = re.sub(r'(\w+)::(\w+)', r'\2', e)
    return eval(" ".join(e.split()), {}, env)


def assert_conds(body):
    """The static assertions of a fn body as Python-evaluable predicates over its const generics."""
    conds = []
    for m in re.finditer(r'static_assert(_uimm_bits|_simm_bits|_range)?!\s*\(', body):
        e = balanced(body, m.end() - 1, "(", ")")
        inner = body[m.end():e - 1].strip()
        kind = m.group(1)
        if kind == "_uimm_bits":
            x, n = [s.strip() for s in split_top(inner)]
            conds.append(f"0 <= {x} < 2 ** {n}")
        elif kind == "_simm_bits":
            x, n = [s.strip() for s in split_top(inner)]
            conds.append(f"-(2 ** ({n} - 1)) <= {x} < 2 ** ({n} - 1)")
        elif kind == "_range":
            x, r = [s.strip() for s in split_top(inner)]
            lo, hi = r.split("..=")
            conds.append(f"{lo} <= {x} <= {hi}")
        else:
            conds.append(split_top(inner)[0])
    return conds


# (link name, parameter) -> (lane expression, lane type, lanes, vector type) of a constant splat vector immediate.
VEC_IMMS = {}


def imm_literal(link, k, v):
    """The wrapper's argument for immediate `k` of `link` with value `v`."""
    if (link, k) in VEC_IMMS:
        _, el, n, vt = VEC_IMMS[(link, k)]
        return f"const {{ core::mem::transmute::<[{el}; {n}], {vt}>([({v}) as {el}; {n}]) }}"
    return str(v)


def imm_info(src_root, d, files_text, consts):
    """For declaration `d`: indices of its immediate parameters and every tuple of values they take, from its callers'
    const generics and static assertions; `None` when it has none."""
    text = files_text[d["file"]]
    spans = fn_spans(text)
    pos = d["pos"]
    inner = [s for s in spans if s[3] < pos < s[4]]
    callers = [min(inner, key=lambda s: s[4] - s[3])] if inner else [s for s in spans if s[0] != d["name"]]
    imm_idx, tuples = None, set()
    for (fname, gen, params, lo, hi) in callers:
        body = text[lo:hi]
        rt = set(param_names(params))
        cg = const_generics(gen)
        for cm in re.finditer(r'\b' + re.escape(d["name"]) + r'\s*\(', body):
            if re.search(r'\bfn\s*$', body[:cm.start()]):
                continue
            ce = balanced(body, cm.end() - 1, "(", ")")
            args = split_top(body[cm.end():ce - 1])
            idx = []
            for k, a in enumerate(args):
                ids = set(re.findall(r'\b[A-Za-z_]\w*\b', a))
                if ids & rt or k >= len(d["params"]):
                    continue
                if d["params"][k] in ("i32", "i64", "u32", "u64", "svpattern", "svprfop"):
                    idx.append(k)
                elif re.fullmatch(r'\w+x\d+_t', d["params"][k]) and a.strip().startswith("const"):
                    # A constant splat vector (`const { int16x8_t([N as i16; 8]) }`, `sqshlu`): its lane value is
                    # the immediate, and the wrapper builds the same vector from it.
                    m = re.search(r'\[\s*(.*?)\s*(?:;\s*\d+\s*)?\]', a)
                    vt = re.fullmatch(r'(u?int|float|poly)(\d+)x(\d+)_t', d["params"][k])
                    if m and vt:
                        el = {"int": "i", "uint": "u", "poly": "u", "float": "f"}[vt.group(1)] + vt.group(2)
                        VEC_IMMS[(d["link"], k)] = (m.group(1), el, int(vt.group(3)), d["params"][k])
                        idx.append(k)
            if not idx:
                continue
            imm_idx = idx
            conds = assert_conds(body)
            names = [n for n, _ in cg]
            doms = []
            for n, t in cg:
                if t in ("svpattern", "svprfop"):
                    doms.append(sorted(enum_values(src_root, t).values()))
                else:
                    doms.append(range(-64, 257))
            import itertools
            env0 = dict(consts)
            for t in ("svpattern", "svprfop"):
                env0.update(enum_values(src_root, t))
            used = [n for n in names if any(re.search(r'\b' + n + r'\b', args[k]) for k in idx)]
            for combo in itertools.product(*[doms[names.index(n)] for n in used]):
                env = dict(env0, **dict(zip(used, combo)))
                ok = True
                for c in conds:
                    cn = set(re.findall(r'\b[A-Z_][A-Z0-9_]*\b', c)) & set(names)
                    if cn <= set(used):
                        try:
                            if not py_expr(c, env):
                                ok = False
                                break
                        except Exception:
                            pass
                if ok:
                    tuples.add(tuple(py_expr(VEC_IMMS[(d["link"], k)][0] if (d["link"], k) in VEC_IMMS else args[k], env)
                                     for k in idx))
    if imm_idx is None:
        return None
    return imm_idx, sorted(tuples)
