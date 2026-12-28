"""Turns Blood into code for a browser's graphics card.

    wgsl.py IR_DIR KERNELS.blood OUT.json

The same idea as `ptx.py`, but LLVM cannot write WGSL, so the last step happens here: LLVM inlines and
optimises each kernel down to one function of plain arithmetic, loads and stores, and this turns that
into WGSL. The jumps become `if`, `loop` and `switch` again by walking the dominator tree, as in
Ramsey, "Beyond Relooper" (2022).

WGSL has no 64-bit integers. Blood's `u64` indices become `u32`, which is safe while buffers hold fewer
than 2^32 words. Anything that needs the upper half for real is refused, except the one thing LLVM
likes to do with it: move two 32-bit fields as one. Blood's bounds checks come along: a failed one stops
the kernel and leaves its number in `trap`.
"""
import json, pathlib, re, struct, subprocess, sys

ID = r'%(?:"[^"]*"|[\w.$-]+)'


# ── Ask LLVM for one flat function per kernel ───────────────────────────────────────────────────

def flatten(src, source, tmp):
    def sh(*a): subprocess.run([str(x) for x in a], check=True)
    kernels = re.findall(r'^@export\("(\w+)"\)', source.read_text(), flags=re.M)
    shards = [p for p in sorted(src.glob('*.ll')) if not re.search(r'-(rt|entry)\.ll$', p.name)]
    sh('llvm-link', '-S', *shards, '-o', tmp/'linked.ll')
    sh('opt', '-S', '-passes=internalize,globaldce', '-internalize-public-api-list=' + ','.join(kernels),
       tmp/'linked.ll', '-o', tmp/'kept.ll')
    t = (tmp/'kept.ll').read_text()
    # The NVIDIA target stands in for "a card": no vectors, and calls worth inlining.
    t = re.sub(r'^target datalayout.*$', 'target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"', t, flags=re.M)
    t = re.sub(r'^target triple.*$', 'target triple = "nvptx64-nvidia-cuda"', t, flags=re.M)
    t = re.sub(r' "[\w-]+"="[^"]*"', '', t)
    t = re.sub(r', comdat(\([^)]*\))?', '', t); t = re.sub(r'^\$.*comdat.*$', '', t, flags=re.M)
    t = re.sub(r', section "[^"]*"', '', t)
    t = re.sub(r'^(@__blood_\w+) = external .*?global (.+?), align.*$', r'\1 = internal constant \2 zeroinitializer', t, flags=re.M)
    t = re.sub(r'call (?:align \d+ )?(?:nonnull )?ptr @llvm\.threadlocal\.address\.p0\(ptr (?:nonnull )?(?:align \d+ )?(@\w+)\)', r'getelementptr i8, ptr \1, i64 0', t)
    t = t.replace('tail getelementptr', 'getelementptr')
    t = re.sub(r'\b(store|load) volatile', r'\1', t)
    traps = re.findall(r'^declare .*void @(__blood_trap_\w+)\((.*?)\) ?#?', t, flags=re.M)
    t = re.sub(r'^declare .*@(__blood_|bf_|llvm\.threadlocal).*$', '', t, flags=re.M)
    t = re.sub(r'^(attributes #\d+ = \{[^}]*?)\bnoinline\b', r'\1', t, flags=re.M)

    glue, sigs = '', {}
    for k in kernels:
        m = re.search(r'^define (?:\w+ )*void @%s\((.*?)\)(?: \w+)*(?: #\d+)? \{(.*?)^\}' % k, t, flags=re.M | re.S)
        assert m, k
        params = [(p.split()[0], p.split()[-1]) for p in split(m[1])]
        # An exported function first checks that its slices are real and apart. WebGPU has already
        # promised that, so give each one an address far from the others and let the checks fold away.
        body = m[2]
        for i, (ty, name) in enumerate(params):
            if ty == 'ptr':
                body = re.sub(r'ptrtoint ptr %s to i64' % re.escape(name), 'add i64 0, %d' % ((i + 1) << 44), body)
                body = re.sub(r'icmp eq ptr %s, null' % re.escape(name), 'icmp eq i32 0, 1', body)
        body = re.sub(r'(%djl\d+_\d+ = )icmp ult ptr .*', r'\1icmp eq i32 0, 1', body)
        t = t.replace(m[2], body, 1)
        t = re.sub(r'^define (?:\w+ )*void @%s\(' % k, 'define internal void @%s(' % k, t, flags=re.M)
        outer, call, pre = [], [], ''
        for i, (ty, name) in enumerate(params):
            if ty == 'ptr': outer.append(f'ptr nonnull align 8 %b{i}'); call.append(f'ptr %b{i}')
            else:
                assert ty == 'i64', (k, ty)
                outer.append(f'i32 %b{i}'); call.append(f'i64 %w{i}'); pre += f'  %w{i} = zext i32 %b{i} to i64\n'
        glue += f'define void @web_{k}({", ".join(outer)}) {{\n{pre}  call void @{k}({", ".join(call)}) alwaysinline\n  ret void }}\n'
        sigs[k] = [ty for ty, _ in params]
    glue += '''
declare void @trap(i32) cold noreturn nounwind
declare i32 @index() nounwind willreturn memory(none)
declare i32 @atomic_add(ptr, i32, i32) nounwind willreturn memory(argmem: readwrite)
define internal i64 @bf_index() alwaysinline { %i = call i32 @index()
  %z = zext i32 %i to i64
  ret i64 %z }
define internal i32 @bf_add(ptr %p, i64 %len, i64 %at, i32 %by) alwaysinline { %ok = icmp ult i64 %at, %len
  br i1 %ok, label %go, label %bad
bad: call void @trap(i32 99)
  unreachable
go: %a = trunc i64 %at to i32
  %r = call i32 @atomic_add(ptr %p, i32 %a, i32 %by)
  ret i32 %r }
define internal void @__blood_export_enter(ptr %a, ptr %b, i64 %c) alwaysinline { ret void }
define internal void @__blood_export_leave(ptr %a) alwaysinline { ret void }
define internal void @__blood_arena_restore(i64 %a) alwaysinline { ret void }
define internal void @__blood_arena_foreign_exit() alwaysinline { ret void }
'''
    for n, (name, args) in enumerate(traps, 1):
        glue += f'define internal void @{name}({args}) alwaysinline noreturn {{ call void @trap(i32 {n})\n  unreachable }}\n'
    names = {n: name[13:] for n, (name, _) in enumerate(traps, 1)} | {99: 'atomic_bounds'}
    (tmp/'web.ll').write_text(t + glue)
    sh('opt', '-S', '-inline-threshold=100000', '-unroll-threshold=60', '-vectorize-loops=false', '-vectorize-slp=false',
       '-internalize-public-api-list=' + ','.join('web_' + k for k in kernels),
       '-passes=internalize,globaldce,default<O3>,globaldce,function(lower-switch,fix-irreducible,loop-simplify,lcssa,instnamer)',
       tmp/'web.ll', '-o', tmp/'flat.ll')
    return kernels, sigs, names, (tmp/'flat.ll').read_text()


def split(s):
    """Splits at the commas that are not inside brackets or quotes."""
    out, depth, quoted, cur = [], 0, False, ''
    for c in s:
        if c == '"': quoted = not quoted
        if not quoted:
            if c in '([{<': depth += 1
            if c in ')]}>': depth -= 1
            if c == ',' and depth == 0: out.append(cur.strip()); cur = ''; continue
        cur += c
    if cur.strip(): out.append(cur.strip())
    return out


# ── Read a function ─────────────────────────────────────────────────────────────────────────────

class NoWay(Exception): pass


class Block:
    def __init__(b, name): b.name, b.phis, b.code, b.term = name, [], [], None


def parse(text, name):
    m = re.search(r'^define [^\n]*@%s\(([^\n]*)\{\n(.*?)^\}' % name, text, flags=re.M | re.S)
    params = re.findall(r'%b\d+', m[1])
    blocks, cur = [], None
    for line in m[2].split('\n'):
        line = re.sub(r'(, ![\w.]+ !\d+)+$', '', re.sub(r'\s+; preds = .*$', '', line)).strip()
        if not line or line.startswith((';', '#dbg')) or re.search(r'@llvm\.(assume|experimental\.noalias|lifetime)', line): continue
        lab = re.match(r'^("[^"]*"|[\w.$-]+):$', line)
        if lab or cur is None:
            cur = Block('%' + lab[1] if lab else '%entry'); blocks.append(cur)
            if lab: continue
        if re.match(r'(br|ret|unreachable|switch)\b', line): cur.term = line
        elif ' = phi ' in line: cur.phis.append(line)
        else: cur.code.append(line)
    return params, blocks


# ── Write it as WGSL ────────────────────────────────────────────────────────────────────────────

def flt(tok):
    tok = tok.strip()
    if tok.startswith('f0x'): v = struct.unpack('>f', bytes.fromhex(tok[3:].zfill(8)))[0]
    elif tok.startswith('0x'): v = struct.unpack('>d', bytes.fromhex(tok[2:].zfill(16)))[0]
    else: v = float(tok)
    v = struct.unpack('f', struct.pack('f', v))[0]
    assert v == v and abs(v) != float('inf'), tok
    s = '%.9g' % v
    return f'({s}f)' if v < 0 or s[0] == '-' else s + 'f'


TYPES = {'i1': 'bool', 'i8': 'u32', 'i32': 'u32', 'i64': 'u32', 'float': 'f32'}


class Writer:
    def __init__(w, kernel, kinds, text):
        w.kernel, w.kinds = kernel, kinds
        w.params, w.blocks = parse(text, 'web_' + kernel)
        w.by = {b.name: b for b in w.blocks}
        w.defs, w.ids, w.ptr, w.phi_ty = {}, {}, {}, {}
        w.high, w.high_phis = {}, {}
        w.tables = dict(re.findall(r'^(@[\w.]+) = .*?constant (\[\d+ x \w+\] \[.*?\]), align', text, flags=re.M))
        w.used_tables, w.atomic, w.written = {}, set(), set()
        w.count, w.need = 0, set()
        for i, p in enumerate(w.params):
            if kinds[i] == 'ptr': w.ptr[p] = (i, [], 0)
            else: w.ids[p] = f'a{i}'
        for b in w.blocks:
            for line in b.phis + b.code:
                if ' = ' in line:
                    n, rhs = line.split(' = ', 1); w.defs[n] = rhs
                m = re.search(r'@atomic_add\(ptr (?:\w+ )*(%s)' % ID, line)
                if m: w.atomic.add(m[1])
        w.graph()

    # Names and values

    def name(w, v):
        if v not in w.ids: w.ids[v] = f'v{len(w.ids)}'
        return w.ids[v]

    def val(w, ty, v, wraps=False):
        v = v.strip()
        if v.startswith('%'): return w.name(v)
        if ty == 'float': return '0f' if v in ('undef', 'poison', 'zeroinitializer') else flt(v)
        if ty == 'i1': return 'true' if v == 'true' else 'false'
        n = 0 if v in ('undef', 'poison') else int(v)
        assert wraps or -2**31 <= n < 2**32, f'{w.kernel}: {v} does not fit in 32 bits'
        return f'{n & 0xFFFFFFFF}u'

    def upper(w, v):
        """The upper half of an `i64`, for when two 32-bit fields travel as one."""
        v = v.strip()
        if not v.startswith('%'): return f'{(int(v) >> 32) & 0xFFFFFFFF}u'
        if v in w.high: return w.high[v]
        if v not in w.defs: return '0u'
        r = w.defs[v]
        m = re.match(r'(zext|or|shl|load|phi|select)\b(.*)', r)
        assert m, f'{w.kernel}: needs the upper half of {v} = {r}'
        if m[1] == 'zext': return '0u'
        if m[1] == 'or':
            a, b = split(re.sub(r'^( disjoint)? i64 ', '', m[2])); return f'({w.upper(a)} | {w.upper(b)})'
        if m[1] == 'shl':
            a, b = split(re.sub(r'^( nuw| nsw)* i64 ', '', m[2])); assert b == '32', r
            return w.val('i64', a)
        if m[1] == 'select':
            c, a, b = split(m[2]); return f'select({w.upper(b.split()[-1])}, {w.upper(a.split()[-1])}, {w.val("i1", c.split()[-1])})'
        if m[1] == 'load': return w.high.setdefault(v, w.name(v) + 'h')
        w.high[v] = w.name(v) + 'h'; w.high_phis[v] = True
        return w.high[v]

    # Memory: a pointer is a buffer, a sum of terms and a constant, all counted in words

    def pointer(w, tok):
        tok = tok.split()[-1]
        if tok in w.ptr: return w.ptr[tok]
        if tok.startswith('@'): return (tok, [], 0)
        raise AssertionError(f'{w.kernel}: unknown pointer {tok} = {w.defs.get(tok)}')

    def gep(w, name, rhs):
        rhs = re.sub(r'^getelementptr (inbounds |nuw |nusw |inrange\([^)]*\) )*', '', rhs)
        ty, base, *idx = split(rhs)
        buf, terms, off = w.pointer(base); terms = list(terms)
        sizes = {'i8': 1, 'i32': 4, 'float': 4, 'i64': 8}
        m = re.match(r'\[(\d+) x (.+)\]$', ty)
        size = sizes[ty] if ty in sizes else int(m[1]) * sizes[m[2]]
        assert len(idx) == 1, rhs
        ity, i = idx[0].split()
        if i.startswith('%'):
            e = w.val(ity, i)
            # Offsets in bytes are multiples of four, and may be negative.
            if size == 1: e = f'bitcast<u32>(bitcast<i32>({e}) >> 2u)'
            else: assert size % 4 == 0, rhs
            terms.append(e if size in (1, 4) else f'{e} * {size // 4}u')
        else:
            assert int(i) * size % 4 == 0, rhs
            off += int(i) * size // 4
        w.ptr[name] = (buf, terms, off)

    def place(w, tok, extra=0):
        buf, terms, off = w.pointer(tok); off += extra
        if buf == w.uniform():
            assert not terms, f'{w.kernel}: parameters are read one at a time'
            return buf, f'p[{off >> 2}u].{"xyzw"[off & 3]}'
        i = ' + '.join(terms + ([f'{off & 0xFFFFFFFF}u'] if off or not terms else []))
        if isinstance(buf, str):
            n = w.used_tables.setdefault(buf, f't{len(w.used_tables)}'); return buf, f'{n}[{i}]'
        return buf, f'b{buf}[{i}]'

    def uniform(w):
        """`Params` is the one pointer that has no length after it."""
        for i, k in enumerate(w.kinds):
            if k == 'ptr' and (i + 1 == len(w.kinds) or w.kinds[i + 1] == 'ptr' or w.lone(i)): return i
        return -1

    def lone(w, i): return LONE[w.kernel] == i

    def load(w, tok, ty, extra=0):
        buf, at = w.place(tok, extra)
        if isinstance(buf, str): return at if ty == 'float' else f'bitcast<u32>({at})'
        if buf != w.uniform() and any(w.ptr[a][0] == buf for a in w.atomic): at = f'atomicLoad(&{at})'
        return f'bitcast<f32>({at})' if ty == 'float' else at

    def store(w, tok, ty, v, extra=0):
        buf, at = w.place(tok, extra); w.written.add(buf)
        v = f'bitcast<u32>({v})' if ty == 'float' else v
        if any(w.ptr[a][0] == buf for a in w.atomic): w.put(f'atomicStore(&{at}, {v});')
        else: w.put(f'{at} = {v};')

    # Instructions

    def put(w, s): w.out.append('  ' * w.depth + s)

    def instr(w, line):
        if line.startswith('store '):
            v, p = split(line[6:])[:2]; ty, x = v.split(None, 1)
            if ty == 'i64':
                w.store(p, 'i32', w.val('i64', x)); w.store(p, 'i32', w.upper(x), 1)
            else:
                assert ty in ('i32', 'float'), line
                w.store(p, ty, w.val(ty, x))
            return
        if ' = ' not in line:
            m = re.search(r'@trap\(i32 (?:noundef )?(\d+)', line); assert m, line
            return w.put(f'trap = {m[1]}u;')
        n, r = line.split(' = ', 1)
        op = r.split()[0]
        if op == 'getelementptr': return w.gep(n, r)
        e = w.expr(n, r, op)
        if e is not None: w.put(f'let {w.name(n)} = {e};')

    def expr(w, n, r, op):
        flags = r'(?:nuw |nsw |nneg |exact |disjoint |samesign |nnan |ninf |nsz |arcp |contract |afn |reassoc |fast )*'
        if op == 'load':
            ty, p = split(r[5:])[:2]
            if ty == 'i64':
                if w.upper_wanted(n): w.high[n] = w.name(n) + 'h'; w.put(f'let {w.high[n]} = {w.load(p, "i32", 1)};')
                return w.load(p, 'i32')
            assert ty in ('i32', 'float'), r
            return w.load(p, ty)
        m = re.match(r'(add|sub|mul|and|or|xor|shl|lshr|udiv|urem|fadd|fsub|fmul|fdiv) %s(\w+) (.*)' % flags, r)
        if m:
            o, ty, (a, b) = m[1], m[2], split(m[3])
            if o == 'lshr' and ty == 'i64' and b == '32': return w.upper(a)
            if o in ('shl', 'lshr') and ty == 'i64' and not b.startswith('%') and int(b) >= 32: return '0u'
            if o == 'shl' or o == 'lshr': assert not b.startswith('%'), r
            wraps = o in ('add', 'sub', 'mul', 'and', 'or', 'xor')  # the lower half never needs the upper
            x, y = w.val(ty, a, wraps), w.val(ty, b, wraps)
            if ty == 'i1':
                if o == 'xor': return f'!{x}' if y == 'true' else f'({x} != {y})'
                return f'({x} {dict([("and", "&"), ("or", "|")])[o]} {y})'
            sign = dict(add='+', sub='-', mul='*', xor='^', shl='<<', lshr='>>', udiv='/', urem='%',
                        fadd='+', fsub='-', fmul='*', fdiv='/', **{'and': '&', 'or': '|'})[o]
            return f'{x} {sign} {y}'
        m = re.match(r'fneg %sfloat (.*)' % flags, r)
        if m: return f'-{w.val("float", m[1])}'
        m = re.match(r'icmp %s(\w+) (\w+) (.*)' % flags, r)
        if m:
            o, ty, (a, b) = m[1], m[2], split(m[3])
            assert ty in ('i1', 'i32', 'i64'), r
            x, y = w.val(ty, a), w.val(ty, b)
            if o[0] == 's': x, y = f'bitcast<i32>({x})', f'bitcast<i32>({y})'
            return f'{x} {dict(eq="==", ne="!=", lt="<", le="<=", gt=">", ge=">=")[o if o in ("eq", "ne") else o[1:]]} {y}'
        m = re.match(r'fcmp %s(\w+) float (.*)' % flags, r)
        if m:
            o, (a, b) = m[1], split(m[2]); x, y = w.val('float', a), w.val('float', b)
            sign = dict(eq='==', ne='!=', lt='<', le='<=', gt='>', ge='>=')
            inverse = dict(eq='!=', ne='==', lt='>=', le='>', gt='<=', ge='<')
            if o == 'une': return f'{x} != {y}'
            assert o not in ('ord', 'uno', 'one'), r
            # "Unordered or less" is "not (greater or equal)", which is how NaN stays on the right side.
            return f'{x} {sign[o[1:]]} {y}' if o[0] == 'o' else f'!({x} {inverse[o[1:]]} {y})'
        m = re.match(r'select %s(.*)' % flags, r)
        if m:
            c, a, b = split(m[1]); ty, x = a.split(None, 1); y = b.split(None, 1)[1]
            assert ty in TYPES, r
            return f'select({w.val(ty, y)}, {w.val(ty, x)}, {w.val("i1", c.split()[-1])})'
        m = re.match(r'(zext|sext|trunc|uitofp|sitofp|bitcast|fptoui) %s(\w+) (.*) to (\w+)' % flags, r)
        if m:
            o, a, x, b = m.groups(); x = w.val(a, x)
            if o in ('zext', 'trunc') and a != 'i1' and b != 'i1': return x if b != 'i8' else f'({x} & 255u)'
            if o == 'trunc': return f'({x} & 1u) != 0u'
            if o == 'zext': return f'select(0u, 1u, {x})'
            if o == 'sext' and a == 'i1': return f'select(0u, 0xffffffffu, {x})'
            if o == 'sext' and a == 'i32': return x
            if o == 'uitofp': return f'select(0f, 1f, {x})' if a == 'i1' else f'f32({x})'
            if o == 'sitofp': return f'f32(bitcast<i32>({x}))'
            if o == 'bitcast': return f'bitcast<{TYPES[b]}>({x})'
        m = re.match(r'freeze (\w+) (.*)', r)
        if m: return w.val(m[1], m[2])
        m = re.match(r'(?:tail |musttail |notail )?call %s(.*?)@([\w.]+)\((.*)\)[^)]*$' % flags, r)
        if m:
            f, args = m[2], [(a.split()[0], a.split()[-1]) for a in split(m[3])]
            if f == 'index': return 'gid.x'
            if f == 'atomic_add':
                buf, at = w.place(args[0][1]); w.written.add(buf)
                assert at.endswith('[0u]'), at
                return f'atomicAdd(&{at[:-3]}{w.val("i32", args[1][1])}], {w.val("i32", args[2][1])})'
            x = [w.val(*a) for a in args if a[0] in TYPES]
            base = f.split('.')[1]
            simple = dict(sqrt='sqrt', fabs='abs', floor='floor', ceil='ceil', trunc='trunc', umin='min', umax='max', minnum='min',
                          maxnum='max', minimumnum='min', maximumnum='max')
            if base in simple: return f'{simple[base]}({", ".join(x)})'
            if base in ('smin', 'smax'): return f'bitcast<u32>({base[1:]}(bitcast<i32>({x[0]}), bitcast<i32>({x[1]})))'
            if base in ('fmuladd', 'fma'): return f'{x[0]} * {x[1]} + {x[2]}'
            if base == 'fptoui': return f'u32({x[0]})'  # WGSL saturates too
            if base == 'usub': return f'select(0u, {x[0]} - {x[1]}, {x[0]} > {x[1]})'
            if base == 'fshl' and args[0][1] == args[1][1]: return f'({x[0]} << {x[2]}) | ({x[0]} >> (32u - {x[2]}))'
        raise AssertionError(f'{w.kernel}: no WGSL for {n} = {r}')

    def upper_wanted(w, n):
        """Whether some `i64` built from this load is stored, or shifted down, whole."""
        todo, seen = [n], set()
        while todo:
            v = todo.pop()
            if v in seen: continue
            seen.add(v)
            for b in w.blocks:
                for l in b.phis + b.code:
                    if not re.search(re.escape(v) + r'(?![\w.$-])', l.split(' = ', 1)[-1]): continue
                    if l.startswith('store i64') or re.search(r'= lshr .*i64 .*, 32$', l): return True
                    if re.search(r' = (phi|select|or) ', l): todo.append(l.split(' = ')[0])
        return False

    # Shape: blocks, loops and who dominates whom

    def succ(w, b):
        return re.findall(r'label (%s)' % ID, w.by[b].term)

    def graph(w):
        entry, order, seen = w.blocks[0].name, [], set()
        def walk(b):
            stack = [(b, iter(w.succ(b)))]; seen.add(b)
            while stack:
                n, it = stack[-1]
                for s in it:
                    if s not in seen: seen.add(s); stack.append((s, iter(w.succ(s)))); break
                else: order.append(n); stack.pop()
        walk(entry); order.reverse()
        w.rpo = {b: i for i, b in enumerate(order)}
        w.preds = {b: [] for b in order}
        for b in order:
            for s in w.succ(b): w.preds[s].append(b)
        idom = {entry: entry}
        changed = True
        while changed:
            changed = False
            for b in order[1:]:
                new = None
                for p in w.preds[b]:
                    if p not in idom: continue
                    if new is None: new = p; continue
                    a = p
                    while a != new:
                        while w.rpo[a] > w.rpo[new]: a = idom[a]
                        while w.rpo[new] > w.rpo[a]: new = idom[new]
                if idom.get(b) != new: idom[b] = new; changed = True
        w.idom = idom
        def dom(a, b):
            while w.rpo[b] > w.rpo[a]: b = idom[b]
            return a == b
        w.loops = {}
        for b in order:
            for s in w.succ(b):
                if w.rpo[s] <= w.rpo[b]:
                    assert dom(s, b), f'{w.kernel}: a loop with two ways in'
                    body, todo = w.loops.setdefault(s, {s}), [b]
                    while todo:
                        x = todo.pop()
                        if x not in body: body.add(x); todo += w.preds[x]
        # A block that a loop leaves for belongs after the loop, not inside it.
        # `placed` blocks are written once, after whatever leads to them. The rest have one way in and go
        # right where they are jumped to.
        w.inside, w.after, w.placed = {b: [] for b in order}, {b: [] for b in order}, set()
        for b in order[1:]:
            if w.leaf(b): continue
            home = idom[b]
            around = sorted((h for h, body in w.loops.items() if home in body and b not in body), key=lambda h: len(w.loops[h]))
            if around: w.after[around[-1]].append(b); w.placed.add(b)
            elif sum(w.rpo[p] < w.rpo[b] for p in w.preds[b]) > 1: w.inside[home].append(b); w.placed.add(b)

    def leaf(w, b):
        """Ends the kernel at once, so it can be copied to wherever it is jumped to."""
        return b != w.blocks[0].name and w.by[b].term.split()[0] in ('ret', 'unreachable') and len(w.by[b].code) <= 1 and not w.by[b].phis \
            and not any(l.startswith('store') for l in w.by[b].code)

    # Statements. `follow` is where control goes by simply carrying on; `stack` is what `break` leaves.

    def edge(w, frm, to, follow, stack):
        moves = []
        for l in w.by[to].phis:
            n, r = l.split(' = ', 1)
            m = re.match(r'phi (?:nnan |ninf |nsz |arcp |contract |afn |reassoc |fast )*(\w+) (.*)', r); ty = m[1]
            assert ty in TYPES, f'{w.kernel}: {l}'
            v = next(v for v, b in (split(p.strip()[1:-1]) for p in split(m[2])) if b == frm)
            if v in ('undef', 'poison'): continue
            moves.append((w.name(n), TYPES[ty], w.val(ty, v)))
            if n in w.high_phis: moves.append((w.high[n], 'u32', w.upper(v)))
        moves = [m for m in moves if m[0] != m[2]]
        targets = {m[0] for m in moves}
        if any(m[2] in targets for m in moves):  # all at once, as phis are
            for i, m in enumerate(moves): w.put(f'let {m[0]}_{w.fresh()} = {m[2]};'); moves[i] = (m[0], m[1], w.out[-1].split()[1])
        for m in moves: w.put(f'{m[0]} = {m[2]};')
        w.jump(to, follow, stack)

    def fresh(w): w.count += 1; return w.count

    def jump(w, to, follow, stack):
        if w.leaf(to):
            for l in w.by[to].code: w.instr(l)
            return w.put('return;')
        if to == follow: return
        # `continue` reaches through a `switch`; `break` leaves only the innermost thing.
        in_loop = False
        for i, (kind, after, header) in enumerate(reversed(stack)):
            if header == to and not in_loop: return w.put('continue;')
            if after == to and i == 0: return w.put('break;')
            if to in (after, header):
                w.pending.add(to)
                w.put(f'esc = {w.escapes.setdefault(to, len(w.escapes) + 1)}u;')
                return w.put('break;')
            in_loop |= kind == 'loop'
        if to in w.placed: raise NoWay(to)
        w.block(to, follow, stack)

    def scope(w, kind, after, header, stack, inner):
        """Writes a `loop` or `switch`, then sends on whoever was only passing through."""
        outer, w.pending = w.pending, set()
        w.put('loop {' if kind == 'loop' else 'switch 0u { default: {'); w.depth += 1
        inner(stack + [(kind, after, header)])
        w.depth -= 1; w.put('}' if kind == 'loop' else '} }')
        through, w.pending = sorted(w.pending, key=w.rpo.get), outer
        for to in through:
            w.put(f'if esc == {w.escapes[to]}u {{'); w.depth += 1
            w.put('esc = 0u;'); w.jump(to, None, stack)
            w.depth -= 1; w.put('}')

    def chain(w, first, rest, follow, stack):
        """`first`, then each of `rest`. One that is jumped to from afar needs something to break out of."""
        if not rest: return first(follow, stack)
        last, before = rest[-1], rest[:-1]
        if last in w.need: w.scope('switch', last, None, stack, lambda s: w.chain(first, before, last, s))
        else: w.chain(first, before, last, stack)
        w.block(last, follow, stack)

    def block(w, b, follow, stack):
        B = w.by[b]
        def leave(follow, stack):
            t = B.term
            if t.startswith(('ret', 'unreachable')): return w.put('return;')
            to = w.succ(b)
            if len(to) == 1: return w.edge(b, to[0], follow, stack)
            c = w.val('i1', re.match(r'br i1 (\S+|%"[^"]*"),', t)[1])
            # An end to the kernel goes first, so that the rest need not be nested.
            if w.leaf(to[1]) and not w.leaf(to[0]): c, to = f'!{c}', to[::-1]
            if w.leaf(to[0]):
                w.put(f'if {c} {{'); w.depth += 1; w.edge(b, to[0], None, stack); w.depth -= 1; w.put('}')
                return w.edge(b, to[1], follow, stack)
            w.put(f'if {c} {{'); w.depth += 1; w.edge(b, to[0], follow, stack); w.depth -= 1
            w.put('} else {'); w.depth += 1; w.edge(b, to[1], follow, stack); w.depth -= 1; w.put('}')
        # Both lists are already in the order control reaches them.
        def body(follow, stack):
            for l in B.code: w.instr(l)
            w.chain(leave, w.inside[b], follow, stack)
        if b not in w.loops: return body(follow, stack)
        loop = lambda follow, stack: w.scope('loop', follow, b, stack, lambda s: body(b, s))
        w.chain(loop, w.after[b], follow, stack)

    def write(w):
        while True:
            w.out, w.depth, w.escapes, w.pending, w.written = [], 1, {}, set(), set()
            try: w.block(w.blocks[0].name, None, []); break
            except NoWay as e: assert e.args[0] not in w.need, f'{w.kernel}: no way to {e}'; w.need.add(e.args[0])
        head = []
        for b in w.blocks:
            for l in b.phis:
                n, r = l.split(' = ', 1); ty = re.match(r'phi (?:nnan |ninf |nsz |arcp |contract |afn |reassoc |fast )*(\w+)', r)[1]
                head.append(f'  var {w.name(n)}: {TYPES[ty]};')
                if n in w.high_phis: head.append(f'  var {w.high[n]}: u32;')
        if any('esc = ' in l for l in w.out): head.append('  var esc = 0u;')
        binds = []
        uni = w.uniform()
        for i, k in enumerate(w.kinds):
            if k != 'ptr' or i == uni: continue
            atom = any(w.ptr[a][0] == i for a in w.atomic)
            mode = 'read_write' if atom or i in w.written else 'read'
            binds.append(dict(arg=i, write=mode == 'read_write', type=f'array<{"atomic<u32>" if atom else "u32"}>'))
        code = [f'@group(0) @binding({n}) var<storage, {"read_write" if b["write"] else "read"}> b{b["arg"]}: {b["type"]};' for n, b in enumerate(binds)]
        n = len(binds)
        code.append(f'@group(0) @binding({n}) var<storage, read_write> trap: u32;')
        code.append(f'@group(0) @binding({n + 1}) var<uniform> args: array<vec4u, 4>;')
        if uni >= 0: code.append(f'@group(0) @binding({n + 2}) var<uniform> p: array<vec4u, 4>;')
        for t, nm in w.used_tables.items():
            m = re.match(r'\[(\d+) x (\w+)\] \[(.*)\]', w.tables[t]); assert m[2] == 'float'
            code.append(f'var<private> {nm} = array<f32, {m[1]}>({", ".join(flt(x.split()[-1]) for x in split(m[3]))});')
        code.append('@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid: vec3u) {')
        scalars = [i for i, k in enumerate(w.kinds) if k != 'ptr']
        assert len(scalars) <= 16
        code += [f'  let a{i} = args[{j >> 2}].{"xyzw"[j & 3]};' for j, i in enumerate(scalars)]
        text = '\n'.join(code + head + w.out + ['}', ''])
        return dict(code=text, buffers=[[b['arg'], b['write']] for b in binds], scalars=scalars, params=uni)


def lone_pointer(source, kernel):
    """Which flattened argument is `p: Params`, or -1."""
    sig = re.search(r'@export\("%s"\).*?pub fn \w+\((.*?)\)\s*needs' % kernel, source, flags=re.S)[1]
    at = 0
    for p in split(sig):
        if p.endswith('Params'): return at
        at += 2 if '[' in p else 1
    return -1


if __name__ == '__main__':
    src, source, out = map(pathlib.Path, sys.argv[1:4])
    tmp = src.with_name('web'); tmp.mkdir(exist_ok=True)
    sys.setrecursionlimit(20000)
    kernels, sigs, traps, text = flatten(src, source, tmp)
    LONE = {k: lone_pointer(source.read_text(), k) for k in kernels}
    made = {}
    for k in kernels:
        made[k] = Writer(k, sigs[k], text).write()
        (tmp/f'{k}.wgsl').write_text(made[k]['code'])
    out.write_text(json.dumps(dict(traps=traps, kernels=made)))
    print(f'{out.name}: {len(made)} kernels, {out.stat().st_size} bytes')
