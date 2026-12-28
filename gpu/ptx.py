"""Turns Blood into code for an NVIDIA card.

    ptx.py IR_DIR KERNELS.blood OUT.ptx

Blood has no GPU target, but `blood build --emit ir` writes the LLVM IR it would have compiled for
the CPU. This keeps the functions marked `@export`, swaps the few runtime hooks they use for GPU
ones, and has LLVM compile the result to PTX. Blood's own bounds and overflow checks come along: a
failed one stops the kernel and leaves its number in `bf_trap_code`.
"""
import re, subprocess, sys, pathlib
src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[3])
kernels = re.findall(r'^@export\("(\w+)"\)', pathlib.Path(sys.argv[2]).read_text(), flags=re.M)
tmp = src.with_name('work'); tmp.mkdir(exist_ok=True)
def sh(*a): subprocess.run([str(x) for x in a], check=True)
shards = [p for p in sorted(src.glob('*.ll')) if not re.search(r'-(rt|entry)\.ll$', p.name)]
sh('llvm-link', '-S', *shards, '-o', tmp/'linked.ll')
sh('opt', '-S', '-passes=internalize,globaldce', '-internalize-public-api-list=' + ','.join(kernels), tmp/'linked.ll', '-o', tmp/'kept.ll')
t = (tmp/'kept.ll').read_text()
t = re.sub(r'^target datalayout.*$', 'target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"', t, flags=re.M)
t = re.sub(r'^target triple.*$', 'target triple = "nvptx64-nvidia-cuda"', t, flags=re.M)
t = re.sub(r' "[\w-]+"="[^"]*"', '', t)                       # x86 attributes
t = re.sub(r', comdat(\([^)]*\))?', '', t); t = re.sub(r'^\$.*comdat.*$', '', t, flags=re.M)
t = re.sub(r', section "[^"]*"', '', t)
# A kernel has no arena and no thread state. As constant zeros, all the code that tends them folds away.
t = re.sub(r'^(@__blood_\w+) = external .*?global (.+?), align.*$', r'\1 = internal constant \2 zeroinitializer', t, flags=re.M)
t = re.sub(r'call (?:align \d+ )?(?:nonnull )?ptr @llvm\.threadlocal\.address\.p0\(ptr (?:nonnull )?(?:align \d+ )?(@\w+)\)', r'getelementptr i8, ptr \1, i64 0', t)
t = t.replace('tail getelementptr', 'getelementptr')
traps = re.findall(r'^declare .*void @(__blood_trap_\w+)\((.*?)\) ?#?', t, flags=re.M)
t = re.sub(r'^declare .*@(__blood_|bf_|llvm\.threadlocal).*$', '', t, flags=re.M)
for k in kernels:
    t, n = re.subn(r'^define (?:\w+ )*void @%s\(' % k, 'define ptx_kernel void @%s(' % k, t, flags=re.M); assert n == 1, k
glue = '''
@bf_trap_code = addrspace(1) externally_initialized global i32 0
define internal void @bf_trap(i32 %c) cold noreturn noinline { store i32 %c, ptr addrspace(1) @bf_trap_code
  call void asm sideeffect "exit;", ""()
  unreachable }
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
define internal i64 @bf_index() alwaysinline { %t = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %c = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %n = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %b = mul i32 %c, %n
  %i = add i32 %b, %t
  %z = zext i32 %i to i64
  ret i64 %z }
define internal i32 @bf_add(ptr %p, i64 %len, i64 %at, i32 %by) alwaysinline { %ok = icmp ult i64 %at, %len
  br i1 %ok, label %go, label %bad
bad: call void @bf_trap(i32 99)
  unreachable
go: %q = getelementptr i32, ptr %p, i64 %at
  %r = atomicrmw add ptr %q, i32 %by monotonic
  ret i32 %r }
define internal void @__blood_export_enter(ptr %a, ptr %b, i64 %c) alwaysinline { ret void }
define internal void @__blood_export_leave(ptr %a) alwaysinline { ret void }
define internal void @__blood_arena_restore(i64 %a) alwaysinline { ret void }
define internal void @__blood_arena_foreign_exit() alwaysinline { ret void }
'''
for n, (name, args) in enumerate(traps, 1):
    glue += f'define internal void @{name}({args}) alwaysinline noreturn {{ call void @bf_trap(i32 {n})\n  unreachable }}\n'
(tmp/'traps.txt').write_text('\n'.join(f'{i} {t[0][13:]}' for i, t in enumerate(traps, 1)) + '\n99 atomic_bounds\n')
(tmp/'gpu.ll').write_text(t + glue)
sh('opt', '-S', '-O3', '-mcpu=sm_89', tmp/'gpu.ll', '-o', tmp/'fast.ll')
f = (tmp/'fast.ll').read_text()
left = [l for l in re.findall(r'^declare .*@([\w.$]+)\(', f, flags=re.M) if not l.startswith('llvm.')]
assert not left, f'needs the CPU: {left}'
sh('llc', '-O3', '-march=nvptx64', '-mcpu=sm_89', '-mattr=+ptx85', '-fp-contract=fast', '-nvptx-prec-divf32=1', '-nvptx-prec-sqrtf32=0', tmp/'fast.ll', '-o', out)
print(f'{out.name}: {len(kernels)} kernels, {out.stat().st_size} bytes')
