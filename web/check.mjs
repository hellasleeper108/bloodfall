// Runs the WebAssembly build in Node: `node web/check.mjs [frames]`.
import { readFileSync } from 'node:fs';
const wasm = readFileSync(new URL('./bloodfall.wasm', import.meta.url));
const mod = await WebAssembly.compile(wasm);
// The GPU version's imports. This checks the other one, so none may be called.
const never = name => () => { throw new Error(name + ' was called'); };
const env = Object.fromEntries(WebAssembly.Module.imports(mod).map(i => [i.name, never(i.name)]));
const e = (await WebAssembly.instantiate(mod, { env })).exports;
e.__wasm_call_ctors?.();
const frames = +(process.argv[2] ?? 600), W = 960, H = 540;
const world = e.blood_alloc(e.bf_world_size(), 16) >>> 0;
const PX = 518400;
const field = e.blood_alloc((PX + 8) * 4, 16) >>> 0, kept = e.blood_alloc((PX + 1) * 4, 16) >>> 0;
const out = e.blood_alloc(W * H * 4, 16) >>> 0;
e.bf_reset(world, 100 * W / H, 1984);
let t = performance.now();
for (let i = 0; i < frames; i++) e.bf_step(world);
const step = (performance.now() - t) / frames;
t = performance.now();
for (let i = 0; i < 30; i++) e.bf_render(world, field, PX + 8, kept, PX + 1, out, W * H, W, H);
const draw = (performance.now() - t) / 30;
const print = BigInt.asUintN(64, e.bf_fingerprint(world)).toString(16).padStart(16, '0');
console.error(`wasm ${wasm.length} bytes, ${e.bf_count(world)} drops, lawful ${e.bf_lawful(world)}, step ${step.toFixed(2)}ms, render ${draw.toFixed(2)}ms`);
console.log(print);
