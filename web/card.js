// The graphics card for gpu/card.blood, on WebGPU. An address is a buffer's number in the upper 32 bits
// and a byte offset in the lower. Work is recorded as Blood asks for it and sent off in one go.
async function openCard(book, memory, fail) {
  // A browser that is still starting its graphics process may say no at first.
  let adapter = null;
  for (let tries = 0; navigator.gpu && !adapter && tries < 3; tries++) {
    if (tries) await new Promise(ok => setTimeout(ok, 250));
    adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  }
  if (!adapter || adapter.info?.isFallbackAdapter) return null;
  const big = ["maxStorageBufferBindingSize", "maxBufferSize"];
  const device = await adapter.requestDevice({ requiredLimits: Object.fromEntries(big.map(k => [k, adapter.limits[k]])) });
  device.lost.then(info => { if (info.reason !== "destroyed") fail(new Error("the graphics card stopped: " + info.message)); });
  device.addEventListener("uncapturederror", ev => fail(ev.error));

  const { STORAGE, UNIFORM, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
  const COMPUTE = GPUShaderStage.COMPUTE, SLOT = 256, SLOTS = 512;
  const names = Object.keys(book.kernels);
  // One at a time: NVIDIA's Linux driver sometimes crashes when asked to compile them side by side.
  const kernels = [];
  for (const name of names) {
    const k = book.kernels[name], n = k.buffers.length;
    const entries = k.buffers.map(([, write], binding) => ({ binding, visibility: COMPUTE, buffer: { type: write ? "storage" : "read-only-storage" } }));
    entries.push({ binding: n, visibility: COMPUTE, buffer: { type: "storage" } });
    entries.push({ binding: n + 1, visibility: COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 64 } });
    if (k.params >= 0) entries.push({ binding: n + 2, visibility: COMPUTE, buffer: { type: "uniform" } });
    const layout = device.createBindGroupLayout({ entries });
    const pipeline = await device.createComputePipelineAsync({
      label: name, layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module: device.createShaderModule({ label: name, code: k.code }), entryPoint: "main" },
    });
    kernels.push({ ...k, name, layout, pipeline, groups: new Map() });
  }

  const buffers = new Map();
  let next = 1;
  const make = (size, usage) => device.createBuffer({ size, usage });
  const trap = make(4, STORAGE | COPY_SRC | COPY_DST);
  const slots = make(SLOT * SLOTS, UNIFORM | COPY_DST), staged = new Uint32Array(SLOT * SLOTS / 4);
  let used = 0, encoder = null, pass = null, asks = [];
  const spare = [], answers = [];
  let readers = 0;

  const split = at => {
    const id = Number(at >> 32n), buffer = buffers.get(id);
    if (!buffer) throw new Error("no such buffer: " + at);
    return { id, buffer, offset: Number(at & 0xffffffffn) };
  };
  const record = () => encoder ??= device.createCommandEncoder();
  const endPass = () => { pass?.end(); pass = null; };
  const flush = () => {
    if (!encoder) return;
    endPass();
    if (used) device.queue.writeBuffer(slots, 0, staged, 0, used * SLOT / 4);
    device.queue.submit([encoder.finish()]);
    encoder = null; used = 0;
    for (const { reader, ticket } of asks) {
      reader.mapAsync(GPUMapMode.READ).then(() => {
        const [word, bad] = new Uint32Array(reader.getMappedRange());
        reader.unmap(); spare.push(reader);
        if (bad) fail(new Error("a check failed on the graphics card: " + (book.traps[bad] ?? bad)));
        answers.push([ticket, word]);
      }, () => {});
    }
    asks = [];
  };
  const text = (at, len) => new TextDecoder().decode(new Uint8Array(memory().buffer, at, len));

  const imports = {
    bf_gpu_open: () => 0, bf_gpu_error: () => 0n, bf_gpu_name: () => 0n, bf_gpu_trap: () => 0,
    bf_gpu_kernel: (at, len) => BigInt(names.indexOf(text(at, Number(len)))),
    bf_gpu_alloc: words => {
      buffers.set(next, make(Number(words) * 4, STORAGE | UNIFORM | COPY_SRC | COPY_DST));
      return BigInt(next++) << 32n;
    },
    bf_gpu_free: at => {
      if (!at) return;
      flush();
      const { id, buffer } = split(at);
      buffer.destroy(); buffers.delete(id);
      for (const k of kernels) for (const [key, g] of k.groups) if (g.ids.includes(id)) k.groups.delete(key);
    },
    bf_gpu_fill: (at, value, words) => {
      const { buffer, offset } = split(at);
      if (value) throw new Error("this card only fills with zero");
      endPass(); record().clearBuffer(buffer, offset, Number(words) * 4);
    },
    bf_gpu_put: (to, from, words) => {
      if (!Number(words)) return;
      const { buffer, offset } = split(to);
      flush();  // what is already recorded must see the old contents
      device.queue.writeBuffer(buffer, offset, memory().buffer, from, Number(words) * 4);
    },
    bf_gpu_get: () => { throw new Error("a browser cannot wait for the graphics card"); },
    bf_gpu_ask: (at, ticket) => {
      if (!spare.length && readers < 8) { readers++; spare.push(make(8, MAP_READ | COPY_DST)); }
      const reader = spare.pop();
      if (!reader) return;  // enough answers are on their way
      const { buffer, offset } = split(at);
      endPass();
      record().copyBufferToBuffer(buffer, offset, reader, 0, 4);
      encoder.copyBufferToBuffer(trap, 0, reader, 4, 4);
      asks.push({ reader, ticket });
    },
    bf_gpu_answer: (ticket, word) => {
      if (!answers.length) return 0;
      const [t, w] = answers.shift(), view = new DataView(memory().buffer);
      view.setBigUint64(ticket, BigInt.asUintN(64, t), true); view.setUint32(word, w, true);
      return 1;
    },
    bf_gpu_run: (kernel, count, args, n) => {
      if (!count) return;
      const k = kernels[Number(kernel)], a = new BigUint64Array(memory().buffer.slice(args, args + Number(n) * 8));
      if (used === SLOTS) flush();
      staged.fill(0, used * SLOT / 4, used * SLOT / 4 + 16);
      k.scalars.forEach((from, i) => { staged[used * SLOT / 4 + i] = Number(a[from]); });
      const at = k.buffers.map(([from]) => split(a[from]));
      if (k.params >= 0) at.push(split(a[k.params]));
      if (at.some(b => b.offset)) throw new Error(k.name + " was given the middle of a buffer");
      const ids = at.map(b => b.id), key = ids.join();
      let g = k.groups.get(key);
      if (!g) {
        const list = at.map(b => ({ buffer: b.buffer }));
        list.splice(k.buffers.length, 0, { buffer: trap }, { buffer: slots, size: 64 });
        g = { ids, group: device.createBindGroup({ layout: k.layout, entries: list.map((resource, binding) => ({ binding, resource })) }) };
        k.groups.set(key, g);
      }
      pass ??= record().beginComputePass();
      pass.setPipeline(k.pipeline); pass.setBindGroup(0, g.group, [used++ * SLOT]);
      pass.dispatchWorkgroups(Math.ceil(Number(count) / 256));
    },
    bf_gpu_wait: flush,
  };

  // Puts a picture from the card on a canvas without it ever leaving the card.
  const screen = canvas => {
    const context = canvas.getContext("webgpu"), format = navigator.gpu.getPreferredCanvasFormat();
    if (!context) throw new Error("no WebGPU canvas");
    context.configure({ device, format, alphaMode: "opaque" });
    const module = device.createShaderModule({ code: `
      @group(0) @binding(0) var<storage, read> pixels: array<u32>;
      @group(0) @binding(1) var<uniform> size: vec4u;
      @vertex fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
        return vec4f(f32(i & 1u) * 4 - 1, f32(i >> 1u) * 4 - 1, 0, 1);
      }
      @fragment fn paint(@builtin(position) at: vec4f) -> @location(0) vec4f {
        return vec4f(unpack4x8unorm(pixels[u32(at.y) * size.x + u32(at.x)]).rgb, 1);
      }` });
    const pipeline = device.createRenderPipeline({
      layout: "auto", vertex: { module, entryPoint: "corner" }, fragment: { module, entryPoint: "paint", targets: [{ format }] },
    });
    const size = make(16, UNIFORM | COPY_DST);
    return address => {
      flush();
      device.queue.writeBuffer(size, 0, new Uint32Array([canvas.width, canvas.height, 0, 0]));
      const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: split(address).buffer } }, { binding: 1, resource: { buffer: size } }] });
      const p = record().beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store" }] });
      p.setPipeline(pipeline); p.setBindGroup(0, group); p.draw(3); p.end();
      flush();
    };
  };

  // Reads words back, for checks and stills.
  const read = async (address, words) => {
    const { buffer, offset } = split(address), reader = make(words * 4, MAP_READ | COPY_DST);
    endPass(); record().copyBufferToBuffer(buffer, offset, reader, 0, words * 4); flush();
    await reader.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(reader.getMappedRange()).slice();
    reader.destroy();
    return out;
  };
  const about = [adapter.info?.vendor, adapter.info?.architecture].filter(Boolean).join(" ");
  return { imports, screen, read, about, trap: () => new Promise((ok, no) => {
    const r = make(4, MAP_READ | COPY_DST);
    endPass(); record().copyBufferToBuffer(trap, 0, r, 0, 4); flush();
    r.mapAsync(GPUMapMode.READ).then(() => { ok(new Uint32Array(r.getMappedRange())[0]); r.destroy(); }, no);
  }), idle: () => device.queue.onSubmittedWorkDone(), largest: device.limits.maxStorageBufferBindingSize / 4 };
}
