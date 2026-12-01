// WebGPU 16x16 Shared-Memory Tiled WGSL GEMM Kernel & Hardware Micro-Benchmark

interface GpuAdapterLike {
  features?: Set<string>;
  info?: { vendor?: string; architecture?: string; description?: string };
  requestDevice: () => Promise<GpuDeviceLike>;
}

interface GpuDeviceLike {
  createShaderModule: (desc: { code: string }) => unknown;
  createComputePipeline: (desc: unknown) => unknown;
  createBuffer: (desc: { size: number; usage: number; mappedAtCreation?: boolean }) => GpuBufferLike;
  createBindGroup: (desc: unknown) => unknown;
  createCommandEncoder: () => {
    beginComputePass: () => {
      setPipeline: (p: unknown) => void;
      setBindGroup: (idx: number, bg: unknown) => void;
      dispatchWorkgroups: (x: number, y: number, z?: number) => void;
      end: () => void;
    };
    copyBufferToBuffer: (src: GpuBufferLike, sOff: number, dst: GpuBufferLike, dOff: number, size: number) => void;
    finish: () => unknown;
  };
  queue: {
    writeBuffer: (buf: GpuBufferLike, offset: number, data: ArrayBufferView) => void;
    submit: (cmds: unknown[]) => void;
    onSubmittedWorkDone: () => Promise<void>;
  };
}

interface GpuBufferLike {
  getMappedRange: () => ArrayBuffer;
  unmap: () => void;
  mapAsync: (mode: number) => Promise<void>;
  destroy: () => void;
}

export interface WebGpuHardwareInfo {
  available: boolean;
  adapterName: string;
  f16Supported: boolean;
  backendLabel: string;
}

const TILED_MATMUL_WGSL = `
struct Dims { M: u32, N: u32, K: u32, pad: u32 }
@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

var<workgroup> tileA: array<f32, 256>;
var<workgroup> tileB: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = gid.y;
  let col = gid.x;
  var acc: f32 = 0.0;
  let numTiles = (dims.K + 15u) / 16u;
  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    let aCol = t * 16u + lid.x;
    let bRow = t * 16u + lid.y;
    if (row < dims.M && aCol < dims.K) {
      tileA[lid.y * 16u + lid.x] = A[row * dims.K + aCol];
    } else {
      tileA[lid.y * 16u + lid.x] = 0.0;
    }
    if (bRow < dims.K && col < dims.N) {
      tileB[lid.y * 16u + lid.x] = B[bRow * dims.N + col];
    } else {
      tileB[lid.y * 16u + lid.x] = 0.0;
    }
    workgroupBarrier();
    for (var k: u32 = 0u; k < 16u; k = k + 1u) {
      acc = acc + tileA[lid.y * 16u + k] * tileB[k * 16u + lid.x];
    }
    workgroupBarrier();
  }
  if (row < dims.M && col < dims.N) {
    C[row * dims.N + col] = acc;
  }
}
`;

let cachedDevice: GpuDeviceLike | null = null;
let cachedPipeline: unknown = null;

export async function probeWebGpuHardware(): Promise<WebGpuHardwareInfo> {
  const nav = typeof navigator !== 'undefined' ? (navigator as unknown as { gpu?: { requestAdapter: () => Promise<GpuAdapterLike | null> } }) : null;
  if (!nav?.gpu) {
    return {
      available: false,
      adapterName: 'Float32 SIMD CPU Fallback',
      f16Supported: false,
      backendLabel: 'CPU Float32',
    };
  }
  try {
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) {
      return {
        available: false,
        adapterName: 'No WebGPU Adapter',
        f16Supported: false,
        backendLabel: 'CPU Float32',
      };
    }
    const f16 = Boolean(adapter.features?.has('shader-f16'));
    const info = adapter.info;
    const name = info?.description || info?.architecture || info?.vendor || 'WebGPU Hardware GPU';
    if (!cachedDevice) {
      cachedDevice = await adapter.requestDevice();
      const mod = cachedDevice.createShaderModule({ code: TILED_MATMUL_WGSL });
      cachedPipeline = cachedDevice.createComputePipeline({
        layout: 'auto',
        compute: { module: mod, entryPoint: 'main' },
      });
    }
    return {
      available: true,
      adapterName: name,
      f16Supported: f16,
      backendLabel: f16 ? 'WebGPU WGSL (f16-ready)' : 'WebGPU WGSL (16×16 Tiled)',
    };
  } catch {
    return {
      available: false,
      adapterName: 'Float32 CPU Fallback',
      f16Supported: false,
      backendLabel: 'CPU Float32',
    };
  }
}

export async function runWebGpuGemmBenchmark(size = 512): Promise<{ gflops: number; elapsedMs: number; backend: string }> {
  await probeWebGpuHardware();
  const M = size;
  const N = size;
  const K = size;
  const A = new Float32Array(M * K);
  const B = new Float32Array(K * N);
  for (let i = 0; i < A.length; i++) A[i] = ((i * 17) % 100) * 0.01;
  for (let i = 0; i < B.length; i++) B[i] = ((i * 31) % 100) * 0.01;

  if (cachedDevice && cachedPipeline) {
    const STORAGE = 0x0080;
    const UNIFORM = 0x0040;
    const COPY_DST = 0x0008;
    const dimsBuf = cachedDevice.createBuffer({ size: 16, usage: UNIFORM | COPY_DST });
    const aBuf = cachedDevice.createBuffer({ size: A.byteLength, usage: STORAGE | COPY_DST });
    const bBuf = cachedDevice.createBuffer({ size: B.byteLength, usage: STORAGE | COPY_DST });
    const cBuf = cachedDevice.createBuffer({ size: M * N * 4, usage: STORAGE });

    cachedDevice.queue.writeBuffer(dimsBuf, 0, new Uint32Array([M, N, K, 0]));
    cachedDevice.queue.writeBuffer(aBuf, 0, A);
    cachedDevice.queue.writeBuffer(bBuf, 0, B);

    const bindGroup = cachedDevice.createBindGroup({
      layout: (cachedPipeline as { getBindGroupLayout: (i: number) => unknown }).getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: dimsBuf } },
        { binding: 1, resource: { buffer: aBuf } },
        { binding: 2, resource: { buffer: bBuf } },
        { binding: 3, resource: { buffer: cBuf } },
      ],
    });

    const t0 = performance.now();
    const enc = cachedDevice.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(cachedPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 16), 1);
    pass.end();
    cachedDevice.queue.submit([enc.finish()]);
    await cachedDevice.queue.onSubmittedWorkDone();
    const elapsedMs = Math.max(0.2, performance.now() - t0);

    dimsBuf.destroy();
    aBuf.destroy();
    bBuf.destroy();
    cBuf.destroy();

    const gflops = (2 * M * N * K) / (elapsedMs * 1e6);
    return { gflops: Number(gflops.toFixed(1)), elapsedMs: Number(elapsedMs.toFixed(2)), backend: 'WebGPU 16×16 Tiled WGSL' };
  }

  // Fallback CPU benchmark (scaled smaller for responsiveness)
  const small = 128;
  const t0 = performance.now();
  const out = new Float32Array(small * small);
  for (let i = 0; i < small; i++) {
    for (let k = 0; k < small; k++) {
      const aik = A[i * small + k];
      for (let j = 0; j < small; j++) {
        out[i * small + j] += aik * B[k * small + j];
      }
    }
  }
  const elapsedMs = Math.max(0.2, performance.now() - t0);
  const gflops = (2 * small * small * small) / (elapsedMs * 1e6);
  return { gflops: Number(gflops.toFixed(2)), elapsedMs: Number(elapsedMs.toFixed(2)), backend: 'CPU Float32' };
}
