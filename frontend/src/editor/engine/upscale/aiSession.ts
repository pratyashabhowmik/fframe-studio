import * as ort from 'onnxruntime-web/webgpu'
import { AI_MODEL_SCALE, DEFAULT_AI_MODEL_URL, type AiTileRunner } from './ai'
import { UpscaleError } from './types'

const MODEL_CACHE_NAME = 'fframe-ai-upscale-v1'

async function fetchModelBytes(url: string): Promise<ArrayBuffer> {
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME)
      const cached = await cache.match(url)
      if (cached) return await cached.arrayBuffer()
      const response = await fetch(url)
      if (!response.ok) {
        throw new UpscaleError(`Could not download the AI upscale model (${response.status}).`)
      }
      await cache.put(url, response.clone())
      return await response.arrayBuffer()
    } catch (error) {
      if (error instanceof UpscaleError) throw error
      // Fall through to direct fetch when Cache Storage is unavailable or blocked.
    }
  }

  let response: Response
  try {
    response = await fetch(url)
  } catch {
    throw new UpscaleError('Could not download the AI upscale model. Check your internet connection.')
  }
  if (!response.ok) {
    throw new UpscaleError(`Could not download the AI upscale model (${response.status}).`)
  }
  return response.arrayBuffer()
}

function isWebGpuAvailable(): boolean {
  return typeof navigator !== 'undefined' && 'gpu' in navigator
}

async function createSession(modelBytes: Uint8Array): Promise<ort.InferenceSession> {
  const options: ort.InferenceSession.SessionOptions = { graphOptimizationLevel: 'all' }
  if (isWebGpuAvailable()) {
    try {
      return await ort.InferenceSession.create(modelBytes, { ...options, executionProviders: ['webgpu', 'wasm'] })
    } catch {
      // Fall back to CPU WASM if WebGPU adapter/session creation fails.
    }
  }
  try {
    return await ort.InferenceSession.create(modelBytes, { ...options, executionProviders: ['wasm'] })
  } catch (error) {
    if (error instanceof EvalError || error instanceof WebAssembly.CompileError) {
      throw new UpscaleError('This browser or page policy blocks WebAssembly.')
    }
    throw new UpscaleError(`The AI upscale model could not be loaded: ${error instanceof Error ? error.message : String(error)}`)
  }
}

/**
 * Loads the ONNX super-resolution model (from Cache Storage or network) into WebGPU/WASM
 * and returns a tile runner function.
 */
export async function createAiTileRunner(
  wasmUrl: string,
  threads: number,
  modelUrl: string = DEFAULT_AI_MODEL_URL,
): Promise<AiTileRunner> {
  ort.env.wasm.wasmPaths = { wasm: wasmUrl }
  ort.env.wasm.numThreads = threads
  ort.env.wasm.proxy = false

  const modelBuffer = await fetchModelBytes(modelUrl)
  const session = await createSession(new Uint8Array(modelBuffer))
  const inputName = session.inputNames[0]
  const outputName = session.outputNames[0]
  if (!inputName || !outputName) {
    throw new UpscaleError('The AI upscale model has unexpected inputs or outputs.')
  }

  return async (inputNchw, width, height) => {
    const feeds = { [inputName]: new ort.Tensor('float32', inputNchw, [1, 3, height, width]) }
    const results = await session.run(feeds, [outputName])
    const tensor = results[outputName]
    if (!tensor || !(tensor.data instanceof Float32Array)) {
      throw new UpscaleError('The AI upscale model returned an unexpected output.')
    }
    const outHeight = tensor.dims[2] ?? height * AI_MODEL_SCALE
    const outWidth = tensor.dims[3] ?? width * AI_MODEL_SCALE
    return { data: tensor.data, width: outWidth, height: outHeight }
  }
}
