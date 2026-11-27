/**
 * The AI upscaling worker: decodes the image, loads the ONNX super-resolution model via
 * WebGPU/WASM, runs tiled inference off the main thread, and encodes the result.
 */
import { runTiledAiUpscale } from './ai'
import { createAiTileRunner } from './aiSession'
import { decodeImage, encodeResult } from './image'
import type { UpscaleRequestOptions } from './types'
import { UpscaleError } from './types'

export type AiUpscaleWorkerRequest = {
  type: 'run'
  id: number
  image: Blob
  options: UpscaleRequestOptions
  wasmUrl: string
  threads: number
}

export type AiUpscaleWorkerReply =
  | { type: 'progress'; id: number; percent: number }
  | { type: 'done'; id: number; result: Blob }
  | { type: 'failed'; id: number; message?: string }

interface WorkerScope {
  postMessage(message: AiUpscaleWorkerReply): void
  onmessage: ((event: MessageEvent<AiUpscaleWorkerRequest>) => void) | null
}

const scope = self as unknown as WorkerScope

async function run(request: AiUpscaleWorkerRequest): Promise<void> {
  const { id, options } = request
  try {
    const image = await decodeImage(request.image)
    scope.postMessage({ type: 'progress', id, percent: 2 })
    const runTile = await createAiTileRunner(request.wasmUrl, request.threads, options.aiModelUrl)
    scope.postMessage({ type: 'progress', id, percent: 10 })
    const result = await runTiledAiUpscale(image.rgba, image.width, image.height, options.scale, runTile, (percent) => {
      scope.postMessage({ type: 'progress', id, percent: 10 + Math.round(percent * 0.85) })
    })
    const encoded = await encodeResult(result.data, result.width, result.height, 'photo', options.maxBytes)
    scope.postMessage({ type: 'progress', id, percent: 100 })
    scope.postMessage({ type: 'done', id, result: encoded })
  } catch (error) {
    scope.postMessage({ type: 'failed', id, message: error instanceof UpscaleError ? error.message : undefined })
  }
}

scope.onmessage = (event) => {
  if (event.data.type === 'run') void run(event.data)
}
