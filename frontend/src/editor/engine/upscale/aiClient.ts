import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'
import { t } from '../../strings'
import type { AiUpscaleWorkerReply, AiUpscaleWorkerRequest } from './aiWorker'
import { UpscaleError, type UpscaleRequestOptions } from './types'
import type { UpscaleProgress } from './client'

function abortError(signal: AbortSignal): Error {
  return signal.reason instanceof Error ? signal.reason : new DOMException('Aborted', 'AbortError')
}

function workerThreads(): number {
  if (typeof crossOriginIsolated !== 'boolean' || !crossOriginIsolated) return 1
  const cores = typeof navigator !== 'undefined' ? (navigator.hardwareConcurrency ?? 2) : 2
  return Math.max(1, Math.min(4, cores))
}

/**
 * Runs one AI upscale in a dedicated worker using `onnxruntime-web` (WebGPU with WASM fallback).
 */
export function upscaleImageAi(image: Blob, options: UpscaleRequestOptions, onProgress?: UpscaleProgress, signal?: AbortSignal): Promise<Blob> {
  if (signal?.aborted) return Promise.reject(abortError(signal))
  let worker: Worker
  try {
    worker = new Worker(new URL('./aiWorker.ts', import.meta.url), { type: 'module', name: 'fframe-ai-upscale' })
  } catch {
    return Promise.reject(new UpscaleError('The AI upscaling worker could not be started.'))
  }

  return new Promise<Blob>((resolve, reject) => {
    let settled = false
    const finish = (done: () => void): void => {
      if (settled) return
      settled = true
      signal?.removeEventListener('abort', onAbort)
      worker.terminate()
      done()
    }
    const onAbort = (): void => finish(() => reject(signal ? abortError(signal) : new DOMException('Aborted', 'AbortError')))

    signal?.addEventListener('abort', onAbort, { once: true })
    onProgress?.(0)
    worker.onmessage = (event: MessageEvent<AiUpscaleWorkerReply>) => {
      const reply = event.data
      if (reply.type === 'progress') {
        if (!settled) onProgress?.(reply.percent)
        return
      }
      if (reply.type === 'done') finish(() => resolve(reply.result))
      else finish(() => reject(new UpscaleError(reply.message || t.errors.upscale)))
    }
    worker.onerror = () => finish(() => reject(new UpscaleError(t.errors.upscale)))
    worker.onmessageerror = () => finish(() => reject(new UpscaleError(t.errors.upscale)))

    const request: AiUpscaleWorkerRequest = {
      type: 'run',
      id: 1,
      image,
      options,
      wasmUrl,
      threads: workerThreads(),
    }
    worker.postMessage(request)
  })
}
