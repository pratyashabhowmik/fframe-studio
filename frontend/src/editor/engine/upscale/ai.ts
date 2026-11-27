import { assertOutput, UpscaleError } from './types'

export const DEFAULT_AI_MODEL_URL = 'https://huggingface.co/Xenova/swin2SR-lightweight-x2-64/resolve/main/onnx/model.onnx'
export const AI_MODEL_SCALE = 2
const TILE_SIZE = 128
const TILE_OVERLAP = 8
const ALIGN_MULTIPLE = 8

export interface AiTileOutput {
  data: Float32Array
  width: number
  height: number
}

export type AiTileRunner = (inputNchw: Float32Array, width: number, height: number) => Promise<AiTileOutput>

export interface AiUpscaleResult {
  data: Uint8ClampedArray<ArrayBuffer>
  width: number
  height: number
}

function clampByte(value: number): number {
  const scaled = Math.round(value * 255)
  return scaled < 0 ? 0 : scaled > 255 ? 255 : scaled
}

function hasTransparency(rgba: Uint8ClampedArray): boolean {
  for (let i = 3; i < rgba.length; i += 4) {
    if ((rgba[i] ?? 255) < 255) return true
  }
  return false
}

function upscaleAlphaBilinear(src: Uint8ClampedArray, srcW: number, srcH: number, dst: Uint8ClampedArray, dstW: number, dstH: number): void {
  const scaleX = srcW / dstW
  const scaleY = srcH / dstH
  for (let dy = 0; dy < dstH; dy++) {
    const sy = Math.min(srcH - 1, Math.max(0, (dy + 0.5) * scaleY - 0.5))
    const y0 = Math.floor(sy)
    const y1 = Math.min(srcH - 1, y0 + 1)
    const fy = sy - y0
    for (let dx = 0; dx < dstW; dx++) {
      const sx = Math.min(srcW - 1, Math.max(0, (dx + 0.5) * scaleX - 0.5))
      const x0 = Math.floor(sx)
      const x1 = Math.min(srcW - 1, x0 + 1)
      const fx = sx - x0
      const a00 = src[(y0 * srcW + x0) * 4 + 3] ?? 255
      const a10 = src[(y0 * srcW + x1) * 4 + 3] ?? 255
      const a01 = src[(y1 * srcW + x0) * 4 + 3] ?? 255
      const a11 = src[(y1 * srcW + x1) * 4 + 3] ?? 255
      const top = a00 + (a10 - a00) * fx
      const bot = a01 + (a11 - a01) * fx
      dst[(dy * dstW + dx) * 4 + 3] = Math.round(top + (bot - top) * fy)
    }
  }
}

async function runSingle2xPass(
  rgba: Uint8ClampedArray<ArrayBuffer>,
  width: number,
  height: number,
  runTile: AiTileRunner,
  onProgress?: (percent: number) => void,
): Promise<AiUpscaleResult> {
  const outW = width * AI_MODEL_SCALE
  const outH = height * AI_MODEL_SCALE
  const out = new Uint8ClampedArray(outW * outH * 4)
  const transparent = hasTransparency(rgba)
  if (!transparent) {
    for (let i = 3; i < out.length; i += 4) out[i] = 255
  } else {
    upscaleAlphaBilinear(rgba, width, height, out, outW, outH)
  }

  const cols = Math.ceil(width / TILE_SIZE)
  const rows = Math.ceil(height / TILE_SIZE)
  const totalTiles = cols * rows
  let doneTiles = 0

  for (let row = 0; row < rows; row++) {
    const y0 = row * TILE_SIZE
    const y1 = Math.min(height, y0 + TILE_SIZE)
    const sy0 = Math.max(0, y0 - TILE_OVERLAP)
    const sy1 = Math.min(height, y1 + TILE_OVERLAP)
    const rawH = sy1 - sy0
    const inH = Math.ceil(rawH / ALIGN_MULTIPLE) * ALIGN_MULTIPLE

    for (let col = 0; col < cols; col++) {
      const x0 = col * TILE_SIZE
      const x1 = Math.min(width, x0 + TILE_SIZE)
      const sx0 = Math.max(0, x0 - TILE_OVERLAP)
      const sx1 = Math.min(width, x1 + TILE_OVERLAP)
      const rawW = sx1 - sx0
      const inW = Math.ceil(rawW / ALIGN_MULTIPLE) * ALIGN_MULTIPLE

      const planeSize = inW * inH
      const input = new Float32Array(3 * planeSize)
      for (let ty = 0; ty < inH; ty++) {
        const srcY = Math.min(sy1 - 1, sy0 + ty)
        for (let tx = 0; tx < inW; tx++) {
          const srcX = Math.min(sx1 - 1, sx0 + tx)
          const srcIdx = (srcY * width + srcX) * 4
          const dstIdx = ty * inW + tx
          input[dstIdx] = (rgba[srcIdx] ?? 0) / 255
          input[planeSize + dstIdx] = (rgba[srcIdx + 1] ?? 0) / 255
          input[2 * planeSize + dstIdx] = (rgba[srcIdx + 2] ?? 0) / 255
        }
      }

      const tileOut = await runTile(input, inW, inH)
      const outPlane = tileOut.width * tileOut.height
      const innerXStart = (x0 - sx0) * AI_MODEL_SCALE
      const innerYStart = (y0 - sy0) * AI_MODEL_SCALE
      const innerW = (x1 - x0) * AI_MODEL_SCALE
      const innerH = (y1 - y0) * AI_MODEL_SCALE
      const dstX0 = x0 * AI_MODEL_SCALE
      const dstY0 = y0 * AI_MODEL_SCALE

      for (let oy = 0; oy < innerH; oy++) {
        const tileRowOffset = (innerYStart + oy) * tileOut.width + innerXStart
        const dstRowOffset = ((dstY0 + oy) * outW + dstX0) * 4
        for (let ox = 0; ox < innerW; ox++) {
          const tIdx = tileRowOffset + ox
          const dIdx = dstRowOffset + ox * 4
          out[dIdx] = clampByte(tileOut.data[tIdx] ?? 0)
          out[dIdx + 1] = clampByte(tileOut.data[outPlane + tIdx] ?? 0)
          out[dIdx + 2] = clampByte(tileOut.data[2 * outPlane + tIdx] ?? 0)
        }
      }

      doneTiles++
      onProgress?.(Math.round((doneTiles / totalTiles) * 100))
    }
  }

  return { data: out, width: outW, height: outH }
}

/**
 * Upscales an RGBA image 2× or 4× using a 2× super-resolution tile runner.
 * Runs one 2× pass for `scale === 2`, or two sequential 2× passes for `scale === 4`.
 */
export async function runTiledAiUpscale(
  rgba: Uint8ClampedArray<ArrayBuffer>,
  width: number,
  height: number,
  scale: number,
  runTile: AiTileRunner,
  onProgress?: (percent: number) => void,
): Promise<AiUpscaleResult> {
  if (scale !== 2 && scale !== 4) {
    throw new UpscaleError('AI Enhance supports 2× and 4× upscaling.')
  }
  assertOutput({ width: width * scale, height: height * scale })

  if (scale === 2) {
    return runSingle2xPass(rgba, width, height, runTile, onProgress)
  }

  const pass1 = await runSingle2xPass(rgba, width, height, runTile, (p) => onProgress?.(Math.round(p * 0.45)))
  return runSingle2xPass(pass1.data, pass1.width, pass1.height, runTile, (p) => onProgress?.(45 + Math.round(p * 0.55)))
}
