import { describe, expect, it } from 'vitest'
import { runTiledAiUpscale, type AiTileRunner } from './ai'

const nearest2xRunner: AiTileRunner = async (inputNchw, width, height) => {
  const outW = width * 2
  const outH = height * 2
  const inPlane = width * height
  const outPlane = outW * outH
  const data = new Float32Array(3 * outPlane)
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < outH; y++) {
      const sy = Math.floor(y / 2)
      for (let x = 0; x < outW; x++) {
        const sx = Math.floor(x / 2)
        data[c * outPlane + y * outW + x] = inputNchw[c * inPlane + sy * width + sx] ?? 0
      }
    }
  }
  return { data, width: outW, height: outH }
}

describe('runTiledAiUpscale', () => {
  it('upscales 2x and aligns odd tile dimensions to multiples of 8', async () => {
    const widthsSeen: number[] = []
    const heightsSeen: number[] = []
    const rgba = new Uint8ClampedArray(10 * 6 * 4)
    for (let i = 0; i < 10 * 6; i++) {
      rgba[i * 4] = 120
      rgba[i * 4 + 1] = 180
      rgba[i * 4 + 2] = 240
      rgba[i * 4 + 3] = 255
    }

    const result = await runTiledAiUpscale(rgba, 10, 6, 2, async (input, w, h) => {
      widthsSeen.push(w)
      heightsSeen.push(h)
      return nearest2xRunner(input, w, h)
    })

    expect(widthsSeen[0]! % 8).toBe(0)
    expect(heightsSeen[0]! % 8).toBe(0)
    expect(result.width).toBe(20)
    expect(result.height).toBe(12)
    expect(result.data[0]).toBe(120)
    expect(result.data[1]).toBe(180)
    expect(result.data[2]).toBe(240)
    expect(result.data[3]).toBe(255)
  })

  it('stitches multiple tiles seamlessly and preserves transparency', async () => {
    const w = 150
    const h = 140
    const rgba = new Uint8ClampedArray(w * h * 4)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4
        rgba[idx] = x % 256
        rgba[idx + 1] = y % 256
        rgba[idx + 2] = 64
        rgba[idx + 3] = x < 75 ? 128 : 255
      }
    }

    let tileCalls = 0
    const seenProgress: number[] = []
    const result = await runTiledAiUpscale(
      rgba,
      w,
      h,
      2,
      async (input, tw, th) => {
        tileCalls++
        return nearest2xRunner(input, tw, th)
      },
      (p) => seenProgress.push(p),
    )

    expect(tileCalls).toBe(4) // 150x140 splits into 2x2 tiles of 128px
    expect(result.width).toBe(300)
    expect(result.height).toBe(280)
    // Check a pixel inside the second horizontal tile
    const sampleIdx = (10 * 300 + 260) * 4
    expect(result.data[sampleIdx]).toBe(130)
    expect(result.data[sampleIdx + 1]).toBe(5)
    expect(result.data[sampleIdx + 2]).toBe(64)
    expect(result.data[sampleIdx + 3]).toBe(255)
    // Check preserved transparency on the left half
    expect(result.data[(10 * 300 + 10) * 4 + 3]).toBe(128)
    expect(seenProgress.at(-1)).toBe(100)
  })

  it('runs two 2x passes for 4x scale', async () => {
    const rgba = new Uint8ClampedArray([50, 100, 150, 255, 50, 100, 150, 255, 50, 100, 150, 255, 50, 100, 150, 255])
    const result = await runTiledAiUpscale(rgba, 2, 2, 4, nearest2xRunner)
    expect(result.width).toBe(8)
    expect(result.height).toBe(8)
    expect(result.data[0]).toBe(50)
    expect(result.data[1]).toBe(100)
    expect(result.data[2]).toBe(150)
  })
})
