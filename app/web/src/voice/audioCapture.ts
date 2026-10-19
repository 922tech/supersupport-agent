/** Record mic to in-memory pcm16 @ 16 kHz; return the full buffer on stop (no streaming). */

function floatTo16BitPCM(input: Float32Array): Int16Array {
  const out = new Int16Array(input.length)
  for (let i = 0; i < input.length; i++) {
    const s = Math.max(-1, Math.min(1, input[i]!))
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff
  }
  return out
}

function resampleTo16k(input: Float32Array, inputRate: number): Float32Array {
  if (inputRate === 16000) return input
  const ratio = inputRate / 16000
  const outLen = Math.max(1, Math.floor(input.length / ratio))
  const out = new Float32Array(outLen)
  for (let i = 0; i < outLen; i++) {
    const src = i * ratio
    const i0 = Math.floor(src)
    const i1 = Math.min(i0 + 1, input.length - 1)
    const frac = src - i0
    out[i] = input[i0]! * (1 - frac) + input[i1]! * frac
  }
  return out
}

export class AudioCapture {
  private stream: MediaStream | null = null
  private context: AudioContext | null = null
  private processor: ScriptProcessorNode | null = null
  private source: MediaStreamAudioSourceNode | null = null
  private mute: GainNode | null = null
  private chunks: Int16Array[] = []
  private recording = false

  async start(): Promise<void> {
    await this.discard()
    this.chunks = []
    this.recording = true

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    })
    this.context = new AudioContext({ sampleRate: 16000 })
    const ctx = this.context
    if (ctx.state === "suspended") {
      await ctx.resume()
    }
    this.source = ctx.createMediaStreamSource(this.stream)
    this.processor = ctx.createScriptProcessor(4096, 1, 1)
    this.mute = ctx.createGain()
    this.mute.gain.value = 0

    this.processor.onaudioprocess = (event) => {
      if (!this.recording) return
      const input = event.inputBuffer.getChannelData(0)
      const mono = resampleTo16k(input, ctx.sampleRate)
      this.chunks.push(floatTo16BitPCM(mono))
    }

    this.source.connect(this.processor)
    this.processor.connect(this.mute)
    this.mute.connect(ctx.destination)
  }

  /**
   * Stop recording and return pcm16 LE mono @ 16 kHz as a single ArrayBuffer.
   * Empty if nothing was captured.
   */
  async stop(): Promise<ArrayBuffer> {
    this.recording = false

    // Let the last ScriptProcessor quantum flush into chunks.
    await new Promise((r) => setTimeout(r, 40))

    const pcm = this.mergeChunks()
    await this.teardownGraph()
    this.chunks = []
    return pcm
  }

  /** Abort without returning audio. */
  async discard(): Promise<void> {
    this.recording = false
    this.chunks = []
    await this.teardownGraph()
  }

  private mergeChunks(): ArrayBuffer {
    let total = 0
    for (const c of this.chunks) total += c.length
    const merged = new Int16Array(total)
    let offset = 0
    for (const c of this.chunks) {
      merged.set(c, offset)
      offset += c.length
    }
    return merged.buffer.slice(
      merged.byteOffset,
      merged.byteOffset + merged.byteLength,
    )
  }

  private async teardownGraph(): Promise<void> {
    this.processor?.disconnect()
    this.source?.disconnect()
    this.mute?.disconnect()
    this.processor = null
    this.source = null
    this.mute = null
    if (this.context) {
      try {
        await this.context.close()
      } catch {
        /* ignore */
      }
      this.context = null
    }
    this.stream?.getTracks().forEach((t) => t.stop())
    this.stream = null
  }
}
