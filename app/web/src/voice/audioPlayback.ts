/**
 * Continuous pcm16 playback via a pull-driven ScriptProcessor + ring buffer.
 * Avoids BufferSource gaps (silence/noise between scheduled chunks) by always
 * outputting a steady stream; underruns are clean zeros until more data arrives.
 */

const PREBUFFER_SEC = 0.45
const RING_SEC = 12

export class AudioPlayback {
  private context: AudioContext | null = null
  private processor: ScriptProcessorNode | null = null
  private gain: GainNode | null = null
  private sampleRate = 24000
  private playing = false
  private primed = false
  private ended = false
  /** Leftover odd byte from previous WS frame. */
  private oddByte: number | null = null
  /** Float32 PCM ring (mono), write=producer, read=audio thread. */
  private ring: Float32Array | null = null
  private writePos = 0
  private readPos = 0
  private buffered = 0

  start(sampleRate = 24000): void {
    void this.stop()
    this.sampleRate = sampleRate
    this.playing = true
    this.primed = false
    this.ended = false
    this.oddByte = null
    this.writePos = 0
    this.readPos = 0
    this.buffered = 0

    // Context at device rate; we resample from TTS rate → context rate in enqueue/process.
    this.context = new AudioContext()
    const ctx = this.context
    const ringLen = Math.max(1, Math.floor(sampleRate * RING_SEC))
    this.ring = new Float32Array(ringLen)

    this.gain = ctx.createGain()
    this.gain.gain.value = 1
    this.gain.connect(ctx.destination)

    // 1 in / 1 out — 0-input ScriptProcessor is flaky in some browsers and can
    // leave garbage in the output buffer between underruns.
    this.processor = ctx.createScriptProcessor(4096, 1, 1)
    this.processor.onaudioprocess = (event) => {
      this.pull(event.outputBuffer.getChannelData(0), ctx.sampleRate)
    }
    // Drive the processor with silence so the callback keeps firing.
    const silence = ctx.createGain()
    silence.gain.value = 0
    const osc = ctx.createOscillator()
    osc.connect(silence)
    silence.connect(this.processor)
    osc.start()
    this.processor.connect(this.gain)
  }

  enqueue(pcm: ArrayBuffer): void {
    if (!this.playing || !this.ring || pcm.byteLength === 0) return

    const bytes = new Uint8Array(pcm)
    let offset = 0
    const samples: number[] = []

    if (this.oddByte !== null) {
      if (bytes.length === 0) return
      const lo = this.oddByte
      const hi = bytes[0]!
      this.oddByte = null
      offset = 1
      let s = (hi << 8) | lo
      if (s >= 0x8000) s -= 0x10000
      samples.push(s / 32768)
    }

    const remaining = bytes.length - offset
    const even = remaining - (remaining % 2)
    for (let i = 0; i < even; i += 2) {
      let s = bytes[offset + i]! | (bytes[offset + i + 1]! << 8)
      if (s >= 0x8000) s -= 0x10000
      samples.push(s / 32768)
    }
    if (remaining % 2 === 1) {
      this.oddByte = bytes[offset + even]!
    }

    if (samples.length === 0) return
    this.writeFloats(samples)

    if (!this.primed) {
      const need = Math.floor(this.sampleRate * PREBUFFER_SEC)
      if (this.buffered >= need) {
        this.primed = true
        if (this.context?.state === "suspended") {
          void this.context.resume()
        }
      }
    }
  }

  /** Mark end of stream; after ring drains, output stays silent. */
  flush(): void {
    this.ended = true
    // Consume stray odd byte as silence (drop incomplete sample)
    this.oddByte = null
    if (!this.primed && this.buffered > 0) {
      this.primed = true
      if (this.context?.state === "suspended") {
        void this.context.resume()
      }
    }
  }

  async stop(): Promise<void> {
    this.playing = false
    this.primed = false
    this.ended = false
    this.oddByte = null
    this.buffered = 0
    this.writePos = 0
    this.readPos = 0
    this.ring = null

    if (this.processor) {
      this.processor.onaudioprocess = null
      try {
        this.processor.disconnect()
      } catch {
        /* ignore */
      }
      this.processor = null
    }
    if (this.gain) {
      try {
        this.gain.disconnect()
      } catch {
        /* ignore */
      }
      this.gain = null
    }
    if (this.context) {
      try {
        await this.context.close()
      } catch {
        /* ignore */
      }
      this.context = null
    }
  }

  get isPlaying(): boolean {
    return this.playing
  }

  private writeFloats(samples: number[]): void {
    const ring = this.ring
    if (!ring) return
    for (const s of samples) {
      if (this.buffered >= ring.length) {
        // Drop oldest sample to keep live
        this.readPos = (this.readPos + 1) % ring.length
        this.buffered--
      }
      ring[this.writePos] = s
      this.writePos = (this.writePos + 1) % ring.length
      this.buffered++
    }
  }

  /**
   * Pull outputRate samples, resampling linearly from the TTS-rate ring.
   * Before primed (or on underrun): write zeros — never leave stale buffer noise.
   */
  private pull(out: Float32Array, outputRate: number): void {
    out.fill(0)
    if (!this.playing || !this.ring || !this.primed) return

    const ratio = this.sampleRate / outputRate
    const ring = this.ring
    let phase = 0
    let read = this.readPos
    let left = this.buffered

    for (let i = 0; i < out.length; i++) {
      if (left < 1) {
        this.readPos = read
        this.buffered = left
        return
      }
      out[i] = ring[read]!
      phase += ratio
      const step = Math.floor(phase)
      if (step > 0) {
        phase -= step
        const advance = Math.min(step, left)
        read = (read + advance) % ring.length
        left -= advance
      }
    }
    this.readPos = read
    this.buffered = left
  }
}
