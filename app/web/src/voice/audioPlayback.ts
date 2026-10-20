/**
 * Continuous pcm16 playback via a pull-driven ScriptProcessor + ring buffer.
 *
 * Hardening vs "creep" / stretch:
 * - Persist fractional resample phase across audio callbacks (was reset → drift).
 * - Larger prebuffer before starting; re-buffer after underrun (don't play thin).
 * - Underruns are clean zeros — never stretch samples to fill time.
 */

const PREBUFFER_SEC = 0.28
const REBUFFER_SEC = 0.2
const RING_SEC = 16

export class AudioPlayback {
  private context: AudioContext | null = null
  private processor: ScriptProcessorNode | null = null
  private gain: GainNode | null = null
  private driveOsc: OscillatorNode | null = null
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
  /** Fractional source-sample phase for rate conversion (0..1). */
  private readPhase = 0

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
    this.readPhase = 0

    // Context at device rate; we resample from TTS rate → context rate in pull.
    this.context = new AudioContext()
    const ctx = this.context
    const ringLen = Math.max(1, Math.floor(sampleRate * RING_SEC))
    this.ring = new Float32Array(ringLen)

    this.gain = ctx.createGain()
    this.gain.gain.value = 1
    this.gain.connect(ctx.destination)

    // 1 in / 1 out — 0-input ScriptProcessor is flaky in some browsers.
    this.processor = ctx.createScriptProcessor(4096, 1, 1)
    this.processor.onaudioprocess = (event) => {
      this.pull(event.outputBuffer.getChannelData(0), ctx.sampleRate)
    }
    // Drive the processor with silence so the callback keeps firing.
    const silence = ctx.createGain()
    silence.gain.value = 0
    this.driveOsc = ctx.createOscillator()
    this.driveOsc.connect(silence)
    silence.connect(this.processor)
    this.driveOsc.start()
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
      const need = Math.floor(
        this.sampleRate * (this.ended ? REBUFFER_SEC : PREBUFFER_SEC),
      )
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
    this.readPhase = 0
    this.ring = null

    if (this.driveOsc) {
      try {
        this.driveOsc.stop()
        this.driveOsc.disconnect()
      } catch {
        /* ignore */
      }
      this.driveOsc = null
    }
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
        this.readPhase = 0
      }
      ring[this.writePos] = s
      this.writePos = (this.writePos + 1) % ring.length
      this.buffered++
    }
  }

  /**
   * Pull outputRate samples, resampling linearly from the TTS-rate ring.
   * Before primed (or on underrun): write zeros — never stretch to fill.
   */
  private pull(out: Float32Array, outputRate: number): void {
    out.fill(0)
    if (!this.playing || !this.ring || !this.primed) return

    const ratio = this.sampleRate / outputRate
    const ring = this.ring
    let phase = this.readPhase
    let read = this.readPos
    let left = this.buffered
    let underrun = false

    for (let i = 0; i < out.length; i++) {
      if (left < 1) {
        underrun = true
        break
      }
      const next = (read + 1) % ring.length
      const a = ring[read]!
      // If only one sample left, no interp neighbor — use a.
      const b = left >= 2 ? ring[next]! : a
      out[i] = a + (b - a) * phase

      phase += ratio
      while (phase >= 1 && left >= 1) {
        phase -= 1
        read = (read + 1) % ring.length
        left -= 1
      }
    }

    this.readPos = read
    this.buffered = left
    this.readPhase = phase < 1 ? phase : 0

    // After underrun mid-stream, pause until we rebuffer — avoids speed creep.
    if (underrun && !this.ended) {
      this.primed = false
      this.readPhase = 0
    }
  }
}
