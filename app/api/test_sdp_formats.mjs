import undici from "undici"
import { readFileSync } from "fs"

const { ProxyAgent, fetch, FormData, File, Blob } = undici

const env = readFileSync("/home/martin/projects/support_agent/app/api/.env", "utf8")
const key = env
  .split("\n")
  .find((l) => l.startsWith("OPENAI_API_TOKEN="))
  ?.split("=", 2)[1]
  ?.trim()
if (!key) throw new Error("no OPENAI_API_TOKEN")

const agent = new ProxyAgent(process.env.HTTP_PROXY || "http://127.0.0.1:1085")

const sdpLF = `v=0
o=- 423242142 2 IN IP4 127.0.0.1
s=-
t=0 0
a=group:BUNDLE 0
a=extmap-allow-mixed
a=msid-semantic: WMS
m=audio 9 UDP/TLS/RTP/SAVPF 111 63 9 0 8 13 110 126
c=IN IP4 0.0.0.0
a=rtcp:9 IN IP4 0.0.0.0
a=ice-ufrag:AbCd
a=ice-pwd:abcdefghijklmnopqrstuvwx
a=ice-options:trickle
a=fingerprint:sha-256 00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF
a=setup:actpass
a=mid:0
a=sendrecv
a=msid:stream track
a=rtcp-mux
a=rtpmap:111 opus/48000/2
a=rtcp-fb:111 transport-cc
a=fmtp:111 minptime=10;useinbandfec=1
`
const sdp = sdpLF.replace(/\n/g, "\r\n")
const session = JSON.stringify({
  type: "realtime",
  model: "gpt-realtime-2.1-mini",
  audio: { output: { voice: "alloy" } },
})

async function tryOne(name, init) {
  try {
    const res = await fetch("https://api.openai.com/v1/realtime/calls", {
      ...init,
      dispatcher: agent,
    })
    const text = await res.text()
    console.log(
      name,
      res.status,
      text.slice(0, 180).replace(/\r/g, "\\r").replace(/\n/g, "\\n"),
    )
  } catch (e) {
    console.log(name, "ERR", e instanceof Error ? e.message : e)
  }
}

await tryOne("raw-sdp", {
  method: "POST",
  headers: {
    Authorization: `Bearer ${key}`,
    "Content-Type": "application/sdp",
    Accept: "application/sdp",
  },
  body: sdp,
})

const fd = new FormData()
if (File) {
  fd.set("sdp", new File([sdp], "offer.sdp", { type: "application/sdp" }))
  fd.set(
    "session",
    new File([session], "session.json", { type: "application/json" }),
  )
} else {
  fd.set("sdp", new Blob([sdp], { type: "application/sdp" }))
  fd.set("session", new Blob([session], { type: "application/json" }))
}
await tryOne("formdata-file", {
  method: "POST",
  headers: {
    Authorization: `Bearer ${key}`,
    Accept: "application/sdp",
  },
  body: fd,
})

const boundary = "----ssTestBoundary"
const body =
  `--${boundary}\r\n` +
  `Content-Disposition: form-data; name="sdp"\r\n` +
  `Content-Type: application/sdp\r\n\r\n` +
  sdp +
  `\r\n` +
  `--${boundary}\r\n` +
  `Content-Disposition: form-data; name="session"\r\n` +
  `Content-Type: application/json\r\n\r\n` +
  session +
  `\r\n` +
  `--${boundary}--\r\n`

await tryOne("manual-multipart", {
  method: "POST",
  headers: {
    Authorization: `Bearer ${key}`,
    Accept: "application/sdp",
    "Content-Type": `multipart/form-data; boundary=${boundary}`,
  },
  body: Buffer.from(body, "utf8"),
})
