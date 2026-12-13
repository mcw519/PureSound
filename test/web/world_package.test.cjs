const test = require("node:test");
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const reader = import("../../puresound/web/static/world-package.mjs");
const codec = import("../../puresound/web/static/vendor/fflate/fflate.mjs");
const MiB = 1024 * 1024;

async function fixture() {
  const { zipSync, strToU8 } = await codec;
  const { readScenePackage } = await reader;
  const wav = Buffer.alloc(48);
  wav.write("RIFF");
  wav.writeUInt32LE(40, 4);
  wav.write("WAVEfmt ", 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(3, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(16000, 24);
  wav.writeUInt32LE(64000, 28);
  wav.writeUInt16LE(4, 32);
  wav.writeUInt16LE(32, 34);
  wav.write("data", 36);
  wav.writeUInt32LE(4, 40);
  wav.writeFloatLE(0.125, 44);
  const scene = { sources: [{ asset_id: "voice" }, { asset_id: "voice" }] };
  const sha256 = createHash("sha256").update(wav.subarray(44)).digest("hex");
  const assets = { voice: { file: "asset-0.wav", sha256 } };
  const files = { "scene.json": strToU8(JSON.stringify({ scene, assets })), "asset-0.wav": wav };
  const read = file => readScenePackage(file, key => key);
  return { files, scene, read, zipSync };
}

test("editor imports compressed and stored clips and ignores large rendered tracks", async () => {
  const { files, scene, read, zipSync } = await fixture();
  for (const level of [0, 6]) {
    const zip = zipSync({ ...files, "aligned.wav": new Uint8Array(128) }, { level });
    // Simulate a large, irrelevant render without allocating hundreds of MiB.
    const directory = Buffer.from(zip).lastIndexOf(Buffer.from("PK\x01\x02"));
    new DataView(zip.buffer, zip.byteOffset).setUint32(directory + 24, 130 * MiB, true);
    const result = await read({ size: 70 * MiB, arrayBuffer: async () => zip });
    assert.deepEqual(result.scene, scene);
    assert.equal(result.clips.length, 1);
    assert.deepEqual(Buffer.from(result.clips[0].bytes), files["asset-0.wav"]);
  }
});

test("editor rejects oversized inputs, missing clips, and checksum mismatches", async () => {
  const { files, read, zipSync } = await fixture();
  await assert.rejects(read({ size: 256 * MiB + 1 }), /too large/);
  const parse = entries => read(new Blob([zipSync(entries)]));
  await assert.rejects(parse({ "scene.json": files["scene.json"] }), /missing/);
  await assert.rejects(parse({ ...files, "asset-0.wav": new Uint8Array(8 * MiB) }), /too large/);
  await assert.rejects(parse({ ...files, "scene.json": new Uint8Array(4 * MiB + 1) }), /too large/);
  files["asset-0.wav"][47] ^= 1;
  await assert.rejects(parse(files), /checksum/);
});
