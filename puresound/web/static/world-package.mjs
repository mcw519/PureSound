/* Extract only editor inputs. Never inflate report.json or rendered tracks. */
import { unzipSync } from "./vendor/fflate/fflate.mjs";

const MiB = 1024 * 1024;
const dryClip = /^asset-\d+\.wav$/;
const maxClip = 120 * 16000 * 4 + 4096; // mono float WAV plus header

export async function readScenePackage(file, t) {
  const tooLarge = () => new Error(t("The scene package is too large."));
  const invalid = () => new Error(t("Invalid scene package."));
  if (file.size > 256 * MiB) throw tooLarge();

  let expanded = 0;
  const names = new Set();
  const files = unzipSync(new Uint8Array(await file.arrayBuffer()), {
    filter: ({ name, size, originalSize, compression }) => {
      if (name !== "scene.json" && !dryClip.test(name)) return false;
      if (names.has(name) || (!compression && size !== originalSize)) throw invalid();
      names.add(name);
      expanded += originalSize;
      const limit = name === "scene.json" ? 4 * MiB : maxClip;
      if (names.size > 9 || originalSize > limit || expanded > 64 * MiB) throw tooLarge();
      return true;
    },
  });
  if (!files["scene.json"]) throw new Error(t("The package has no scene.json."));
  const { scene, assets } = JSON.parse(new TextDecoder().decode(files["scene.json"]));
  if (!Array.isArray(scene?.sources) || !assets) throw invalid();
  const ids = new Set(scene.sources.map(source => source.asset_id));
  if (!ids.size || ids.size > 8 || ids.size !== Object.keys(assets).length) throw invalid();

  // Verify every clip before uploading any of them.
  const clips = [];
  for (const id of ids) {
    const asset = assets[id];
    if (!Object.hasOwn(assets, id) || !dryClip.test(asset?.file)) throw invalid();
    const bytes = files[asset.file];
    if (!bytes) throw new Error(t("The package is missing {file}.", { file: asset.file }));
    const hash = await crypto.subtle.digest("SHA-256", wavData(bytes, t));
    const digest = [...new Uint8Array(hash)].map(b => b.toString(16).padStart(2, "0")).join("");
    if (digest !== asset.sha256) throw new Error(t("{file} does not match the package's checksum.", { file: asset.file }));
    clips.push({ id, name: asset.file, bytes });
  }
  return { scene, clips };
}

/* The sample bytes of a RIFF/WAVE file's data chunk. */
function wavData(bytes, t) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let position = 12; position + 8 <= bytes.length;) {
    const size = view.getUint32(position + 4, true);
    if (position + 8 + size > bytes.length) break;
    if (String.fromCharCode(...bytes.subarray(position, position + 4)) === "data") return bytes.subarray(position + 8, position + 8 + size);
    position += 8 + size + (size % 2);
  }
  throw new Error(t("A package audio file is not a valid WAV file."));
}
