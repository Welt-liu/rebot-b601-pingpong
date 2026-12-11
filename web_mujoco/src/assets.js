export async function fetchAsset(name, compressed) {
  const url = new URL(`demo/${name}`, document.baseURI);
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${name} (HTTP ${response.status})`);
  if (!compressed) return response.arrayBuffer();
  return new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

export async function loadDemo(mujoco, read, mode = 'bounce', beforeCompile) {
  const metadata = await read('config.json');
  const config = JSON.parse(new TextDecoder().decode(metadata))[mode];
  if (!config) throw new Error(`Unknown demo mode: ${mode}`);
  const [xml, actor] = await Promise.all([
    read(`${config.scene}.xml`), config.policy ? read(`${config.actor ?? mode}.bin`) : null,
  ]);
  const { FS } = mujoco;
  const directory = '/demo';
  FS.mkdir(directory);
  const files = [];
  const vfs = new mujoco.MjVFS();
  function write(name, bytes) {
    const path = `${directory}/${name}`;
    FS.writeFile(path, new Uint8Array(bytes), { canOwn: true });
    files.push(path);
  }
  try {
    // Use Emscripten's in-memory filesystem for bulk mesh data.
    for (let index = 0; index < config.meshes.length; index += 4) {
      const batch = config.meshes.slice(index, index + 4);
      const bytes = await Promise.all(batch.map((name) => read(`${name}.gzbin`, true)));
      batch.forEach((name, i) => write(name, bytes[i]));
    }
    write('scene.xml', xml);
    beforeCompile?.();
    const model = mujoco.MjModel.from_xml_path(`${directory}/scene.xml`, vfs);
    return { model, config, weights: actor && new Float32Array(actor) };
  } finally {
    vfs.delete();
    files.forEach((file) => FS.unlink(file));
    FS.rmdir(directory);
  }
}
