// Finds people in a photo and marks those who may lack a helmet or vest. Everything runs here.
const MAX_BYTES = 15 * 1024 * 1024;
const MAX_PIXELS = 50_000_000;
const TYPES = ["image/jpeg", "image/png", "image/webp"];
const ROW = 9; // class, score, x1, y1, x2, y2, person, helmet, vest
const [PERSON, , NO_HELMET, , NO_VEST] = [0, 1, 2, 3, 4];
const [NOT_SEEN, WORN, MISSING] = [0, 1, 2];
const LOOK = {
  missing: { colour: "#c4161c", dash: [10, 6] },
  fine: { colour: "#0b6e99", dash: [] },
  unknown: { colour: "#5c6470", dash: [2, 5] },
};

const file = document.querySelector("#file");
const sample = document.querySelector("#sample");
const status = document.querySelector("#status");
const canvas = document.querySelector("#picture");
const people = document.querySelector("#people");
const legend = document.querySelector("#legend");

function say(text, error = false) {
  status.textContent = text;
  status.classList.toggle("error", error);
}

async function load(path) {
  const answer = await fetch(path);
  if (!answer.ok) throw new Error(`${path}: ${answer.status}`);
  return answer;
}

async function start() {
  const runtime = new URL("runtime/ort-wasm-simd-threaded", document.baseURI).href;
  ort.env.wasm.wasmPaths = { mjs: `${runtime}.js`, wasm: `${runtime}.wasm` };
  // Browsers allow several threads only if the server sends two special headers; plain hosts do not.
  ort.env.wasm.numThreads = crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const settings = await (await load("settings.json")).json();
  const model = await (await load("detector.onnx")).arrayBuffer();
  const session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  const code = await WebAssembly.instantiate(await (await load("boxes.wasm")).arrayBuffer());
  return { settings, session, boxes: code.instance.exports };
}

// The detector expects blue, green, red from 0 to 255 and grey below or beside the photo.
function prepare(image, size) {
  const ratio = Math.min(size / image.width, size / image.height);
  const small = new OffscreenCanvas(size, size);
  const pen = small.getContext("2d", { willReadFrequently: true });
  pen.fillStyle = "rgb(114, 114, 114)";
  pen.fillRect(0, 0, size, size);
  pen.imageSmoothingQuality = "high";
  const width = Math.max(1, Math.trunc(image.width * ratio));
  const height = Math.max(1, Math.trunc(image.height * ratio));
  pen.drawImage(image, 0, 0, width, height);
  const { data } = pen.getImageData(0, 0, size, size);
  const input = new Float32Array(3 * size * size);
  for (let i = 0; i < size * size; i += 1) {
    for (let c = 0; c < 3; c += 1) input[c * size * size + i] = data[4 * i + 2 - c];
  }
  return { input, ratio };
}

async function detect({ settings, session, boxes }, image) {
  const { size, overlap, same_head: sameHead, limits } = settings;
  const { input, ratio } = prepare(image, size);
  const tensor = new ort.Tensor("float32", input, [1, 3, size, size]);
  const result = await session.run({ [session.inputNames[0]]: tensor });
  const { data, dims } = result[session.outputNames[0]];
  new Float32Array(boxes.memory.buffer, boxes.input(), data.length).set(data);
  new Float32Array(boxes.memory.buffer, boxes.limits(), limits.length).set(limits);
  const count = boxes.find(dims[1], image.width, image.height, ratio, overlap, sameHead);
  if (count < 0) throw new Error("the box code refused its input");
  const rows = new Float32Array(boxes.memory.buffer, boxes.output(), count * ROW);
  return Array.from({ length: count }, (_, i) => {
    const [label, score, x1, y1, x2, y2, person, helmet, vest] = rows.slice(i * ROW, (i + 1) * ROW);
    return { label, score, x1, y1, x2, y2, person, helmet, vest };
  });
}

// One entry per person, and one per warning that belongs to no person found.
function describe(found) {
  const say = (state, thing) =>
    ({ [NOT_SEEN]: `${thing}: could not tell`, [WORN]: `${thing} seen`, [MISSING]: `possibly no ${thing}` })[state];
  const entries = [];
  for (const box of found) {
    if (box.label === PERSON) {
      const states = [box.helmet, box.vest];
      const kind = states.includes(MISSING) ? "missing" : states.includes(NOT_SEEN) ? "unknown" : "fine";
      entries.push({ box, kind, text: `${say(box.helmet, "helmet")}, ${say(box.vest, "vest")}` });
    } else if (box.person < 0 && (box.label === NO_HELMET || box.label === NO_VEST)) {
      const thing = box.label === NO_HELMET ? "helmet" : "vest";
      entries.push({ box, kind: "missing", text: `possibly no ${thing} (whole person not found)` });
    }
  }
  return entries.sort((a, b) => a.box.x1 - b.box.x1);
}

function draw(image, entries) {
  const shrink = Math.min(1, 1600 / Math.max(image.width, image.height));
  canvas.width = Math.round(image.width * shrink);
  canvas.height = Math.round(image.height * shrink);
  const pen = canvas.getContext("2d");
  pen.drawImage(image, 0, 0, canvas.width, canvas.height);
  const unit = Math.max(1, canvas.width / 800);
  pen.font = `bold ${16 * unit}px system-ui, sans-serif`;
  entries.forEach(({ box, kind }, index) => {
    const { colour, dash } = LOOK[kind];
    const [x, y] = [box.x1 * shrink, box.y1 * shrink];
    pen.strokeStyle = colour;
    pen.lineWidth = 3 * unit;
    pen.setLineDash(dash.map((part) => part * unit));
    pen.strokeRect(x, y, (box.x2 - box.x1) * shrink, (box.y2 - box.y1) * shrink);
    const number = String(index + 1);
    pen.fillStyle = colour;
    pen.fillRect(x, y, pen.measureText(number).width + 10 * unit, 21 * unit);
    pen.fillStyle = "#fff";
    pen.fillText(number, x + 5 * unit, y + 16 * unit);
  });
  canvas.hidden = false;
  legend.hidden = false;
}

function clear() {
  canvas.hidden = true;
  legend.hidden = true;
  people.replaceChildren();
}

async function check(parts, picture) {
  clear();
  if (!TYPES.includes(picture.type)) return say("Please choose a JPEG, PNG or WebP photo.", true);
  if (picture.size > MAX_BYTES) return say("This file is larger than 15 MB.", true);
  let image;
  try {
    image = await createImageBitmap(picture);
  } catch {
    return say("This file could not be read as a photo.", true);
  }
  try {
    if (image.width * image.height > MAX_PIXELS) return say("This photo has more than 50 million pixels.", true);
    say("Looking…");
    const begin = performance.now();
    const found = await detect(parts, image);
    const seconds = ((performance.now() - begin) / 1000).toFixed(2);
    const entries = describe(found);
    draw(image, entries);
    for (const { kind, text } of entries) {
      const item = document.createElement("li");
      item.className = kind;
      item.textContent = text;
      people.append(item);
    }
    const warnings = entries.filter(({ kind }) => kind === "missing").length;
    const summary = entries.length === 0 ? "Nobody found. People may still be in the photo."
      : `${warnings} of ${entries.length} marked for a person to check.`;
    say(`${summary} (${seconds} s)`);
    canvas.dataset.found = JSON.stringify(found);
  } finally {
    image.close();
  }
}

try {
  const parts = await start();
  const lock = (locked) => { file.disabled = locked; sample.disabled = locked; };
  const run = async (picture) => {
    lock(true);
    try {
      await check(parts, await picture());
    } catch (error) {
      console.error(error);
      say("Something went wrong with this photo.", true);
    } finally {
      lock(false);
    }
  };
  lock(false);
  say("Ready.");
  file.addEventListener("change", () => file.files.length && run(() => file.files[0]));
  sample.addEventListener("click", async () => {
    file.value = "";
    await run(async () => (await load("sample.jpg")).blob());
    sample.focus(); // a disabled button loses the focus
  });
} catch (error) {
  console.error(error);
  say("The model could not be loaded.", true);
}
