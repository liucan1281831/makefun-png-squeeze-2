// png-squeeze entry: write every screenshot back as the narrowest lossless PNG that holds it.
//
// Two things decide the size of a PNG: the layout and the entropy coder.
//
//   The layout. The house baseline writes every answer as RGBA with Paeth on every row, which spends four bytes a pixel
//   on a picture that holds twenty colours, and a whole alpha channel on a picture that is opaque. This entry picks the
//   colour type that holds the pixels exactly — grey when r=g=b everywhere, an indexed palette when the distinct values
//   fit in 256 (with tRNS for the alphas that are not opaque), RGB when opaque, RGBA otherwise — and keeps the smallest
//   file over several row-filter strategies, measured rather than guessed.
//
//   The coder. Node's zlib is a greedy matcher: it takes the first good match it finds. This entry also runs its own
//   optimal-parsing encoder (deflate.mjs: a shortest path over the match graph, then Huffman blocks from the path's own
//   statistics), which buys back 5 to 7 percent on the layouts zlib handles worst — full RGBA and RGB. It costs seconds,
//   so each layout gets the effort it earns and the whole run stays bounded by the input's size, never by a clock: two
//   runs of the same instance must write identical bytes.
import { deflateSync } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { decodePng, filterImage, ihdrOf, pngOf } from './png.mjs';
import { zopfliDeflate } from './deflate.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

/**
 * How hard to search, by layout. Measured on the practice set: RGBA and RGB are where zlib is weakest and the optimal
 * parse buys 6 percent; a palette of twenty colours leaves almost nothing to win and must not cost seconds.
 */
const EFFORT = {
  rgba6: { rounds: 3, maxChain: 64, niceLength: 160 },
  rgb2: { rounds: 3, maxChain: 64, niceLength: 160 },
  grey0: { rounds: 3, maxChain: 64, niceLength: 160 },
  pal3: { rounds: 1, maxChain: 32, niceLength: 96 },
};

/**
 * How much sample data the optimal parser may chew through over the whole run. The wall is 60 seconds for all eight
 * instances and the graded machine is not this one, so the search stops on a count of bytes rather than on a clock:
 * a clock-driven cut would answer differently on a slower machine, and the two runs must match byte for byte.
 */
const WORK_BUDGET = 12_000_000;

let work = 0;

/**
 * The smallest PNG this layout can write: every filter strategy tried under zlib, then the optimal parser run on the
 * best two of them, the smallest kept.
 *
 * Running the optimal parser on every strategy costs five times as much as it is worth: the strategies differ by a few
 * percent under zlib and by about the same under the optimal parse, so the two that won under zlib are where the next
 * round of effort belongs.
 *
 * Memory is the binding constraint, not time: the graded sandbox gives 512 MB and killing the process over it is an
 * abort, not an exception. So the six strategies are measured one at a time and only their compressed bytes are kept —
 * holding all six filtered copies of a 3.7 MB image would cost 22 MB before the optimal parser's own state, and the
 * parser keeps a few arrays per sample position on top of that. The two winners are rebuilt from the samples when the
 * parser runs, which costs one extra filter pass each and frees what it wrote as it goes.
 */
function bestOf(width, height, colourType, samples, bpp, extra, effort) {
  const strategies = [0, 1, 2, 3, 4, 'minsum'];
  const tried = [];
  for (const choose of strategies) {
    const raw = filterImage(samples, width, height, bpp, choose);
    const z = deflateSync(raw, { chunkSize: 32 * 1024, level: 9, strategy: 0, memLevel: 8 });
    tried.push({ choose, size: z.length, idat: new Uint8Array(z) });
  }
  tried.sort((a, b) => a.size - b.size);

  const wrap = (idat) => pngOf([
    ['IHDR', ihdrOf(width, height, colourType)],
    ...extra,
    ['IDAT', idat],
    ['IEND', new Uint8Array(0)],
  ]);

  let best = wrap(tried[0].idat);
  if (effort === null) return best;
  if (work + samples.length * 2 > WORK_BUDGET) return best;
  work += samples.length * 2;

  for (let i = 0; i < 2 && i < tried.length; i++) {
    const raw = filterImage(samples, width, height, bpp, tried[i].choose);
    const z = zopfliDeflate(raw, effort);
    const png = wrap(z);
    if (png.length < best.length) best = png;
  }
  return best;
}

function compress(rgba, width, height) {
  const n = width * height;
  let opaque = true;
  let grey = true;
  const colours = new Set();
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const r = rgba[o], g = rgba[o + 1], b = rgba[o + 2], a = rgba[o + 3];
    if (a !== 255) opaque = false;
    if (r !== g || g !== b) grey = false;
    colours.add(((r << 24) | (g << 16) | (b << 8) | a) >>> 0);
  }

  let best = null;
  const keep = (c) => {
    if (c !== null && (best === null || c.length < best.length)) best = c;
  };

  // colour type 0: one grey sample a pixel
  if (opaque && grey) {
    const s = new Uint8Array(n);
    for (let i = 0; i < n; i++) s[i] = rgba[i * 4];
    keep(bestOf(width, height, 0, s, 1, [], EFFORT.grey0));
  }

  // colour type 3: palette indices, plus tRNS for the alphas that are not 255
  if (colours.size <= 256) {
    const list = [...colours];
    const index = new Map();
    list.forEach((c, i) => index.set(c, i));
    const idx = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const o = i * 4;
      idx[i] = index.get(((rgba[o] << 24) | (rgba[o + 1] << 16) | (rgba[o + 2] << 8) | rgba[o + 3]) >>> 0);
    }
    const plte = new Uint8Array(list.length * 3);
    const alphas = new Uint8Array(list.length);
    let needTrns = false;
    for (let i = 0; i < list.length; i++) {
      const c = list[i];
      plte[i * 3] = (c >>> 24) & 255;
      plte[i * 3 + 1] = (c >>> 16) & 255;
      plte[i * 3 + 2] = (c >>> 8) & 255;
      const a = c & 255;
      alphas[i] = a;
      if (a !== 255) needTrns = true;
    }
    const parts = [['PLTE', plte]];
    if (needTrns) {
      let last = alphas.length - 1;
      while (last >= 0 && alphas[last] === 255) last--;
      parts.push(['tRNS', alphas.slice(0, last + 1)]);
    }
    keep(bestOf(width, height, 3, idx, 1, parts, EFFORT.pal3));
  }

  // colour type 2: RGB, three samples a pixel, no alpha channel to carry
  if (opaque) {
    const s = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) {
      const o = i * 4, p = i * 3;
      s[p] = rgba[o];
      s[p + 1] = rgba[o + 1];
      s[p + 2] = rgba[o + 2];
    }
    keep(bestOf(width, height, 2, s, 3, [], EFFORT.rgb2));
  }

  // colour type 6: RGBA, always valid
  keep(bestOf(width, height, 6, rgba, 4, [], EFFORT.rgba6));

  return best;
}

const ids = readdirSync(I).sort();
for (const id of ids) {
  const image = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  if (!image.ok) throw new Error(`${id}/image.png: ${image.why}`);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), compress(image.rgba, image.width, image.height));
}
