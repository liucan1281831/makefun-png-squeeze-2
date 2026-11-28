// L4: same zopfli-style encoder, but budgeted. Work is bounded by the input's size, never by reading a clock, so two
// runs of the same instance write identical bytes.
//
// Two changes from the unbudgeted version, both measured:
//   - the match search keeps fewer candidates (the tail of a hash chain rarely beats the head),
//   - the parse rounds are chosen per colour layout: the layouts zlib compresses worst (RGBA, RGB) are where more
//     rounds pay, the ones it already handles (palette, small grey) are not worth the seconds.
import {
  BitWriter, adler32, huffmanLengths, canonicalCodes, lengthCode, distCode, CL_ORDER,
  LENGTH_SYMBOLS, DIST_SYMBOLS,
} from './deflate-core.mjs';

const WINDOW = 32768;
const MIN_MATCH = 3;
const MAX_MATCH = 258;

/**
 * LZ77 matches for every position: candidate (length, dist) pairs with strictly increasing length.
 * `maxChain` bounds how many chain nodes are walked; `niceLength` stops early once a match that long is found.
 *
 * The matches are held in two flat Int32Arrays, not one small array per position. A filtered screenshot is over three
 * million bytes and the graded sandbox gives 512 MB: a per-position array costs a pointer plus a heap object for every
 * position whether or not it holds a match, which runs to far more than the data itself and aborts the run. A flat
 * table costs 8 bytes a position whatever the picture holds. `at` is where each position's run of pairs begins, and the
 * run ends where the next position's begins; positions with no match share the next one's start, so an empty run is a
 * zero-length slice. `lengths`/`dists` keep the old shape for the parser's readers.
 */
function findMatches(data, maxChain, niceLength) {
  const n = data.length;
  const head = new Int32Array(1 << 16).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const at = new Int32Array(n + 1);
  let mLen = new Int32Array(1024);
  let mDist = new Int32Array(1024);
  let used = 0;

  for (let i = 0; i < n; i++) {
    at[i] = used;
    if (i + MIN_MATCH <= n) {
      const h = H(i, data);
      let j = head[h];
      let chain = 0;
      let bestLen = MIN_MATCH - 1;
      const maxLenAll = Math.min(MAX_MATCH, n - i);
      while (j >= 0 && chain < maxChain && i - j <= WINDOW) {
        if (data[j + bestLen] === data[i + bestLen]) {
          let len = 0;
          while (len < maxLenAll && data[j + len] === data[i + len]) len++;
          if (len > bestLen) {
            if (used === mLen.length) {
              const nLen = new Int32Array(used * 2); nLen.set(mLen); mLen = nLen;
              const nDist = new Int32Array(used * 2); nDist.set(mDist); mDist = nDist;
            }
            mLen[used] = len;
            mDist[used] = i - j;
            used++;
            bestLen = len;
            if (len >= niceLength || len >= maxLenAll) break;
          }
        }
        j = prev[j];
        chain++;
      }
      prev[i] = head[h];
      head[h] = i;
    }
  }
  at[n] = used;
  return { at, lengths: mLen.subarray(0, used), dists: mDist.subarray(0, used) };
}

function H(i, data) {
  return ((data[i] << 10) ^ (data[i + 1] << 5) ^ data[i + 2]) & 0xffff;
}

/**
 * The (length, dist) pairs a position owns, as a view on the flat table. `k < pairs.length` reads
 * `lengths[begin + k]` and `dists[begin + k]`.
 */
function pairsAt(matches, i) {
  const begin = matches.at[i];
  const end = matches.at[i + 1];
  return { begin, count: end - begin };
}

function initialPrices() {
  const litlen = new Float64Array(286);
  const dist = new Float64Array(30);
  for (let i = 0; i < 144; i++) litlen[i] = 8;
  for (let i = 144; i < 256; i++) litlen[i] = 9;
  for (let i = 256; i < 280; i++) litlen[i] = 7;
  for (let i = 280; i < 286; i++) litlen[i] = 8;
  dist.fill(5);
  return { litlen, dist };
}

/**
 * The cheapest path through the match graph under `prices`. For each match it offers the longest length this distance
 * reaches, plus one length in each cheaper symbol band (the longest that band allows), which is where a shorter match
 * can still win.
 */
function optimalParse(data, matches, prices) {
  const n = data.length;
  const cost = new Float64Array(n + 1).fill(Infinity);
  const fromLen = new Int32Array(n + 1);
  const fromDist = new Int32Array(n + 1);
  const isLit = new Uint8Array(n + 1);
  cost[0] = 0;

  for (let i = 0; i < n; i++) {
    const c = cost[i];
    if (c === Infinity) continue;

    const litCost = c + prices.litlen[data[i]];
    if (litCost < cost[i + 1]) {
      cost[i + 1] = litCost;
      isLit[i + 1] = 1;
      fromLen[i + 1] = 0;
      fromDist[i + 1] = 0;
    }

    const { begin, count } = pairsAt(matches, i);
    if (count === 0) continue;

    for (let k = 0; k < count; k++) {
      const len = matches.lengths[begin + k];
      const d = matches.dists[begin + k];
      const lc = lengthCode(len);
      const dc = distCode(d);
      const base = c + prices.dist[dc[0]] + dc[1];

      const tLong = i + len;
      const longCost = base + prices.litlen[257 + lc[0]] + lc[1];
      if (longCost < cost[tLong]) {
        cost[tLong] = longCost;
        fromLen[tLong] = len;
        fromDist[tLong] = d;
        isLit[tLong] = 0;
      }

      for (let s = lc[0] - 1; s >= 0; s--) {
        const baseLen = LENGTH_SYMBOLS[s][0];
        const extra = LENGTH_SYMBOLS[s][1];
        const bandMax = baseLen + ((1 << extra) - 1);
        const sLen = Math.min(len - 1, bandMax);
        if (sLen < MIN_MATCH) break;
        const sc = base + prices.litlen[257 + s] + extra;
        const tgt = i + sLen;
        if (sc < cost[tgt]) {
          cost[tgt] = sc;
          fromLen[tgt] = sLen;
          fromDist[tgt] = d;
          isLit[tgt] = 0;
        }
      }
    }
  }

  const out = [];
  let p = n;
  while (p > 0) {
    if (isLit[p]) { out.push({ lit: data[p - 1] }); p -= 1; }
    else { out.push({ len: fromLen[p], dist: fromDist[p] }); p -= fromLen[p]; }
  }
  out.reverse();
  return out;
}

function statsOf(parse) {
  const litlen = new Float64Array(286);
  const dist = new Float64Array(30);
  for (const s of parse) {
    if (s.lit !== undefined) litlen[s.lit]++;
    else { litlen[257 + lengthCode(s.len)[0]]++; dist[distCode(s.dist)[0]]++; }
  }
  litlen[256]++;
  return { litlen, dist };
}

function sums(a) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; }

function pricesOf(stats, prev) {
  const lt = sums(stats.litlen) || 1;
  const dt = sums(stats.dist) || 1;
  const litlen = new Float64Array(286);
  const dist = new Float64Array(30);
  for (let i = 0; i < 286; i++) {
    const f = stats.litlen[i];
    const p = f > 0 ? Math.max(1, -Math.log2(f / lt)) : 15;
    litlen[i] = (p + prev.litlen[i]) / 2;
  }
  for (let i = 0; i < 30; i++) {
    const f = stats.dist[i];
    const p = f > 0 ? Math.max(1, -Math.log2(f / dt)) : 15;
    dist[i] = (p + prev.dist[i]) / 2;
  }
  return { litlen, dist };
}

function parseBits(parse) {
  const stats = statsOf(parse);
  const ll = huffmanLengths(stats.litlen, 15);
  const dl = huffmanLengths(stats.dist, 15);
  let bits = 0;
  for (const s of parse) {
    if (s.lit !== undefined) bits += ll[s.lit] || 8;
    else {
      const [lsym, lextra] = lengthCode(s.len);
      const [dsym, dextra] = distCode(s.dist);
      bits += (ll[257 + lsym] || 8) + lextra + (dl[dsym] || 5) + dextra;
    }
  }
  bits += ll[256] || 7;
  return bits;
}

function writeBlock(bw, parse, final) {
  const stats = statsOf(parse);
  const litlenLengths = huffmanLengths(stats.litlen, 15);
  const distLengths = huffmanLengths(stats.dist, 15);
  const litlenCodes = canonicalCodes(litlenLengths);
  const distCodes = canonicalCodes(distLengths);

  const all = [];
  for (let i = 0; i < 286; i++) all.push(litlenLengths[i]);
  for (let i = 0; i < 30; i++) all.push(distLengths[i]);
  const seq = [];
  let i = 0;
  while (i < all.length) {
    const v = all[i];
    let run = 1;
    while (i + run < all.length && all[i + run] === v) run++;
    if (v === 0) {
      let left = run;
      while (left >= 11) { const c = Math.min(138, left); seq.push([18, c - 11, 7]); left -= c; }
      if (left >= 3) { seq.push([17, left - 3, 3]); left = 0; }
      while (left-- > 0) seq.push([0, 0, 0]);
    } else {
      seq.push([v, 0, 0]);
      let left = run - 1;
      while (left >= 3) { const c = Math.min(6, left); seq.push([16, c - 3, 2]); left -= c; }
      while (left-- > 0) seq.push([v, 0, 0]);
    }
    i += run;
  }

  const clFreq = new Float64Array(19);
  for (const [s] of seq) clFreq[s]++;
  const clLengths = huffmanLengths(clFreq, 7);
  const clCodes = canonicalCodes(clLengths);
  let hclen = 19;
  while (hclen > 4 && clLengths[CL_ORDER[hclen - 1]] === 0) hclen--;

  bw.bits(final ? 1 : 0, 1);
  bw.bits(2, 2);
  bw.bits(286 - 257, 5);
  bw.bits(30 - 1, 5);
  bw.bits(hclen - 4, 4);
  for (let k = 0; k < hclen; k++) bw.bits(clLengths[CL_ORDER[k]], 3);
  for (const [sym, extra, ebits] of seq) {
    bw.code(clCodes[sym], clLengths[sym]);
    if (ebits) bw.bits(extra, ebits);
  }

  for (const s of parse) {
    if (s.lit !== undefined) {
      bw.code(litlenCodes[s.lit], litlenLengths[s.lit]);
    } else {
      const [lsym, lextra, lval] = lengthCode(s.len);
      bw.code(litlenCodes[257 + lsym], litlenLengths[257 + lsym]);
      if (lextra) bw.bits(lval, lextra);
      const [dsym, dextra, dval] = distCode(s.dist);
      bw.code(distCodes[dsym], distLengths[dsym]);
      if (dextra) bw.bits(dval, dextra);
    }
  }
  bw.code(litlenCodes[256], litlenLengths[256]);
}

/**
 * Compress `data` into a zlib stream. `rounds` and `maxChain` control the work; both are fixed numbers chosen by the
 * caller from the input's size and layout, so the same input always produces the same bytes.
 */
export function zopfliDeflate(data, { rounds = 3, blockSize = 1 << 19, maxChain = 48, niceLength = 128 } = {}) {
  const bw = new BitWriter(Math.max(1 << 16, (data.length >> 2) + 4096));
  bw.bits(0x78, 8);
  bw.bits(0xda, 8);

  const starts = [];
  if (data.length === 0) starts.push([0, 0]);
  else for (let s = 0; s < data.length; s += blockSize) starts.push([s, Math.min(s + blockSize, data.length)]);

  for (let bi = 0; bi < starts.length; bi++) {
    const [start, end] = starts[bi];
    const chunk = data.subarray(start, end);
    const final = bi === starts.length - 1;
    if (chunk.length === 0) {
      bw.bits(final ? 1 : 0, 1);
      bw.bits(1, 2);
      bw.code(0, 7);
      continue;
    }
    const matches = findMatches(chunk, maxChain, niceLength);
    let prices = initialPrices();
    let parse = optimalParse(chunk, matches, prices);
    let bestBits = parseBits(parse);
    for (let r = 0; r < rounds; r++) {
      prices = pricesOf(statsOf(parse), prices);
      const next = optimalParse(chunk, matches, prices);
      const bits = parseBits(next);
      if (bits < bestBits) { bestBits = bits; parse = next; }
    }
    writeBlock(bw, parse, final);
  }

  const body = bw.finish();
  const ad = adler32(data);
  const out = new Uint8Array(body.length + 4);
  out.set(body);
  new DataView(out.buffer, out.byteOffset, out.byteLength).setUint32(body.length, ad, false);
  return out;
}

export { findMatches, optimalParse };
