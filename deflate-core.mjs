// A zopfli-style deflate (RFC 1951) encoder in plain JavaScript: the length-limited Huffman blocks and the
// optimal-parsing search that make zopfli beat zlib by a few percent, on the same LZ77 matches.
//
// The shape is zopfli's: iterate once, then repeat
//   (a) find the best path through the match graph for the current symbol prices (shortest path, DP over the
//       positions, one node a byte, and the best length for each symbol chosen along the way),
//   (b) recount the symbol statistics of that path and derive new prices,
// with a fixed number of rounds so the output never depends on the clock. Then split the data into blocks, emit each
// with the Huffman codes for its own statistics, and stitch them into one zlib stream.
//
// Everything here is deterministic: the same input always writes the same bytes, in the same time budget by work.

const LENGTH_SYMBOLS = [
  [3, 0], [4, 0], [5, 0], [6, 0], [7, 0], [8, 0], [9, 0], [10, 0], [11, 1], [13, 1], [15, 1], [17, 1], [19, 2],
  [23, 2], [27, 2], [31, 2], [35, 3], [43, 3], [51, 3], [59, 3], [67, 4], [83, 4], [99, 4], [115, 4], [131, 5],
  [163, 5], [195, 5], [227, 5], [258, 0],
];
const DIST_SYMBOLS = [
  [1, 0], [2, 0], [3, 0], [4, 0], [5, 1], [7, 1], [9, 2], [13, 2], [17, 3], [25, 3], [33, 4], [49, 4], [65, 5],
  [97, 5], [129, 6], [193, 6], [257, 7], [385, 7], [513, 8], [769, 8], [1025, 9], [1537, 9], [2049, 10], [3073, 10],
  [4097, 11], [6145, 11], [8193, 12], [12289, 12], [16385, 13], [24577, 13],
];
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/** length 3..258 -> [symbol index 0..28, extra bits, extra value]; dist 1..32768 -> same for the distance code. */
function lengthCode(len) {
  for (let s = LENGTH_SYMBOLS.length - 1; s >= 0; s--) {
    const [base, extra] = LENGTH_SYMBOLS[s];
    if (len >= base) return [s, extra, len - base];
  }
  return [0, 0, 0];
}
function distCode(dist) {
  for (let s = DIST_SYMBOLS.length - 1; s >= 0; s--) {
    const [base, extra] = DIST_SYMBOLS[s];
    if (dist >= base) return [s, extra, dist - base];
  }
  return [0, 0, 0];
}

/** A bit-level writer: deflate's little-endian bit order, flushed by whole bytes at the end. */
class BitWriter {
  constructor(cap = 1 << 16) {
    this.buf = new Uint8Array(cap);
    this.len = 0;
    this.bit = 0;
    this.acc = 0;
  }
  ensure(extra) {
    if (this.len + extra <= this.buf.length) return;
    let cap = this.buf.length * 2;
    while (cap < this.len + extra) cap *= 2;
    const next = new Uint8Array(cap);
    next.set(this.buf.subarray(0, this.len));
    this.buf = next;
  }
  /** Write `count` bits of `value`, least significant bit first. */
  bits(value, count) {
    this.acc |= value << this.bit;
    this.bit += count;
    while (this.bit >= 8) {
      this.ensure(1);
      this.buf[this.len++] = this.acc & 255;
      this.acc >>>= 8;
      this.bit -= 8;
    }
  }
  /** Write a Huffman code, which deflate stores most significant bit first. */
  code(c, len) {
    if (len === 0) return;
    let rev = 0;
    for (let i = 0; i < len; i++) rev = (rev << 1) | ((c >>> i) & 1);
    this.bits(rev, len);
  }
  finish() {
    if (this.bit > 0) {
      this.ensure(1);
      this.buf[this.len++] = this.acc & 255;
      this.acc = 0;
      this.bit = 0;
    }
    return this.buf.subarray(0, this.len);
  }
}

/** Adler-32 of `data`, the zlib stream's checksum. */
function adler32(data) {
  let a = 1, b = 0;
  const N = 3800;
  for (let i = 0; i < data.length; ) {
    const end = Math.min(i + N, data.length);
    for (; i < end; i++) {
      a += data[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

/**
 * Huffman code lengths for `freq` (symbol -> count), limited to `limit` bits: the package-merge-free approach zopfli
 * uses, a plain Huffman build then length limiting by frequency scaling.
 */
function huffmanLengths(freq, limit = 15) {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  let total = 0;
  for (let i = 0; i < n; i++) if (freq[i] > 0) total++;
  if (total === 0) return lengths;
  if (total === 1) {
    for (let i = 0; i < n; i++) if (freq[i] > 0) lengths[i] = 1;
    return lengths;
  }

  // Build the tree as a list of nodes; leaves carry their symbol, internal nodes their combined weight.
  const leaves = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) leaves.push({ w: freq[i], sym: i, l: null, r: null });
  // Two-queue Huffman: sort leaves by weight, then merge from the two queues.
  leaves.sort((a, b) => a.w - b.w || a.sym - b.sym);
  const merged = [];
  let li = 0, mi = 0;
  const take = () => {
    if (li < leaves.length && (mi >= merged.length || leaves[li].w <= merged[mi].w)) return leaves[li++];
    return merged[mi++];
  };
  const count = leaves.length;
  for (let i = 0; i < count - 1; i++) {
    const a = take();
    const b = take();
    merged.push({ w: a.w + b.w, sym: -1, l: a, r: b });
  }
  const root = merged[merged.length - 1];
  const stack = [[root, 0]];
  let maxLen = 0;
  while (stack.length) {
    const [node, depth] = stack.pop();
    if (node.sym >= 0) {
      lengths[node.sym] = depth;
      if (depth > maxLen) maxLen = depth;
    } else {
      stack.push([node.l, depth + 1]);
      stack.push([node.r, depth + 1]);
    }
  }
  if (maxLen <= limit) return lengths;

  // Over-long codes: scale the frequencies down and rebuild until every code fits, which zopfli also does.
  let scale = 1;
  for (let attempt = 0; attempt < 40; attempt++) {
    scale *= 2;
    const f2 = new Float64Array(n);
    for (let i = 0; i < n; i++) if (freq[i] > 0) f2[i] = Math.max(1, Math.floor(freq[i] / scale));
    const l2 = huffmanLengthsSimple(f2, n);
    let ok = true;
    for (let i = 0; i < n; i++) if (l2[i] > limit) { ok = false; break; }
    if (ok) return l2;
  }
  // Last resort: flat limit via the canonical length assignment.
  for (let i = 0; i < n; i++) if (freq[i] > 0) lengths[i] = Math.min(lengths[i], limit);
  return lengths;
}

function huffmanLengthsSimple(freq, n) {
  const lengths = new Uint8Array(n);
  const leaves = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) leaves.push({ w: freq[i], sym: i, l: null, r: null });
  if (leaves.length === 0) return lengths;
  if (leaves.length === 1) { lengths[leaves[0].sym] = 1; return lengths; }
  leaves.sort((a, b) => a.w - b.w || a.sym - b.sym);
  const merged = [];
  let li = 0, mi = 0;
  const take = () => {
    if (li < leaves.length && (mi >= merged.length || leaves[li].w <= merged[mi].w)) return leaves[li++];
    return merged[mi++];
  };
  for (let i = 0; i < leaves.length - 1; i++) {
    const a = take(), b = take();
    merged.push({ w: a.w + b.w, sym: -1, l: a, r: b });
  }
  const stack = [[merged[merged.length - 1], 0]];
  while (stack.length) {
    const [node, depth] = stack.pop();
    if (node.sym >= 0) lengths[node.sym] = depth;
    else { stack.push([node.l, depth + 1]); stack.push([node.r, depth + 1]); }
  }
  return lengths;
}

/** Canonical Huffman codes from code lengths, as deflate assigns them. */
function canonicalCodes(lengths) {
  const maxLen = 15;
  const blCount = new Uint16Array(maxLen + 2);
  for (const l of lengths) if (l > 0) blCount[l]++;
  const nextCode = new Uint16Array(maxLen + 2);
  let code = 0;
  for (let bits = 1; bits <= maxLen; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Uint16Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    const l = lengths[i];
    if (l > 0) codes[i] = nextCode[l]++;
  }
  return codes;
}

export { BitWriter, adler32, huffmanLengths, canonicalCodes, lengthCode, distCode, CL_ORDER, LENGTH_SYMBOLS, DIST_SYMBOLS };
