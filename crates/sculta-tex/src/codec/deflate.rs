//! Deflate (RFC 1951) and zlib (RFC 1950) with no external crate.
//!
//! The compressor finds repeats with hash chains (LZ77) and writes them with Huffman codes built
//! for each block. Large inputs are cut into slices compressed in parallel, each ended by an empty
//! stored block so they join on a byte boundary. The decompressor reads any valid stream
//! (stored, fixed and dynamic blocks).

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

const WINDOW: usize = 1 << 15;
const HASH_BITS: u32 = 15;
/// Candidates tried per position: more finds longer repeats, slower.
const MAX_CHAIN: usize = 8;
/// A repeat this long ends the search.
const NICE: usize = 64;
/// Inputs larger than this are compressed as independent slices, in parallel.
const SLICE: usize = 1 << 18;

/// CRC-32 (ISO 3309, as in PNG) of `data`, continuing from `crc` (start at 0).
pub(crate) fn crc32(crc: u32, data: &[u8]) -> u32 {
    const T: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    let mut c = !crc;
    for &b in data {
        c = T[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    fn put(&mut self, bits: u32, len: u32) {
        self.acc |= (bits as u64) << self.n;
        self.n += len;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    /// Symbol `s` of a code (`codes[s]` = code, length), most significant bit first.
    fn sym(&mut self, codes: &[(u16, u8)], s: usize) {
        let (c, l) = codes[s];
        self.put((c as u32).reverse_bits() >> (32 - l as u32), l as u32);
    }
}

/// Lengths (at most `limit` bits) of a Huffman code for the symbol counts `freq`: the counts
/// are halved until the tree is shallow enough.
fn code_lengths(freq: &[u32], limit: u8) -> Vec<u8> {
    let mut f: Vec<u64> = freq.iter().map(|&v| v as u64).collect();
    loop {
        // tree as (weight, node); leaves 0..n, internal nodes after
        let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, usize)>> = f
            .iter()
            .enumerate()
            .filter(|(_, &w)| w > 0)
            .map(|(i, &w)| std::cmp::Reverse((w, i)))
            .collect();
        let mut lens = vec![0u8; f.len()];
        if heap.len() == 1 {
            // one symbol still needs a 1-bit code
            if let Some(std::cmp::Reverse((_, i))) = heap.pop() {
                lens[i] = 1;
            }
            return lens;
        }
        let mut parent = vec![usize::MAX; f.len()];
        let mut next = f.len();
        while heap.len() > 1 {
            let (Some(std::cmp::Reverse((wa, a))), Some(std::cmp::Reverse((wb, b)))) =
                (heap.pop(), heap.pop())
            else {
                break;
            };
            parent.push(usize::MAX);
            parent[a] = next;
            parent[b] = next;
            heap.push(std::cmp::Reverse((wa + wb, next)));
            next += 1;
        }
        let mut depth = vec![0u8; parent.len()];
        for i in (0..parent.len()).rev() {
            if parent[i] != usize::MAX {
                depth[i] = depth[parent[i]] + 1;
            }
        }
        let mut ok = true;
        for (i, l) in lens.iter_mut().enumerate() {
            if f[i] > 0 {
                *l = depth[i];
                ok &= depth[i] <= limit;
            }
        }
        if ok {
            return lens;
        }
        f.iter_mut()
            .filter(|w| **w > 0)
            .for_each(|w| *w = (*w).div_ceil(2));
    }
}

/// Canonical codes of `lens` as (code, length).
fn canonical(lens: &[u8]) -> Vec<(u16, u8)> {
    let mut count = [0u16; 16];
    lens.iter().for_each(|&l| count[l as usize] += 1);
    count[0] = 0;
    let (mut code, mut next) = (0u16, [0u16; 16]);
    for l in 1..16 {
        code = (code + count[l - 1]) << 1;
        next[l] = code;
    }
    lens.iter()
        .map(|&l| {
            let c = next[l as usize];
            next[l as usize] += 1;
            (c, l)
        })
        .collect()
}

/// A literal (`dist == 0`) or a repeat of `len` bytes `dist` back.
#[derive(Clone, Copy)]
struct Token {
    len: u16,
    dist: u16,
}

fn len_sym(len: usize) -> usize {
    LEN_BASE.partition_point(|&b| b as usize <= len) - 1
}
fn dist_sym(dist: usize) -> usize {
    DIST_BASE.partition_point(|&b| b as usize <= dist) - 1
}

/// LZ77 tokens of `data`: hash chains over a 32 KB window, greedy longest match.
fn tokens(data: &[u8]) -> Vec<Token> {
    let hash = |i: usize| {
        let v = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], 0]);
        (v.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize
    };
    let mut head = vec![u32::MAX; 1 << HASH_BITS];
    let mut prev = vec![u32::MAX; WINDOW];
    let insert = |head: &mut [u32], prev: &mut [u32], i: usize| {
        let h = hash(i);
        prev[i % WINDOW] = head[h];
        head[h] = i as u32;
    };
    let mut out = Vec::with_capacity(data.len() / 4);
    let mut i = 0;
    while i < data.len() {
        let (mut best, mut best_d) = (0, 0);
        if i + 3 <= data.len() {
            let max = (data.len() - i).min(258);
            let mut c = head[hash(i)];
            for _ in 0..MAX_CHAIN {
                if c == u32::MAX || i - c as usize > WINDOW - 1 {
                    break;
                }
                let j = c as usize;
                if data[j + best] == data[i + best] {
                    let l = data[j..j + max]
                        .iter()
                        .zip(&data[i..i + max])
                        .take_while(|(a, b)| a == b)
                        .count();
                    if l > best {
                        (best, best_d) = (l, i - j);
                        if l >= NICE.min(max) {
                            break;
                        }
                    }
                }
                let p = prev[j % WINDOW];
                if p == u32::MAX || p >= c {
                    break;
                }
                c = p;
            }
        }
        if best >= 3 {
            out.push(Token {
                len: best as u16,
                dist: best_d as u16,
            });
            for k in i..(i + best).min(data.len().saturating_sub(2)) {
                insert(&mut head, &mut prev, k);
            }
            i += best;
        } else {
            out.push(Token {
                len: data[i] as u16,
                dist: 0,
            });
            if i + 3 <= data.len() {
                insert(&mut head, &mut prev, i);
            }
            i += 1;
        }
    }
    out
}

/// One dynamic-Huffman block of `data`; `last` closes the stream, otherwise an empty stored
/// block brings the output to a byte boundary.
fn deflate_slice(data: &[u8], last: bool) -> Vec<u8> {
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let toks = tokens(data);
    let (mut lf, mut df) = (vec![0u32; 286], vec![0u32; 30]);
    lf[256] = 1;
    for t in &toks {
        if t.dist == 0 {
            lf[t.len as usize] += 1;
        } else {
            lf[257 + len_sym(t.len as usize)] += 1;
            df[dist_sym(t.dist as usize)] += 1;
        }
    }
    if df.iter().all(|&v| v == 0) {
        df[0] = 1;
    }
    let (ll, dl) = (code_lengths(&lf, 15), code_lengths(&df, 15));
    let nlit = 257 + ll[257..].iter().rposition(|&l| l > 0).map_or(0, |p| p + 1);
    let ndist = 1 + dl.iter().rposition(|&l| l > 0).unwrap_or(0);
    // code lengths, run-length coded: (symbol 0-18, extra bits value)
    let all: Vec<u8> = ll[..nlit].iter().chain(&dl[..ndist]).copied().collect();
    let mut rle: Vec<(u8, u8)> = Vec::new();
    let mut i = 0;
    while i < all.len() {
        let v = all[i];
        let run = all[i..].iter().take_while(|&&x| x == v).count();
        if v == 0 && run >= 11 {
            let r = run.min(138);
            rle.push((18, (r - 11) as u8));
            i += r;
        } else if v == 0 && run >= 3 {
            rle.push((17, (run - 3) as u8));
            i += run;
        } else if v != 0 && run >= 4 {
            rle.push((v, 0));
            let r = (run - 1).min(6);
            rle.push((16, (r - 3) as u8));
            i += 1 + r;
        } else {
            rle.push((v, 0));
            i += 1;
        }
    }
    let mut cf = vec![0u32; 19];
    rle.iter().for_each(|&(s, _)| cf[s as usize] += 1);
    let cl = code_lengths(&cf, 7);
    let ncl = 4.max(1 + ORDER.iter().rposition(|&o| cl[o] > 0).unwrap_or(0));
    let (lc, dc, cc) = (canonical(&ll), canonical(&dl), canonical(&cl));

    let mut w = BitWriter {
        out: Vec::with_capacity(data.len() / 3 + 64),
        acc: 0,
        n: 0,
    };
    w.put(last as u32 | 2 << 1, 3);
    w.put((nlit - 257) as u32, 5);
    w.put((ndist - 1) as u32, 5);
    w.put((ncl - 4) as u32, 4);
    for &o in &ORDER[..ncl] {
        w.put(cl[o] as u32, 3);
    }
    for &(s, x) in &rle {
        w.sym(&cc, s as usize);
        match s {
            16 => w.put(x as u32, 2),
            17 => w.put(x as u32, 3),
            18 => w.put(x as u32, 7),
            _ => {}
        }
    }
    for t in &toks {
        if t.dist == 0 {
            w.sym(&lc, t.len as usize);
            continue;
        }
        let (len, dist) = (t.len as usize, t.dist as usize);
        let l = len_sym(len);
        w.sym(&lc, 257 + l);
        w.put((len - LEN_BASE[l] as usize) as u32, LEN_EXTRA[l] as u32);
        let d = dist_sym(dist);
        w.sym(&dc, d);
        w.put((dist - DIST_BASE[d] as usize) as u32, DIST_EXTRA[d] as u32);
    }
    w.sym(&lc, 256);
    if !last {
        // empty stored block: 3 header bits, pad to a byte, LEN = 0, NLEN = 0xFFFF
        w.put(0, 3);
        if w.n > 0 {
            w.put(0, 8 - w.n);
        }
        w.out.extend([0, 0, 0xFF, 0xFF]);
    } else if w.n > 0 {
        w.put(0, 8 - w.n);
    }
    w.out
}

/// Raw deflate stream of `data`.
pub(crate) fn deflate(data: &[u8]) -> Vec<u8> {
    let n = data.len().div_ceil(SLICE).max(1);
    let parts: Vec<Vec<u8>> = crate::par::map(n, |k| {
        let s = &data[k * SLICE..((k + 1) * SLICE).min(data.len())];
        deflate_slice(s, k + 1 == n)
    });
    parts.concat()
}

/// zlib stream (header, deflate, Adler-32) of `data`.
pub(crate) fn zlib(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    out.extend(deflate(data));
    out.extend(adler32(data).to_be_bytes());
    out
}

/// Data of a zlib stream; `cap` is the expected size.
pub(crate) fn unzlib(data: &[u8], cap: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 || data[0] & 0x0F != 8 || (u16::from_be_bytes([data[0], data[1]]) % 31) != 0 {
        return Err("zlib: bad header".into());
    }
    let out = inflate(&data[2..], cap)?;
    let sum = data
        .get(data.len() - 4..)
        .map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]));
    if sum != Some(adler32(&out)) {
        return Err("zlib: checksum mismatch".into());
    }
    Ok(out)
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    n: u32,
}

impl BitReader<'_> {
    fn fill(&mut self) {
        while self.n <= 56 {
            let b = self.data.get(self.pos).copied().unwrap_or(0);
            self.pos += 1;
            self.acc |= (b as u64) << self.n;
            self.n += 8;
        }
    }
    fn bits(&mut self, k: u32) -> Result<u32, String> {
        if k == 0 {
            return Ok(0);
        }
        self.fill();
        let v = (self.acc & ((1u64 << k) - 1)) as u32;
        self.consume(k)?;
        Ok(v)
    }
    fn consume(&mut self, k: u32) -> Result<(), String> {
        self.acc >>= k;
        self.n -= k;
        // past the end the reader feeds zeros: consuming them means the stream is truncated
        if self.pos * 8 - self.n as usize > self.data.len() * 8 {
            return Err("inflate: truncated stream".into());
        }
        Ok(())
    }
}

/// Canonical Huffman decoder: one table indexed by the next `bits` input bits.
struct Huffman {
    /// `symbol << 4 | length`, 0 where no code matches.
    table: Vec<u32>,
    bits: u32,
}

impl Huffman {
    fn new(lens: &[u8]) -> Result<Self, String> {
        let bits = lens.iter().copied().max().unwrap_or(0).max(1) as u32;
        let mut count = [0u32; 16];
        for &l in lens {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut next = [0u32; 16];
        let mut code = 0;
        for l in 1..16 {
            code = (code + count[l - 1]) << 1;
            next[l] = code;
        }
        let mut table = vec![0u32; 1 << bits];
        for (sym, &l) in lens.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let l = l as u32;
            let c = next[l as usize];
            next[l as usize] += 1;
            if c >= 1 << l {
                return Err("inflate: over-subscribed code".into());
            }
            let rev = c.reverse_bits() >> (32 - l);
            let mut k = rev;
            while k < 1 << bits {
                table[k as usize] = (sym as u32) << 4 | l;
                k += 1 << l;
            }
        }
        Ok(Self { table, bits })
    }
    fn decode(&self, r: &mut BitReader) -> Result<usize, String> {
        r.fill();
        let e = self.table[(r.acc & ((1u64 << self.bits) - 1)) as usize];
        if e == 0 {
            return Err("inflate: invalid code".into());
        }
        r.consume(e & 15)?;
        Ok((e >> 4) as usize)
    }
}

/// Data of a raw deflate stream; `cap` is the expected size.
pub(crate) fn inflate(data: &[u8], cap: usize) -> Result<Vec<u8>, String> {
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut r = BitReader {
        data,
        pos: 0,
        acc: 0,
        n: 0,
    };
    let mut out = Vec::with_capacity(cap);
    loop {
        let last = r.bits(1)?;
        match r.bits(2)? {
            0 => {
                let drop = r.n % 8;
                r.consume(drop)?;
                let len = r.bits(16)?;
                if r.bits(16)? != !len & 0xFFFF {
                    return Err("inflate: bad stored block length".into());
                }
                for _ in 0..len {
                    out.push(r.bits(8)? as u8);
                }
            }
            t @ (1 | 2) => {
                let (lit, dist) = if t == 1 {
                    let mut l = [8u8; 288];
                    l[144..256].fill(9);
                    l[256..280].fill(7);
                    (Huffman::new(&l)?, Huffman::new(&[5; 30])?)
                } else {
                    let nlit = r.bits(5)? as usize + 257;
                    let ndist = r.bits(5)? as usize + 1;
                    let ncl = r.bits(4)? as usize + 4;
                    let mut cl = [0u8; 19];
                    for &o in &ORDER[..ncl] {
                        cl[o] = r.bits(3)? as u8;
                    }
                    let clh = Huffman::new(&cl)?;
                    let mut lens = vec![0u8; nlit + ndist];
                    let mut i = 0;
                    while i < lens.len() {
                        let (v, n) = match clh.decode(&mut r)? {
                            s @ 0..=15 => (s as u8, 1),
                            16 if i > 0 => (lens[i - 1], 3 + r.bits(2)? as usize),
                            17 => (0, 3 + r.bits(3)? as usize),
                            18 => (0, 11 + r.bits(7)? as usize),
                            _ => return Err("inflate: bad code length repeat".into()),
                        };
                        if i + n > lens.len() {
                            return Err("inflate: code lengths overflow".into());
                        }
                        lens[i..i + n].fill(v);
                        i += n;
                    }
                    (Huffman::new(&lens[..nlit])?, Huffman::new(&lens[nlit..])?)
                };
                loop {
                    let s = lit.decode(&mut r)?;
                    if s < 256 {
                        out.push(s as u8);
                        continue;
                    }
                    if s == 256 {
                        break;
                    }
                    let l = s - 257;
                    if l >= 29 {
                        return Err("inflate: bad length symbol".into());
                    }
                    let len = LEN_BASE[l] as usize + r.bits(LEN_EXTRA[l] as u32)? as usize;
                    let d = dist.decode(&mut r)?;
                    if d >= 30 {
                        return Err("inflate: bad distance symbol".into());
                    }
                    let dist = DIST_BASE[d] as usize + r.bits(DIST_EXTRA[d] as u32)? as usize;
                    if dist > out.len() {
                        return Err("inflate: distance before start".into());
                    }
                    let from = out.len() - dist;
                    for k in 0..len {
                        out.push(out[from + k]);
                    }
                }
            }
            _ => return Err("inflate: reserved block type".into()),
        }
        if last == 1 {
            return Ok(out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{crc32, deflate, inflate, unzlib, zlib, SLICE};

    fn sample(n: usize) -> Vec<u8> {
        let mut s = 0x1234_5678u32;
        (0..n)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                // runs, repeats and noise, as in baked maps
                if (i / 97) % 3 == 0 {
                    (i / 7) as u8
                } else if (i / 97) % 3 == 1 {
                    (s % 5) as u8
                } else {
                    s as u8
                }
            })
            .collect()
    }

    #[test]
    fn round_trips_small_and_sliced_inputs() {
        for n in [0, 1, 2, 3, 300, 70_000, SLICE * 2 + 12_345] {
            let d = sample(n);
            assert_eq!(inflate(&deflate(&d), n).unwrap(), d, "n = {n}");
            assert_eq!(unzlib(&zlib(&d), n).unwrap(), d, "zlib n = {n}");
        }
    }

    #[test]
    fn reads_dynamic_and_stored_blocks() {
        // Python's `zlib.compress(text, 9)`: a dynamic-Huffman block, then a fixed one
        let dynamic = [
            0x78, 0xda, 0x1d, 0x88, 0xc7, 0x11, 0x00, 0x00, 0x0c, 0x82, 0x66, 0xb5, 0xec, 0x3f,
            0x43, 0x24, 0x3e, 0x90, 0x43, 0x4e, 0xa2, 0x6d, 0xb0, 0xde, 0x8a, 0x2e, 0x9a, 0x1b,
            0x4b, 0x34, 0x4f, 0xd1, 0x01, 0xe7, 0x3f, 0x13, 0x18,
        ];
        let text = b"abcccaaaacaabacaaaadcaabccabaabcabadaaaabbadabaaba";
        assert_eq!(unzlib(&dynamic, 0).unwrap(), text);
        let fixed = [
            0x78, 0xda, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x27, 0x01, 0x68, 0x03,
            0x08, 0xb1,
        ];
        assert_eq!(unzlib(&fixed, 0).unwrap(), b"hello hello hello hello");
        let mut bad = fixed;
        bad[15] ^= 1;
        assert!(unzlib(&bad, 0).is_err());
        let stored = [0x01, 0x03, 0x00, 0xFC, 0xFF, b'a', b'b', b'c'];
        assert_eq!(inflate(&stored, 0).unwrap(), b"abc");
        assert!(inflate(&[0x07], 0).is_err());
    }

    #[test]
    fn crc_matches_the_png_check_value() {
        assert_eq!(crc32(0, b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(crc32(0, b"1234"), b"56789"), 0xCBF4_3926);
    }
}
