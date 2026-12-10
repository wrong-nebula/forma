//! Baseline JPEG: an RGB writer (no chroma subsampling, the standard Huffman tables) and a
//! reader for baseline files (grey or YCbCr, any sampling, restart markers).

/// Luminance and chrominance quantisation tables of the JPEG standard (Annex K), natural order.
const QUANT: [[u8; 64]; 2] = [
    [
        16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69,
        56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81,
        104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
    ],
    [
        17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99,
        99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    ],
];

/// Position in the block of the `k`-th coefficient of the zig-zag order.
const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Standard Huffman tables (Annex K): code counts per length 1..16, then the symbols.
const DC_BITS: [[u8; 16]; 2] = [
    [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
];
const DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const AC_BITS: [[u8; 16]; 2] = [
    [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d],
    [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77],
];
const AC_VALS: [[u8; 162]; 2] = [
    [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61,
        0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52,
        0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25,
        0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45,
        0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64,
        0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83,
        0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
        0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
        0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3,
        0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8,
        0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
    ],
    [
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61,
        0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33,
        0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18,
        0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44,
        0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63,
        0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
        0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
        0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
        0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca,
        0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7,
        0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
    ],
];

/// `cos((2x + 1) u π / 16) · c(u) / 2`, the 1D DCT basis: `[u][x]`.
fn basis() -> &'static [[f32; 8]; 8] {
    static B: std::sync::OnceLock<[[f32; 8]; 8]> = std::sync::OnceLock::new();
    B.get_or_init(|| {
        let mut b = [[0.0; 8]; 8];
        for (u, row) in b.iter_mut().enumerate() {
            let c = if u == 0 {
                std::f32::consts::FRAC_1_SQRT_2
            } else {
                1.0
            };
            for (x, v) in row.iter_mut().enumerate() {
                *v = 0.5 * c * ((2 * x + 1) as f32 * u as f32 * std::f32::consts::PI / 16.0).cos();
            }
        }
        b
    })
}

/// (code, length) per symbol of a table given as counts per length and symbols.
fn codes(bits: &[u8; 16], vals: &[u8]) -> [(u16, u8); 256] {
    let mut t = [(0, 0); 256];
    let (mut code, mut k) = (0u16, 0);
    for (l, &n) in bits.iter().enumerate() {
        for _ in 0..n {
            t[vals[k] as usize] = (code, l as u8 + 1);
            code += 1;
            k += 1;
        }
        code <<= 1;
    }
    t
}

struct Bits {
    out: Vec<u8>,
    acc: u32,
    n: u32,
}

impl Bits {
    fn put(&mut self, v: u32, len: u32) {
        self.acc = (self.acc << len) | (v & ((1 << len) - 1));
        self.n += len;
        while self.n >= 8 {
            let b = (self.acc >> (self.n - 8)) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0);
            }
            self.n -= 8;
        }
        self.acc &= (1 << self.n) - 1;
    }
}

/// Bit count and bits of `v` as JPEG codes them (negatives as one's complement).
fn magnitude(v: i32) -> (u32, u32) {
    let n = 32 - v.unsigned_abs().leading_zeros();
    let bits = if v < 0 { (v - 1) as u32 } else { v as u32 };
    (n, bits)
}

fn marker(out: &mut Vec<u8>, m: u8, data: &[u8]) {
    out.extend([0xFF, m]);
    out.extend(((data.len() + 2) as u16).to_be_bytes());
    out.extend(data);
}

/// Baseline JPEG of an RGB8 image at `quality` 1–100 (IJG scaling of the standard tables).
pub(crate) fn encode(w: u32, h: u32, rgb: &[u8], quality: u8) -> Result<Vec<u8>, String> {
    let (wu, hu) = (w as usize, h as usize);
    if w == 0 || h == 0 || w > 65535 || h > 65535 || rgb.len() != wu * hu * 3 {
        return Err("jpeg: zero or too large dimensions, or data size mismatch".into());
    }
    let q = quality.clamp(1, 100) as u32;
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let tables: [[u8; 64]; 2] =
        QUANT.map(|t| t.map(|v| ((v as u32 * scale + 50) / 100).clamp(1, 255) as u8));
    let b = basis();
    let (bw, bh) = (wu.div_ceil(8), hu.div_ceil(8));
    // DCT and quantisation per row of blocks, in parallel: 3 components × 64 coefficients
    let rows: Vec<Vec<[i16; 64]>> = crate::par::map(bh, |by| {
        let mut row = Vec::with_capacity(bw * 3);
        for bx in 0..bw {
            let mut ycc = [[0.0f32; 64]; 3];
            let [ys, cbs, crs] = &mut ycc;
            for (k, ((y_, cb), cr)) in ys.iter_mut().zip(cbs).zip(crs).enumerate() {
                let x = (bx * 8 + k % 8).min(wu - 1);
                let y = (by * 8 + k / 8).min(hu - 1);
                let p = &rgb[(y * wu + x) * 3..][..3];
                let (r, g, bl) = (p[0] as f32, p[1] as f32, p[2] as f32);
                *y_ = 0.299 * r + 0.587 * g + 0.114 * bl - 128.0;
                *cb = -0.168_736 * r - 0.331_264 * g + 0.5 * bl;
                *cr = 0.5 * r - 0.418_688 * g - 0.081_312 * bl;
            }
            for (c, s) in ycc.iter().enumerate() {
                let mut t = [0.0f32; 64];
                for y in 0..8 {
                    for u in 0..8 {
                        t[y * 8 + u] = (0..8).map(|x| s[y * 8 + x] * b[u][x]).sum();
                    }
                }
                let qt = &tables[(c > 0) as usize];
                let mut out = [0i16; 64];
                for (k, &z) in ZIGZAG.iter().enumerate() {
                    let (v, u) = (z as usize / 8, z as usize % 8);
                    let f: f32 = (0..8).map(|y| t[y * 8 + u] * b[v][y]).sum();
                    out[k] = (f / qt[z as usize] as f32).round() as i16;
                }
                row.push(out);
            }
        }
        row
    });
    let dc = [codes(&DC_BITS[0], &DC_VALS), codes(&DC_BITS[1], &DC_VALS)];
    let ac = [
        codes(&AC_BITS[0], &AC_VALS[0]),
        codes(&AC_BITS[1], &AC_VALS[1]),
    ];
    let mut bits = Bits {
        out: Vec::with_capacity(rgb.len() / 8),
        acc: 0,
        n: 0,
    };
    let mut pred = [0i32; 3];
    for block in rows.iter().flatten().enumerate() {
        let (i, coef) = block;
        let c = i % 3;
        let t = (c > 0) as usize;
        let d = coef[0] as i32 - pred[c];
        pred[c] = coef[0] as i32;
        let (n, v) = magnitude(d);
        let (code, len) = dc[t][n as usize];
        bits.put(code as u32, len as u32);
        bits.put(v, n);
        let mut run = 0;
        for &a in &coef[1..] {
            if a == 0 {
                run += 1;
                continue;
            }
            while run > 15 {
                let (code, len) = ac[t][0xF0];
                bits.put(code as u32, len as u32);
                run -= 16;
            }
            let (n, v) = magnitude(a as i32);
            let (code, len) = ac[t][(run << 4 | n) as usize];
            bits.put(code as u32, len as u32);
            bits.put(v, n);
            run = 0;
        }
        if run > 0 {
            let (code, len) = ac[t][0];
            bits.put(code as u32, len as u32);
        }
    }
    if bits.n > 0 {
        bits.put(0x7F, 8 - bits.n);
    }
    let mut out = vec![0xFF, 0xD8];
    marker(&mut out, 0xE0, b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0");
    for (id, t) in tables.iter().enumerate() {
        let mut d = vec![id as u8];
        d.extend(ZIGZAG.map(|z| t[z as usize]));
        marker(&mut out, 0xDB, &d);
    }
    let mut sof = vec![8];
    sof.extend((h as u16).to_be_bytes());
    sof.extend((w as u16).to_be_bytes());
    sof.extend([3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
    marker(&mut out, 0xC0, &sof);
    for (class, id, bits_, vals) in [
        (0u8, 0u8, &DC_BITS[0], &DC_VALS[..]),
        (1, 0, &AC_BITS[0], &AC_VALS[0][..]),
        (0, 1, &DC_BITS[1], &DC_VALS[..]),
        (1, 1, &AC_BITS[1], &AC_VALS[1][..]),
    ] {
        let mut d = vec![class << 4 | id];
        d.extend(bits_);
        d.extend(vals);
        marker(&mut out, 0xC4, &d);
    }
    marker(&mut out, 0xDA, &[3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0]);
    out.extend(bits.out);
    out.extend([0xFF, 0xD9]);
    Ok(out)
}

/// Huffman decoding table: (code length, symbol) for each value of the next 16 input bits.
struct Table {
    lookup: Vec<(u8, u8)>,
}

impl Table {
    fn new(bits: &[u8], vals: &[u8]) -> Result<Self, String> {
        // each code fills the 2^(16 - len) windows that start with it
        let mut lookup = vec![(0u8, 0u8); 1 << 16];
        let (mut code, mut k) = (0u32, 0usize);
        for (l, &n) in bits.iter().enumerate() {
            let len = l as u32 + 1;
            for _ in 0..n {
                let sym = *vals.get(k).ok_or("jpeg: Huffman table too short")?;
                if code >= 1 << len {
                    return Err("jpeg: bad Huffman table".into());
                }
                let lo = code << (16 - len);
                for w in lo..lo + (1 << (16 - len)) {
                    lookup[w as usize] = (len as u8, sym);
                }
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        Ok(Self { lookup })
    }
}

struct Reader<'a> {
    d: &'a [u8],
    pos: usize,
    acc: u32,
    n: u32,
}

impl Reader<'_> {
    fn fill(&mut self) {
        while self.n <= 24 {
            let mut b = 0;
            if self.pos < self.d.len() {
                b = self.d[self.pos];
                if b == 0xFF {
                    // stuffed zero after a data 0xFF; a marker ends the data (zeros follow)
                    if self.d.get(self.pos + 1) == Some(&0) {
                        self.pos += 2;
                    } else {
                        b = 0;
                    }
                } else {
                    self.pos += 1;
                }
            }
            self.acc |= (b as u32) << (24 - self.n);
            self.n += 8;
        }
    }
    fn bits(&mut self, k: u32) -> u32 {
        if k == 0 {
            return 0;
        }
        self.fill();
        let v = self.acc >> (32 - k);
        self.acc <<= k;
        self.n -= k;
        v
    }
    fn decode(&mut self, t: &Table) -> Result<u8, String> {
        self.fill();
        let (len, sym) = t.lookup[(self.acc >> 16) as usize];
        if len == 0 {
            return Err("jpeg: bad Huffman code".into());
        }
        self.acc <<= len;
        self.n -= len as u32;
        Ok(sym)
    }
    /// A magnitude of `n` bits, sign from its first bit.
    fn value(&mut self, n: u32) -> i32 {
        let v = self.bits(n) as i32;
        if n > 0 && v < 1 << (n - 1) {
            v - (1 << n) + 1
        } else {
            v
        }
    }
    /// Skips to the restart marker after the current position.
    fn restart(&mut self) {
        (self.acc, self.n) = (0, 0);
        while self.pos + 1 < self.d.len()
            && !(self.d[self.pos] == 0xFF && (0xD0..=0xD7).contains(&self.d[self.pos + 1]))
        {
            self.pos += 1;
        }
        self.pos += 2;
    }
}

struct Comp {
    id: u8,
    h: usize,
    v: usize,
    q: usize,
    dc: usize,
    ac: usize,
}

/// Pixels of a baseline JPEG (grey or YCbCr) as RGBA8.
pub(crate) fn decode(d: &[u8]) -> Result<(usize, usize, Vec<[u8; 4]>), String> {
    if !d.starts_with(&[0xFF, 0xD8]) {
        return Err("jpeg: bad signature".into());
    }
    let mut qt = [[0u16; 64]; 4];
    let mut dc: [Option<Table>; 4] = [None, None, None, None];
    let mut ac: [Option<Table>; 4] = [None, None, None, None];
    let (mut w, mut h, mut comps, mut interval) = (0usize, 0usize, Vec::<Comp>::new(), 0usize);
    let mut pos = 2;
    loop {
        while d.get(pos) == Some(&0xFF) && d.get(pos + 1) == Some(&0xFF) {
            pos += 1;
        }
        let (Some(&0xFF), Some(&m)) = (d.get(pos), d.get(pos + 1)) else {
            return Err("jpeg: no image data".into());
        };
        let len = d
            .get(pos + 2..pos + 4)
            .map(|s| u16::from_be_bytes([s[0], s[1]]) as usize)
            .ok_or("jpeg: truncated marker")?;
        let seg = d
            .get(pos + 4..pos + 2 + len)
            .ok_or("jpeg: truncated segment")?;
        pos += 2 + len;
        match m {
            0xDB => {
                let mut s = seg;
                while !s.is_empty() {
                    let (p, id) = ((s[0] >> 4) as usize, (s[0] & 3) as usize);
                    let n = 64 * (p + 1);
                    let t = s.get(1..1 + n).ok_or("jpeg: truncated DQT")?;
                    for k in 0..64 {
                        let v = if p == 0 {
                            t[k] as u16
                        } else {
                            u16::from_be_bytes([t[2 * k], t[2 * k + 1]])
                        };
                        qt[id][ZIGZAG[k] as usize] = v;
                    }
                    s = &s[1 + n..];
                }
            }
            0xC4 => {
                let mut s = seg;
                while s.len() >= 17 {
                    let (class, id) = (s[0] >> 4, (s[0] & 3) as usize);
                    let bits = &s[1..17];
                    let n: usize = bits.iter().map(|&b| b as usize).sum();
                    let vals = s.get(17..17 + n).ok_or("jpeg: truncated DHT")?;
                    let t = Some(Table::new(bits, vals)?);
                    if class == 0 {
                        dc[id] = t;
                    } else {
                        ac[id] = t;
                    }
                    s = &s[17 + n..];
                }
            }
            0xDD if seg.len() >= 2 => interval = u16::from_be_bytes([seg[0], seg[1]]) as usize,
            0xC0 | 0xC1 => {
                if seg.len() < 6 || seg[0] != 8 {
                    return Err("jpeg: only 8-bit samples are supported".into());
                }
                h = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                w = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                for c in seg[6..].chunks_exact(3).take(seg[5] as usize) {
                    comps.push(Comp {
                        id: c[0],
                        h: (c[1] >> 4).max(1) as usize,
                        v: (c[1] & 15).max(1) as usize,
                        q: (c[2] & 3) as usize,
                        dc: 0,
                        ac: 0,
                    });
                }
            }
            0xC2..=0xCF if m != 0xC4 && m != 0xC8 && m != 0xCC => {
                return Err("jpeg: only baseline JPEG is supported (not progressive)".into());
            }
            0xDA => {
                for c in seg[1..].chunks_exact(2).take(seg[0] as usize) {
                    if let Some(k) = comps.iter_mut().find(|k| k.id == c[0]) {
                        (k.dc, k.ac) = ((c[1] >> 4 & 3) as usize, (c[1] & 3) as usize);
                    }
                }
                break;
            }
            _ => {}
        }
    }
    if w == 0 || h == 0 || !(comps.len() == 1 || comps.len() == 3) {
        return Err("jpeg: missing frame, or not 1 or 3 components".into());
    }
    let (hmax, vmax) = (
        comps.iter().map(|c| c.h).max().unwrap_or(1),
        comps.iter().map(|c| c.v).max().unwrap_or(1),
    );
    let (mw, mh) = (w.div_ceil(8 * hmax), h.div_ceil(8 * vmax));
    // planes at block resolution of each component
    let planes_w: Vec<usize> = comps.iter().map(|c| mw * c.h * 8).collect();
    let mut planes: Vec<Vec<u8>> = comps
        .iter()
        .zip(&planes_w)
        .map(|(c, &pw)| vec![0u8; pw * mh * c.v * 8])
        .collect();
    let b = basis();
    let mut r = Reader {
        d,
        pos,
        acc: 0,
        n: 0,
    };
    let mut pred = vec![0i32; comps.len()];
    for m in 0..mw * mh {
        if interval > 0 && m > 0 && m % interval == 0 {
            r.restart();
            pred.fill(0);
        }
        let (mx, my) = (m % mw, m / mw);
        for (ci, c) in comps.iter().enumerate() {
            let (Some(dct), Some(act)) = (&dc[c.dc], &ac[c.ac]) else {
                return Err("jpeg: missing Huffman table".into());
            };
            let q = &qt[c.q];
            for by in 0..c.v {
                for bx in 0..c.h {
                    let mut coef = [0f32; 64];
                    let n = r.decode(dct)? as u32;
                    pred[ci] += r.value(n);
                    coef[0] = (pred[ci] * q[0] as i32) as f32;
                    let mut k = 1;
                    while k < 64 {
                        let s = r.decode(act)?;
                        let (run, n) = ((s >> 4) as usize, (s & 15) as u32);
                        if n == 0 {
                            if run == 15 {
                                k += 16;
                                continue;
                            }
                            break;
                        }
                        k += run;
                        let z = *ZIGZAG.get(k).ok_or("jpeg: coefficient past the block")? as usize;
                        coef[z] = (r.value(n) * q[z] as i32) as f32;
                        k += 1;
                    }
                    // inverse DCT: rows then columns
                    let mut t = [0f32; 64];
                    for v in 0..8 {
                        for x in 0..8 {
                            t[v * 8 + x] = (0..8).map(|u| coef[v * 8 + u] * b[u][x]).sum();
                        }
                    }
                    let pw = planes_w[ci];
                    let (ox, oy) = ((mx * c.h + bx) * 8, (my * c.v + by) * 8);
                    for y in 0..8 {
                        for x in 0..8 {
                            let f: f32 = (0..8).map(|v| t[v * 8 + x] * b[v][y]).sum();
                            planes[ci][(oy + y) * pw + ox + x] =
                                (f + 128.0).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
        }
    }
    let px = crate::par::map(w * h, |i| {
        let (x, y) = (i % w, i / w);
        let s = |ci: usize| {
            let c = &comps[ci];
            let (sx, sy) = (x * c.h / hmax, y * c.v / vmax);
            planes[ci][sy * planes_w[ci] + sx] as f32
        };
        if comps.len() == 1 {
            let g = s(0) as u8;
            return [g, g, g, 255];
        }
        let (yy, cb, cr) = (s(0), s(1) - 128.0, s(2) - 128.0);
        let q = |v: f32| v.round().clamp(0.0, 255.0) as u8;
        [
            q(yy + 1.402 * cr),
            q(yy - 0.344_136 * cb - 0.714_136 * cr),
            q(yy + 1.772 * cb),
            255,
        ]
    });
    Ok((w, h, px))
}

#[cfg(test)]
mod tests {
    use super::{decode, encode};

    fn psnr(a: &[u8], b: &[[u8; 4]]) -> f64 {
        let se: f64 = a
            .chunks_exact(3)
            .zip(b)
            .flat_map(|(p, q)| (0..3).map(move |k| (p[k] as f64 - q[k] as f64).powi(2)))
            .sum();
        10.0 * (255.0f64.powi(2) / (se / a.len() as f64)).log10()
    }

    #[test]
    fn round_trips_within_the_quality() {
        // smooth gradients with an edge, an odd size (partial blocks)
        let (w, h) = (45u32, 29u32);
        let rgb: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                [(x * 5) as u8, (y * 8) as u8, if x > 20 { 200 } else { 40 }]
            })
            .collect();
        let hi = encode(w, h, &rgb, 95).unwrap();
        let lo = encode(w, h, &rgb, 40).unwrap();
        assert!(lo.len() < hi.len());
        let (dw, dh, px) = decode(&hi).unwrap();
        assert_eq!((dw, dh), (w as usize, h as usize));
        assert!(psnr(&rgb, &px) > 38.0, "q95 psnr {}", psnr(&rgb, &px));
        let (_, _, px) = decode(&lo).unwrap();
        assert!(psnr(&rgb, &px) > 30.0, "q40 psnr {}", psnr(&rgb, &px));
        // a cut file decodes to something or fails, without panicking
        let _ = decode(&hi[..hi.len() / 2]);
        assert!(decode(b"\xff\xd8\xff\xc2\x00\x02").is_err());
    }
}
