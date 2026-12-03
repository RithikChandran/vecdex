//! Binary save / load.
//!
//! Layout (all little endian):
//!
//! ```text
//! magic     8 bytes  "VECDEX01"
//! dim       u32
//! metric    u8
//! m         u32
//! ef_c      u32
//! seed      u64
//! n         u64
//! entry     u32
//! max_level u32
//! vectors   n * dim * f32
//! levels    n * u8
//! layer0    n * (2m + 1) * u32
//! upper     for each node with level L >= 1: L * (m + 1) * u32
//! checksum  u64   FNV-1a over everything above
//! ```
//!
//! Loading validates every length against the header and the checksum, so a
//! truncated or corrupted file is an error instead of undefined behavior.

use std::fs;
use std::io::Write;
use std::path::Path;

use crate::distance::Metric;
use crate::index::{Error, Index, Params};

const MAGIC: &[u8; 8] = b"VECDEX01";

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl Index {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(self.memory_bytes() + 64);
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&(self.dim as u32).to_le_bytes());
        b.push(self.metric.to_u8());
        b.extend_from_slice(&(self.m as u32).to_le_bytes());
        b.extend_from_slice(&(self.ef_construction as u32).to_le_bytes());
        b.extend_from_slice(&self.seed.to_le_bytes());
        b.extend_from_slice(&(self.len() as u64).to_le_bytes());
        b.extend_from_slice(&self.entry.to_le_bytes());
        b.extend_from_slice(&(self.max_level as u32).to_le_bytes());
        for x in &self.vectors {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b.extend_from_slice(&self.levels);
        for x in &self.layer0 {
            b.extend_from_slice(&x.to_le_bytes());
        }
        for blk in &self.upper {
            for x in blk {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        let sum = fnv1a(&b);
        b.extend_from_slice(&sum.to_le_bytes());
        b
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Index, Error> {
        if bytes.len() < 8 + 8 {
            return Err(Error::Corrupt("file too short"));
        }
        let (body, tail) = bytes.split_at(bytes.len() - 8);
        if fnv1a(body) != u64::from_le_bytes(tail.try_into().unwrap()) {
            return Err(Error::Corrupt("checksum mismatch"));
        }
        let mut r = Reader { b: body, pos: 0 };
        if r.take(8)? != MAGIC {
            return Err(Error::Corrupt("bad magic"));
        }
        let dim = r.u32()? as usize;
        let metric = Metric::from_u8(r.u8()?).ok_or(Error::Corrupt("bad metric"))?;
        let m = r.u32()? as usize;
        let ef_construction = r.u32()? as usize;
        let seed = r.u64()?;
        let n = r.u64()? as usize;
        let entry = r.u32()?;
        let max_level = r.u32()? as usize;
        if dim == 0 || m < 2 || n >= u32::MAX as usize {
            return Err(Error::Corrupt("bad header"));
        }

        let mut vectors = Vec::with_capacity(n * dim);
        for _ in 0..n * dim {
            vectors.push(f32::from_le_bytes(r.take(4)?.try_into().unwrap()));
        }
        let levels = r.take(n)?.to_vec();
        let m0 = 2 * m;
        let mut layer0 = Vec::with_capacity(n * (m0 + 1));
        for _ in 0..n * (m0 + 1) {
            layer0.push(r.u32()?);
        }
        let mut upper = Vec::with_capacity(n);
        for &l in &levels {
            let len = l as usize * (m + 1);
            let mut blk = Vec::with_capacity(len);
            for _ in 0..len {
                blk.push(r.u32()?);
            }
            upper.push(blk);
        }
        if r.pos != body.len() {
            return Err(Error::Corrupt("trailing bytes"));
        }
        if n > 0 && (entry as usize >= n || levels[entry as usize] as usize != max_level) {
            return Err(Error::Corrupt("bad entry point"));
        }

        let idx = Index::from_parts(
            dim,
            metric,
            Params {
                m,
                ef_construction,
                seed,
            },
            vectors,
            levels,
            layer0,
            upper,
            if n == 0 { u32::MAX } else { entry },
            max_level,
        );
        idx.check_invariants()
            .map_err(|_| Error::Corrupt("graph links out of range"))?;
        Ok(idx)
    }

    /// Write atomically: to a temp file, fsync, then rename over `path`.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        let path = path.as_ref();
        let tmp = path.with_extension("tmp");
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(&self.to_bytes())?;
            f.sync_all()?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Index, Error> {
        Index::from_bytes(&fs::read(path)?)
    }
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(Error::Corrupt("length overflow"))?;
        if end > self.b.len() {
            return Err(Error::Corrupt("unexpected end of file"));
        }
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}
