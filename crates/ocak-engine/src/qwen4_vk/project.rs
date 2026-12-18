//! Private, single-project, text-only snapshot for aligned Qwen4 Vulkan prefixes.
//! The optional assistant-boundary extension also carries any unfinished indexer group.
pub(super) mod hot;
pub(super) mod predict;
use super::{be, Buffer, EngineError, Executor, GMixer, Qwen4VkExec};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::Instant;

const MAGIC: &[u8; 8] = b"OCAKQ4P1";
const BLOCK: usize = 512;
const MIN: usize = 4096;
const HEADER: usize = 8 + 8 + 32 + 32 + 32;
const CHUNK: usize = 16 << 20;

pub(super) struct Project {
    file: PathBuf,
    key: [u8; 32],
    prepared: Option<([u8; HEADER], Vec<u8>)>,
}

fn private_dir(dir: &Path) -> io::Result<()> {
    fs::DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
    let m = dir.symlink_metadata()?;
    // SAFETY: geteuid takes no arguments.
    if !m.is_dir() || m.uid() != unsafe { libc::geteuid() } || m.mode() & 0o077 != 0 {
        return Err(io::Error::other("project directory must be private and owned by this user"));
    }
    Ok(())
}

impl Project {
    pub(super) fn configured(model: &Path) -> Option<Self> {
        let dir = std::env::var_os("OCAK_QWEN4_PROJECT_DIR").filter(|p| !p.is_empty())?;
        match Self::open(Path::new(&dir), model) {
            Ok(p) => Some(p),
            Err(e) => {
                eprintln!("ocak: project cache disabled: {e}");
                None
            }
        }
    }

    fn open(dir: &Path, model: &Path) -> io::Result<Self> {
        private_dir(dir)?;
        let mut h = Sha256::new();
        h.update(MAGIC);
        for path in ocak_gguf::model_files(model) {
            let path = path.canonicalize()?;
            let m = path.metadata()?;
            h.update(path.as_os_str().as_encoded_bytes());
            for v in [m.dev(), m.ino(), m.len(), m.ctime() as u64, m.ctime_nsec() as u64] {
                h.update(v.to_le_bytes());
            }
        }
        // Invalidate across binary changes, including kernel/layout changes.
        h.update(Sha256::digest(fs::read(std::env::current_exe()?)?));
        for key in [
            "OCAK_KV_QUANT",
            "OCAK_QWEN4_DENSE",
            "OCAK_QWEN4_LAYERS",
            "OCAK_QWEN4_PB",
            "OCAK_QWEN4_SHORT_PREFILL",
        ] {
            h.update(format!("{key}={:?}", std::env::var_os(key)));
        }
        Ok(Self {
            file: dir.join("project.q4"),
            key: h.finalize().into(),
            prepared: None,
        })
    }

    // A companion file is useful only for the exact base that produced it. The
    // header includes the model, token digest and verified body checksum.
    fn tail(&self, base: usize) -> Option<Self> {
        if !std::env::var("OCAK_QWEN4_PROJECT_TAIL").is_ok_and(|v| v == "1") {
            return None;
        }
        let (_, _, hdr) = self.header().ok()??;
        if hdr[16..48] != self.key || hdr[8..16] != (base as u64).to_le_bytes() {
            return None;
        }
        Some(Self {
            file: self.file.with_file_name("project-tail.q4"),
            key: Sha256::digest(hdr).into(),
            prepared: None,
        })
    }

    fn store(&self, tokens: &[u32], body: &[u8]) -> io::Result<()> {
        self.atomic_write(|f| {
            f.write_all(MAGIC)?;
            f.write_all(&(tokens.len() as u64).to_le_bytes())?;
            f.write_all(&self.key)?;
            f.write_all(&Sha256::digest(bytemuck::cast_slice(tokens)))?;
            f.write_all(&checksum(body))?;
            f.write_all(body)?;
            Ok(())
        })
    }

    fn atomic_write(&self, write: impl FnOnce(&mut File) -> io::Result<()>) -> io::Result<()> {
        let dir = self.file.parent().unwrap();
        private_dir(dir)?;
        let tmp = dir.join(format!(
            ".project-{}-{}.tmp",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let mut f = OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)?;
        let result = (|| {
            write(&mut f)?;
            f.sync_all()?;
            fs::rename(&tmp, &self.file)?;
            File::open(dir)?.sync_all()
        })();
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result
    }

    fn header(&self) -> io::Result<Option<(File, u64, [u8; HEADER])>> {
        let mut f = match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&self.file)
        {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let m = f.metadata()?;
        if !m.is_file() || m.mode() & 0o077 != 0 || m.uid() != self.file.parent().unwrap().metadata()?.uid() {
            return Err(io::Error::other("unsafe checkpoint permissions"));
        }
        let mut hdr = [0u8; HEADER];
        f.read_exact(&mut hdr)?;
        Ok(Some((f, m.len(), hdr)))
    }

    // Speculate only on a private, matching snapshot. The request must still match
    // the current header (including checksum), exact prefix and computed layout.
    pub(super) fn prepare(&mut self) {
        let start = Instant::now();
        let Ok(Some((mut f, len, hdr))) = self.header() else { return };
        if &hdr[..8] != MAGIC || hdr[16..48] != self.key || !(HEADER as u64..=1 << 30).contains(&len) {
            return;
        }
        let Ok(mut data) = allocate(len as usize - HEADER) else { return };
        if f.read_exact(&mut data).is_ok() && checksum(&data) == hdr[80..] {
            self.prepared = Some((hdr, data));
            if std::env::var_os("OCAK_QWEN4_TIMINGS").is_some() {
                eprintln!("[q4-load] checkpoint_read_verify_ms={:.2}", start.elapsed().as_secs_f64() * 1000.);
            }
        }
    }

    fn load(&mut self, base: usize, tokens: &[u32], size: impl FnOnce(usize) -> Option<usize>) -> io::Result<Option<(usize, Vec<u8>)>> {
        let prepared = self.prepared.take();
        let Some((mut f, file_len, hdr)) = self.header()? else {
            return Ok(None);
        };
        let n = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
        if &hdr[..8] != MAGIC
            || hdr[16..48] != self.key
            || n < MIN
            || n >= tokens.len()
            || !valid_boundary(base, n)
            || hdr[48..80] != Sha256::digest(bytemuck::cast_slice(&tokens[..n]))[..]
        {
            return Ok(None);
        }
        let Some(len) = size(n) else { return Ok(None) };
        if file_len != HEADER as u64 + len as u64 {
            return Err(io::Error::other("wrong checkpoint length"));
        }
        if let Some((original, data)) = prepared {
            if original == hdr && data.len() == len {
                return Ok(Some((n, data)));
            }
        }
        let mut data = allocate(len)?;
        f.read_exact(&mut data)?;
        if checksum(&data) != hdr[80..] {
            return Err(io::Error::other("checkpoint checksum mismatch"));
        }
        Ok(Some((n, data)))
    }
}

fn allocate(n: usize) -> io::Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(io::Error::other)?;
    v.resize(n, 0);
    Ok(v)
}

// SHA-256 over ordered, independently hashed 1 MiB chunks.
fn checksum(body: &[u8]) -> [u8; 32] {
    let leaves: Vec<[u8; 32]> = body.par_chunks(1 << 20).map(|p| Sha256::digest(p).into()).collect();
    Sha256::digest(bytemuck::cast_slice(&leaves)).into()
}

fn valid_boundary(base: usize, n: usize) -> bool {
    if base == 0 {
        n.is_multiple_of(BLOCK)
    } else {
        base.is_multiple_of(BLOCK) && n > base && n - base <= BLOCK
    }
}

// (byte offset, byte count) for complete pages and the written rows of
// each K and V plane of the final partial page. Never serialize unused slots.
fn pages(base: usize, n: usize, k: usize, v: usize) -> [(usize, usize); 3] {
    let end = n / 16 * 16;
    let last = end * (k + v);
    [
        (base * (k + v), (end - base) * (k + v)),
        (last, n % 16 * k),
        (last + 16 * k, n % 16 * v),
    ]
}

impl Qwen4VkExec {
    fn layout(&self, base: usize, n: usize) -> Option<(usize, Vec<(&Buffer, usize, usize)>)> {
        if !valid_boundary(base, n) {
            return None;
        }
        let (width, streams, _, n_kv, hd, _) = self.cpu.dims();
        let (_, dim, _, pool) = self.cpu.idx_params();
        let hist = if self.ple_layer.is_some() {
            (self.ple_conv.0 as usize - 1) * self.ple_conv.1 as usize * streams * width
        } else {
            0
        };
        let mut linear = 16 + 4 * (n + hist);
        let mut buffers = Vec::new();
        let (k, v) = ocak_vk::kv_row_words(n_kv, hd);
        if pool != 0 && !n.is_multiple_of(pool) {
            buffers.push((&self.b.pos3_all, n / pool * pool * 12, n % pool * 12));
        }
        for l in &self.layers {
            match &l.mixer {
                GMixer::Linear { conv_state, ssm_state, .. } => linear += (conv_state.size() + ssm_state.size()) as usize,
                GMixer::Full { kv, idx, .. } => {
                    for (off, len) in pages(base, n, k * 4, v * 4) {
                        if len > 0 {
                            buffers.push((kv, off, len));
                        }
                    }
                    if let Some(ix) = idx {
                        if pool == 0 || !base.is_multiple_of(pool) || (base == 0 && !n.is_multiple_of(pool)) {
                            return None;
                        }
                        buffers.push((&ix.pooled, base / pool * dim * 4, (n / pool - base / pool) * dim * 4));
                        if !n.is_multiple_of(pool) {
                            buffers.push((&ix.raw, n / pool * pool * dim * 4, n % pool * dim * 4));
                        }
                    }
                }
            }
        }
        if buffers.iter().any(|(b, off, len)| (off + len) as u64 > b.size()) {
            return None;
        }
        Some((linear, buffers))
    }

    pub(super) fn write_project(&self, base: usize, tokens: &[u32], blob: &[u8]) -> Result<(), EngineError> {
        let Some(project) = &self.project else { return Ok(()) };
        let companion;
        let project = if base > 0 {
            let Some(tail) = project.tail(base) else { return Ok(()) };
            companion = tail;
            &companion
        } else {
            project
        };
        let start = Instant::now();
        let Some((linear, buffers)) = self.layout(base, tokens.len()) else {
            return Ok(());
        };
        if linear != blob.len() {
            return Ok(());
        }
        let len = linear + buffers.iter().map(|(_, _, n)| *n).sum::<usize>();
        let mut body = match allocate(len) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("ocak: project allocation failed: {e}");
                return Ok(());
            }
        };
        body[..linear].copy_from_slice(blob);
        let mut at = linear;
        for (buf, off, len) in buffers {
            self.ctx.download(buf, off as u64, &mut body[at..at + len]).map_err(be)?;
            at += len;
        }
        match project.store(tokens, &body) {
            Ok(()) => eprintln!(
                "[project] saved tokens={} bytes={} ms={:.3}",
                tokens.len(),
                HEADER + len,
                start.elapsed().as_secs_f64() * 1000.
            ),
            Err(e) => eprintln!("ocak: project write skipped: {e}"),
        }
        Ok(())
    }

    pub(super) fn read_project(&mut self, base: usize, tokens: &[u32]) -> Result<Option<(usize, Vec<u8>)>, EngineError> {
        let candidate = if base == 0 {
            self.project.take()
        } else {
            self.project.as_ref().and_then(|p| p.tail(base))
        };
        let Some(mut project) = candidate else { return Ok(None) };
        let start = Instant::now();
        let result = project.load(base, tokens, |n| {
            let (linear, bufs) = self.layout(base, n)?;
            Some(linear + bufs.iter().map(|(_, _, n)| *n).sum::<usize>())
        });
        if base == 0 {
            self.project = Some(project);
        }
        let (n, mut body) = match result {
            Ok(Some(pair)) => pair,
            Ok(None) => return Ok(None),
            Err(e) => {
                eprintln!("ocak: ignoring project checkpoint: {e}");
                return Ok(None);
            }
        };
        let read = start.elapsed();
        let (linear, buffers) = self.layout(base, n).unwrap();
        if body[..8] != (n as u64).to_le_bytes() || body[8..8 + n * 4] != *bytemuck::cast_slice::<u32, u8>(&tokens[..n]) {
            return Ok(None);
        }
        let mut at = linear;
        for (buf, off, len) in buffers {
            for (i, piece) in body[at..at + len].chunks(CHUNK).enumerate() {
                self.ctx.upload_async(buf, (off + i * CHUNK) as u64, piece).map_err(be)?;
            }
            at += len;
        }
        self.ctx.upload_flush();
        let bytes = body.len() + HEADER;
        body.truncate(linear);
        body.shrink_to_fit();
        if !self.import_linear_state(&body)? {
            return Ok(None);
        }
        eprintln!(
            "[project] restored tokens={n} bytes={bytes} read_verify_ms={:.3} ms={:.3}",
            read.as_secs_f64() * 1000.,
            start.elapsed().as_secs_f64() * 1000.
        );
        if base == 0 {
            self.predictor = predict::Predictor::open(self, tokens, n);
        }
        Ok(Some((n, body)))
    }
}

pub(super) fn boundary(end: usize, cached: usize) -> Option<usize> {
    let n = end.saturating_sub(1) / BLOCK * BLOCK;
    (n >= cached.saturating_add(MIN)).then_some(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    struct Scratch(PathBuf);
    impl Scratch {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "ocak-project-{tag}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::DirBuilder::new().mode(0o700).create(&path).unwrap();
            Self(path)
        }
        fn project(&self) -> Project {
            Project {
                file: self.0.join("project.q4"),
                key: [42; 32],
                prepared: None,
            }
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn extension_only_serializes_written_kv_rows() {
        // K8/V4 example with different row sizes. No bytes from the base or
        // the unwritten end of either plane can be persisted.
        let base = 65536;
        for extra in 1..=BLOCK {
            let at = base * 14;
            let ranges = pages(base, base + extra, 9, 5);
            let mut rows = Vec::new();
            for (off, len) in ranges {
                rows.extend(off..off + len);
            }
            let mut expected = Vec::new();
            for start in (0..extra).step_by(16) {
                let page = at + start * 14;
                let n = 16.min(extra - start);
                expected.extend(page..page + 9 * n);
                expected.extend(page + 144..page + 144 + 5 * n);
            }
            assert_eq!(rows, expected);
        }
    }

    #[test]
    fn extension_requires_its_base_and_exact_tokens() {
        let dir = Scratch::new("tail");
        let mut p = dir.project();
        let mut ids = vec![42; MIN + 25];
        let n = MIN + 20;
        p.store(&ids[..n], b"tail").unwrap();
        assert_eq!(p.load(MIN, &ids, |_| Some(4)).unwrap(), Some((n, b"tail".to_vec())));
        for base in [0, MIN - 1, MIN - BLOCK, MIN + BLOCK] {
            assert!(p.load(base, &ids, |_| panic!()).unwrap().is_none());
        }
        ids[n - 1] = 1;
        assert!(p.load(MIN, &ids, |_| panic!()).unwrap().is_none());
        assert!(!valid_boundary(MIN, MIN));
        assert!(valid_boundary(MIN, MIN + BLOCK));
        assert!(!valid_boundary(MIN, MIN + BLOCK + 1));
    }

    #[test]
    fn only_aligned_new_prefixes_are_saved() {
        assert_eq!(boundary(65544, 0), Some(65536));
        assert_eq!(boundary(65544, 65536), None);
        assert_eq!(boundary(4096, 0), None);
        assert_eq!(boundary(4097, 0), Some(4096));
        assert_eq!(boundary(8193, 4096), Some(8192));
    }

    #[test]
    fn project_requires_exact_prefix_and_fresh_logits() {
        let dir = Scratch::new("match");
        let mut p = dir.project();
        let mut ids = vec![7; MIN + 1];
        assert!(p.load(0, &ids, |_| None).unwrap().is_none());
        p.store(&ids[..MIN], b"old").unwrap();
        p.prepare();
        assert!(p.prepared.is_some());
        p.store(&ids[..MIN], b"new").unwrap();
        ids[MIN] = 99;
        assert_eq!(p.load(0, &ids, |_| Some(3)).unwrap(), Some((MIN, b"new".to_vec())));
        assert!(p.load(0, &ids[..MIN], |_| panic!()).unwrap().is_none());
        ids[1] = 0;
        p.prepare();
        assert!(p.load(0, &ids, |_| panic!()).unwrap().is_none());
        assert_eq!(p.file.metadata().unwrap().mode() & 0o077, 0);
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
    }

    #[test]
    fn detects_corruption_truncation_and_wrong_layout() {
        let dir = Scratch::new("bad");
        let mut p = dir.project();
        let ids = vec![9; MIN + 1];
        p.store(&ids[..MIN], b"state").unwrap();
        assert!(p.load(0, &ids, |_| Some(4)).is_err());
        let mut data = fs::read(&p.file).unwrap();
        data[HEADER] ^= 1;
        fs::write(&p.file, &data).unwrap();
        p.prepare();
        assert!(p.prepared.is_none());
        assert!(p.load(0, &ids, |_| Some(5)).is_err());
        fs::write(&p.file, &data[..HEADER - 1]).unwrap();
        assert!(p.load(0, &ids, |_| Some(5)).is_err());
    }

    #[test]
    fn rejects_public_directory_and_symlink() {
        let dir = Scratch::new("permissions");
        fs::set_permissions(&dir.0, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(private_dir(&dir.0).is_err());
        let mut p = dir.project();
        std::os::unix::fs::symlink("/dev/null", &p.file).unwrap();
        assert!(p.load(0, &[0], |_| None).is_err());
    }

    #[test]
    fn second_model_shard_invalidates_snapshot() {
        let dir = Scratch::new("shards");
        let a = dir.0.join("a-00001-of-00002.gguf");
        let b = dir.0.join("a-00002-of-00002.gguf");
        fs::write(&a, b"first").unwrap();
        fs::write(&b, b"second").unwrap();
        let p = Project::open(&dir.0, &a).unwrap();
        let ids = vec![7; MIN + 1];
        p.store(&ids[..MIN], b"state").unwrap();
        fs::write(&b, b"replaced").unwrap();
        let mut q = Project::open(&dir.0, &a).unwrap();
        assert!(q.load(0, &ids, |_| panic!()).unwrap().is_none());
    }
}
