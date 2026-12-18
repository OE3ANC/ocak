//! Qwen4 snapshots share one position-indexed attention cache. Only ancestors of the
//! current sequence are valid. A divergent suffix must be forgotten before any writes.
#[derive(Default)]
pub(crate) struct Checkpoints {
    budget: usize,
    entries: Vec<(Vec<u32>, Vec<u8>)>,
}

impl Checkpoints {
    pub fn from_env() -> Self {
        let mb = std::env::var("OCAK_QWEN4_CHECKPOINT_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        Self {
            budget: mb.saturating_mul(1024 * 1024),
            entries: Vec::new(),
        }
    }

    pub fn enabled(&self) -> bool {
        self.budget > 0
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    // One extra split near the end of a large document, not one per block. Leave
    // slack for an edited question and avoid splitting tiny follow-up suffixes.
    pub fn anchor(end: usize, cached: usize) -> Option<usize> {
        let k = end.saturating_sub(128) / 512 * 512;
        (k >= 1024 && k >= cached.saturating_add(512)).then_some(k)
    }

    pub fn insert(&mut self, tokens: &[u32], blob: Vec<u8>) {
        let size = |(ids, bytes): &(Vec<u32>, Vec<u8>)| ids.capacity() * 4 + bytes.capacity();
        let entry = (tokens.to_vec(), blob);
        if size(&entry) > self.budget {
            return;
        }
        let mut used = self.entries.iter().map(size).sum::<usize>();
        while used > self.budget - size(&entry) {
            used -= size(&self.entries.remove(0));
        }
        debug_assert!(self
            .entries
            .last()
            .is_none_or(|(ids, _)| ids.len() < tokens.len() && tokens.starts_with(ids)));
        self.entries.push(entry);
    }

    // Always evaluate at least the last token to produce fresh logits.
    pub fn select(&mut self, tokens: &[u32]) -> Option<(usize, &[u8])> {
        while let Some((ids, _)) = self.entries.last() {
            if ids.len() < tokens.len() && tokens.starts_with(ids) {
                break;
            }
            self.entries.pop();
        }
        self.entries.last().map(|(ids, state)| (ids.len(), state.as_slice()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branching_discards_overwritten_suffix() {
        let mut c = Checkpoints {
            budget: 100,
            ..Default::default()
        };
        c.insert(&[1], vec![1]);
        c.insert(&[1, 2], vec![2]);
        assert_eq!(c.select(&[1, 2, 3]).unwrap().0, 2);
        assert_eq!(c.select(&[1, 9]).unwrap().0, 1);
        assert_eq!(c.select(&[1, 2, 3]).unwrap().0, 1);
        assert!(c.select(&[1]).is_none());
        c.insert(&[1], vec![1]);
        assert!(c.select(&[2, 1]).is_none());
    }

    #[test]
    fn budget_includes_tokens_and_state() {
        let mut c = Checkpoints {
            budget: 10,
            ..Default::default()
        };
        c.insert(&[1], vec![1]);
        c.insert(&[1, 2], vec![2]);
        c.insert(&[1, 2, 3], vec![3]);
        assert_eq!(c.select(&[1, 2, 3, 4]).unwrap().0, 2);
        assert!(c.select(&[1, 9]).is_none());
    }

    #[test]
    fn no_redundant_split() {
        assert_eq!(Checkpoints::anchor(4097, 0), Some(3584));
        assert_eq!(Checkpoints::anchor(4097, 3584), None);
        assert_eq!(Checkpoints::anchor(90, 0), None);
    }
}
