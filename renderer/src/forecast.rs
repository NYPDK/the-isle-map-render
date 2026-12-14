//! Predict remaining leaf work from scene density. Use saved tiles as the clock
//! so overlapping CPU, GPU and file work is only charged once.
use std::time::Instant;

#[derive(Default)]
struct Group {
    left: u32,
    samples: u32,
    seconds: f64,
}

pub struct Forecast {
    groups: [Group; 3],
    first_write: Option<Instant>,
    last: Option<(Instant, f64)>,
}

impl Forecast {
    pub fn new() -> Self {
        Self {
            groups: Default::default(),
            first_write: None,
            last: None,
        }
    }

    pub fn group(density: f32) -> usize {
        if density == 0. {
            0
        } else if density < 150. {
            1
        } else {
            2
        }
    }

    pub fn add(&mut self, group: usize) {
        self.groups[group].left += 1;
    }

    pub fn written(&mut self, group: usize, secs: f64, now: Instant) -> Option<f64> {
        let g = &mut self.groups[group];
        g.left = g.left.checked_sub(1)?;
        // Exclude driver startup, shader compilation and the first cold upload.
        let first = *self.first_write.get_or_insert(now);
        if first == now {
            return None;
        }
        g.seconds += secs.max(0.001);
        g.samples += 1;
        let samples = self.groups.iter().map(|g| g.samples).sum::<u32>();
        let left = self.groups.iter().map(|g| g.left).sum::<u32>();
        if left == 0 {
            return Some(0.);
        }
        let unknown = self
            .groups
            .iter()
            .filter(|g| g.samples == 0)
            .map(|g| g.left)
            .sum::<u32>();
        // Don't extrapolate across the whole island from a few empty ocean tiles.
        if samples < 5 || (unknown > left / 5 && self.last.is_none()) {
            return None;
        }
        let measured = self.groups.iter().map(|g| g.seconds).sum::<f64>();
        let typical = measured / f64::from(samples);
        let remaining = self
            .groups
            .iter()
            .map(|g| {
                let seconds = if g.samples == 0 {
                    typical
                } else {
                    g.seconds / f64::from(g.samples)
                };
                seconds * f64::from(g.left)
            })
            .sum::<f64>();
        let raw = remaining * now.duration_since(first).as_secs_f64() / measured;
        // Let the clock run between updates and damp corrections from atypical
        // blocks. Converge quickly for the last few files.
        let eta = if let Some((previous, estimate)) = self.last {
            let expected = (estimate - now.duration_since(previous).as_secs_f64()).max(0.);
            let weight = (3. / f64::from(left)).clamp(0.12, 1.);
            expected + weight * (raw - expected)
        } else {
            raw
        };
        self.last = Some((now, eta));
        Some(eta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn forecasts_remaining_mix_and_counts_overlap_only_once() {
        let mut f = Forecast::new();
        for _ in 0..8 {
            f.add(0);
        }
        for _ in 0..21 {
            f.add(2);
        }
        let start = Instant::now();
        for i in 0..8 {
            assert_eq!(f.written(0, 2., start + Duration::from_secs(i)), None);
        }
        let eta = f.written(2, 8., start + Duration::from_secs(11)).unwrap();
        // Twenty dense tiles, four wall seconds each. Ocean is finished.
        assert!((eta - 80.).abs() < 0.001);
        assert!(f.written(2, 30., start + Duration::from_secs(26)).unwrap() < 90.);
        for i in 0..18 {
            f.written(2, 8., start + Duration::from_secs(30 + 4 * i));
        }
        assert_eq!(f.written(2, 8., start + Duration::from_secs(102)), Some(0.));
    }
}
