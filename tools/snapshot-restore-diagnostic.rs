// Temporary same-runner layout experiment. See the diagnostic workflow job.
use std::hint::black_box;
use std::time::Instant;

type Restore = fn(&[f32], &mut [f32], &mut [f32]) -> bool;

const STRATEGIES: [(&str, Restore); 6] = [
    ("main-one-64KiB", original::restore_snapshot_parallel),
    ("candidate-two-64KiB", candidate::restore_snapshot_parallel),
    ("copy-8KiB-spans", copy8::restore_snapshot_parallel),
    ("copy-16KiB-spans", copy16::restore_snapshot_parallel),
    ("two-32KiB", small_blocks::restore_snapshot_parallel),
    ("clear-first", clear_first::restore_snapshot_parallel),
];
const LENGTHS: [usize; 2] = [1_048_576, 1_048_583];
const LAYOUTS: [(&str, Option<[usize; 3]>); 5] = [
    ("native", None),
    ("congruent", Some([0, 0, 0])),
    ("skew-weight", Some([0, 256, 0])),
    ("skew-momentum", Some([0, 0, 256])),
    ("skew-both", Some([0, 256, 512])),
];
const MODES: [Fixture; 3] = [Fixture::Warm, Fixture::FullDirty, Fixture::SparseDirty];
const SAMPLES: usize = 20;
const TRIALS: usize = 21;
const BUDGET_US: f64 = 200.0;
const PAGE: usize = 4096;

struct Buffer {
    storage: Vec<f32>,
    offset: usize,
    len: usize,
}
impl Buffer {
    fn new(len: usize, phase: Option<usize>, value: f32) -> Self {
        let padding = if phase.is_some() {
            PAGE / size_of::<f32>()
        } else {
            0
        };
        let storage = vec![value; len + padding];
        let offset = phase.map_or(0, |phase| {
            (phase + PAGE - (storage.as_ptr() as usize % PAGE)) % PAGE / size_of::<f32>()
        });
        let buffer = Self {
            storage,
            offset,
            len,
        };
        if let Some(phase) = phase {
            assert_eq!(buffer.as_slice().as_ptr() as usize % PAGE, phase);
        }
        buffer
    }

    fn as_slice(&self) -> &[f32] {
        &self.storage[self.offset..self.offset + self.len]
    }

    fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.storage[self.offset..self.offset + self.len]
    }
}

fn assert_restored(source: &[f32], weights: &[f32], momentum: &[f32]) {
    assert_eq!(weights.len(), source.len());
    assert_eq!(momentum.len(), source.len());
    assert!(
        weights
            .iter()
            .zip(source)
            .all(|(actual, expected)| actual.to_bits() == expected.to_bits())
    );
    assert!(momentum.iter().all(|value| value.to_bits() == 0));
}

#[derive(Clone, Copy, Debug)]
enum Fixture {
    Warm,
    FullDirty,
    SparseDirty,
}

fn run_trial(
    restore: Restore,
    len: usize,
    phases: Option<[usize; 3]>,
    fixture: Fixture,
) -> (f64, usize) {
    let mut input = Buffer::new(len, phases.map(|p| p[0]), 0.0);
    let mut weights = Buffer::new(len, phases.map(|p| p[1]), 3.125);
    let mut momentum = Buffer::new(len, phases.map(|p| p[2]), -1.375);
    let values = [
        -0.0,
        0.0,
        f32::from_bits(1),
        f32::from_bits(0x7fc0_0042),
        -1.75,
        3.25,
    ];
    for (slot, value) in input
        .as_mut_slice()
        .iter_mut()
        .zip(values.into_iter().cycle())
    {
        *slot = value;
    }
    let input = input.as_slice();
    let weights = weights.as_mut_slice();
    let momentum = momentum.as_mut_slice();
    assert!(restore(input, weights, momentum));
    let mut samples = [0.0; SAMPLES];
    for (sample, elapsed) in samples.iter_mut().enumerate() {
        match fixture {
            Fixture::Warm => {}
            Fixture::FullDirty => {
                weights.fill(2.125 + sample as f32);
                momentum.fill(-1.375 - sample as f32);
            }
            Fixture::SparseDirty => {
                for index in (sample..input.len()).step_by(997) {
                    weights[index] = 2.125 + sample as f32;
                    momentum[index] = -1.375 - sample as f32;
                }
            }
        }
        black_box((&mut *weights, &mut *momentum));
        let start = Instant::now();
        let dispatched = restore(input, weights, momentum);
        *elapsed = start.elapsed().as_secs_f64() * 1e6;
        assert!(dispatched);
    }
    assert_restored(input, weights, momentum);
    samples.sort_unstable_by(f64::total_cmp);
    (
        samples[SAMPLES / 2],
        samples.iter().filter(|&&sample| sample < BUDGET_US).count(),
    )
}

fn main() {
    let cpus = std::thread::available_parallelism().unwrap().get();
    println!(
        "target={}-{} available_cpus={cpus} samples={SAMPLES} trials={TRIALS}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    assert!(
        cpus >= 4,
        "production queue requires at least four available CPUs"
    );

    let cases: Vec<_> = MODES
        .into_iter()
        .flat_map(|mode| {
            LAYOUTS.into_iter().flat_map(move |(layout, phases)| {
                LENGTHS
                    .into_iter()
                    .map(move |len| (len, layout, phases, mode))
            })
        })
        .collect();
    let mut medians = vec![vec![Vec::new(); STRATEGIES.len()]; cases.len()];
    let mut sample_passes = vec![vec![0; STRATEGIES.len()]; cases.len()];
    for trial in 0..TRIALS {
        for position in 0..cases.len() {
            let case = (trial * 7 + position) % cases.len();
            let (len, _, phases, mode) = cases[case];
            for offset in 0..STRATEGIES.len() {
                let index = (trial + position + offset) % STRATEGIES.len();
                let (median, samples_below_budget) =
                    run_trial(STRATEGIES[index].1, len, phases, mode);
                medians[case][index].push(median);
                sample_passes[case][index] += samples_below_budget;
            }
        }
    }

    for (case, (len, layout, _, mode)) in cases.into_iter().enumerate() {
        let baseline = medians[case][0].clone();
        for (index, (name, _)) in STRATEGIES.into_iter().enumerate() {
            let times = &mut medians[case][index];
            let paired_wins = times
                .iter()
                .zip(&baseline)
                .filter(|(time, base)| time < base)
                .count();
            let passes = times.iter().filter(|&&time| time < BUDGET_US).count();
            times.sort_unstable_by(f64::total_cmp);
            println!(
                "len={len} layout={layout} fixture={mode:?} strategy={name} p50_us={:.2} p90_us={:.2} trial_passes={passes}/{TRIALS} sample_passes={}/{} paired_wins={paired_wins}/{TRIALS}",
                times[TRIALS / 2],
                times[TRIALS * 9 / 10],
                sample_passes[case][index],
                TRIALS * SAMPLES,
            );
        }
    }
}
