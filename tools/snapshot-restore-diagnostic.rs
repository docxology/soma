// Temporary same-runner snapshot restore experiment. See the diagnostic workflow job.
use std::hint::black_box;
use std::time::Instant;

type Restore = fn(&[f32], &mut [f32], &mut [f32]) -> bool;

const STRATEGIES: [(&str, Restore); 5] = [
    ("main-one-64KiB", original::restore_snapshot_parallel),
    ("candidate-two-64KiB", candidate::restore_snapshot_parallel),
    ("four-64KiB", four::restore_snapshot_parallel),
    ("joint-two-64KiB", joint::restore_snapshot_parallel),
    ("one-128KiB", cache_sized::restore_snapshot_parallel),
];
const SAMPLES: usize = 20;
const TRIALS: usize = 21;
const BUDGET_US: f64 = 200.0;

fn fixture(len: usize) -> Vec<f32> {
    [
        -0.0,
        0.0,
        f32::from_bits(1),
        f32::from_bits(0x7fc0_0042),
        -1.75,
        3.25,
    ]
    .into_iter()
    .cycle()
    .take(len)
    .collect()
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

fn check_bits(restore: Restore) {
    for len in [1_048_576, 1_048_583] {
        let source = fixture(len);
        let mut weights = vec![3.125; len];
        let mut momentum = vec![-0.0; len];
        // Start each traversal with independently dirty destinations.
        for _ in 0..2 {
            weights.fill(3.125);
            momentum.fill(-1.375);
            assert!(restore(&source, &mut weights, &mut momentum));
            assert_restored(&source, &weights, &momentum);
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Fixture {
    Warm,
    FullDirty,
    SparseDirty,
}

fn run_trial(restore: Restore, source: &[f32], fixture: Fixture) -> (f64, usize) {
    let mut weights = vec![3.125; source.len()];
    let mut momentum = vec![-1.375; source.len()];
    assert!(restore(source, &mut weights, &mut momentum));
    let mut samples = [0.0; SAMPLES];
    for (sample, elapsed) in samples.iter_mut().enumerate() {
        match fixture {
            Fixture::Warm => {}
            Fixture::FullDirty => {
                weights.fill(2.125 + sample as f32);
                momentum.fill(-1.375 - sample as f32);
            }
            Fixture::SparseDirty => {
                for index in (sample..source.len()).step_by(997) {
                    weights[index] = 2.125 + sample as f32;
                    momentum[index] = -1.375 - sample as f32;
                }
            }
        }
        black_box((&mut weights, &mut momentum));
        let start = Instant::now();
        let dispatched = restore(source, &mut weights, &mut momentum);
        *elapsed = start.elapsed().as_secs_f64() * 1e6;
        assert!(dispatched);
    }
    assert_restored(source, &weights, &momentum);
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
    for (_, restore) in STRATEGIES {
        check_bits(restore);
    }

    for len in [1_048_576, 1_048_583] {
        let source = fixture(len);
        for mode in [Fixture::Warm, Fixture::FullDirty, Fixture::SparseDirty] {
            let mut medians: [Vec<f64>; STRATEGIES.len()] = std::array::from_fn(|_| Vec::new());
            let mut sample_passes = [0; STRATEGIES.len()];
            for trial in 0..TRIALS {
                for offset in 0..STRATEGIES.len() {
                    let index = (trial + offset) % STRATEGIES.len();
                    let (median, samples_below_budget) =
                        run_trial(STRATEGIES[index].1, &source, mode);
                    medians[index].push(median);
                    sample_passes[index] += samples_below_budget;
                }
            }
            let baseline = medians[0].clone();
            for (index, (name, _)) in STRATEGIES.into_iter().enumerate() {
                let mut deltas: Vec<_> = medians[index]
                    .iter()
                    .zip(&baseline)
                    .map(|(time, base)| time - base)
                    .collect();
                let paired_wins = deltas.iter().filter(|&&delta| delta < 0.0).count();
                deltas.sort_unstable_by(f64::total_cmp);
                let times = &mut medians[index];
                let passes = times.iter().filter(|&&time| time < BUDGET_US).count();
                times.sort_unstable_by(f64::total_cmp);
                println!(
                    "len={len} fixture={mode:?} strategy={name} p50_us={:.2} p90_us={:.2} trial_passes={passes}/{TRIALS} sample_passes={}/{} paired_wins={paired_wins}/{TRIALS} paired_delta_p50_us={:.2}",
                    times[TRIALS / 2],
                    times[TRIALS * 9 / 10],
                    sample_passes[index],
                    TRIALS * SAMPLES,
                    deltas[TRIALS / 2],
                );
            }
        }
    }
}
