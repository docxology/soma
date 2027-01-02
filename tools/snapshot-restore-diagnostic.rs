// Temporary diagnostic run. Do not include in the production PR diff.
use soma_runtime::plasticity::TitansFastWeightCortex;
use soma_runtime::steering::FastWeightSnapshot;
use std::arch::x86_64::{_mm_loadu_ps, _mm_setzero_ps, _mm_stream_ps};
use std::hint::black_box;
use std::time::Instant;

type Restore = fn(&[f32], &mut [f32], &mut [f32]) -> bool;
const STRATEGIES: [(&str, Restore); 5] = [
    ("main", original::restore_snapshot_parallel),
    ("two-64KiB", candidate::restore_snapshot_parallel),
    ("stream-clear", stream_clear::restore_snapshot_parallel),
    ("stream-both", stream_both::restore_snapshot_parallel),
    ("clear-first", clear_first::restore_snapshot_parallel),
];
const SAMPLES: usize = 20;
const TRIALS: usize = 21;
const LIMIT: f64 = 200.0;

#[repr(C, align(64))]
struct Line([f32; 16]);

fn stream_zero(dst: &mut [f32]) {
    // Line consists solely of initialized f32s and has no extra bytes.
    let (head, lines, tail) = unsafe { dst.align_to_mut::<Line>() };
    head.fill(0.0);
    tail.fill(0.0);
    // Each line is 64-byte aligned and each store writes 16 disjoint bytes.
    unsafe {
        let zero = _mm_setzero_ps();
        for line in lines {
            for offset in [0, 4, 8, 12] {
                _mm_stream_ps(line.0.as_mut_ptr().add(offset), zero);
            }
        }
    }
}

fn stream_copy(src: &[f32], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    // Line consists solely of initialized f32s and has no extra bytes.
    let (head, lines, tail) = unsafe { dst.align_to_mut::<Line>() };
    let (src_head, remainder) = src.split_at(head.len());
    let (src_lines, src_tail) = remainder.split_at(lines.len() * 16);
    head.copy_from_slice(src_head);
    tail.copy_from_slice(src_tail);
    // The source loads are in bounds and can be unaligned. Destination lines
    // are 64-byte aligned and the queue fences before returning ownership.
    unsafe {
        for (source, line) in src_lines.chunks_exact(16).zip(lines) {
            for offset in [0, 4, 8, 12] {
                let value = _mm_loadu_ps(source.as_ptr().add(offset));
                _mm_stream_ps(line.0.as_mut_ptr().add(offset), value);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Dirty {
    Warm,
    Full,
    Sparse,
}

fn build_source() -> FastWeightSnapshot {
    let dim = 1024;
    let mut learned = TitansFastWeightCortex::new(dim);
    learned.surprise_threshold = 0.05;
    let key: Vec<f32> = (0..dim).map(|i| ((i % 29) as f32 - 14.0) * 0.02).collect();
    let value: Vec<f32> = (0..dim).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
    assert!(learned.update_from_surprise(&key, &value, 0.9));
    assert!(learned.update_from_surprise(&key, &value, 0.8));
    learned.fast_weights[0] = -0.0;
    FastWeightSnapshot::new("coder_skill", dim, learned.fast_weights.clone()).unwrap()
}

fn verify(source: &[f32], weights: &[f32], momentum: &[f32]) {
    assert_eq!(source.len(), weights.len());
    assert_eq!(source.len(), momentum.len());
    assert!(
        source
            .iter()
            .zip(weights)
            .all(|(src, dst)| src.to_bits() == dst.to_bits())
    );
    assert!(momentum.iter().all(|value| value.to_bits() == 0));
}

fn correctness(restore: Restore, source: &[f32]) {
    let mut source = source.to_vec();
    source.extend([
        -0.0,
        f32::from_bits(0x7fc0_0042),
        f32::from_bits(1),
        -1.75,
        42.0,
        0.0,
        f32::MAX,
    ]);
    for phase in [0, 1, 8, 15] {
        let mut weights = vec![3.25; source.len() + phase];
        let mut momentum = vec![-1.75; source.len() + phase];
        for _ in 0..2 {
            weights[phase..].fill(1.25);
            momentum[phase..].fill(-0.0);
            assert!(restore(
                &source,
                &mut weights[phase..],
                &mut momentum[phase..]
            ));
            verify(&source, &weights[phase..], &momentum[phase..]);
            assert!(weights[..phase].iter().all(|&value| value == 3.25));
            assert!(momentum[..phase].iter().all(|&value| value == -1.75));
        }
    }
}

fn trial(snapshot: &FastWeightSnapshot, dirty: Dirty, restore: Restore) -> (f64, usize) {
    let mut cortex = TitansFastWeightCortex::new(snapshot.dim);
    cortex.fast_weights.fill(3.25);
    cortex.momentum.fill(-1.75);
    let source = snapshot.state_matrix.as_slice();
    let weights = &mut cortex.fast_weights;
    let momentum = &mut cortex.momentum;
    assert!(restore(source, weights, momentum));
    let mut samples = [0.0; SAMPLES];
    for (idx, elapsed) in samples.iter_mut().enumerate() {
        match dirty {
            Dirty::Warm => {}
            Dirty::Full => {
                weights.fill(2.5 + idx as f32);
                momentum.fill(-1.75 - idx as f32);
            }
            Dirty::Sparse => {
                for index in (idx..source.len()).step_by(997) {
                    weights[index] = 2.5 + idx as f32;
                    momentum[index] = -1.75 - idx as f32;
                }
            }
        }
        black_box((&mut *weights, &mut *momentum));
        let start = Instant::now();
        let rendered = restore(source, weights, momentum);
        *elapsed = start.elapsed().as_secs_f64() * 1e6;
        assert!(rendered);
    }
    verify(source, weights, momentum);
    samples.sort_unstable_by(f64::total_cmp);
    (
        samples[SAMPLES / 2],
        samples.iter().filter(|&&sample| sample < LIMIT).count(),
    )
}

fn main() {
    let cpus = std::thread::available_parallelism().unwrap().get();
    println!(
        "target={}-{} available_cpus={cpus} samples={SAMPLES} trials={TRIALS}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    assert!(cpus >= 4, "production queue requires at least four CPUs");
    let directory = tempfile::TempDir::new().unwrap();
    let path = directory.path().join("fast_weight_snapshot.safetensors");
    build_source().save_safetensors(&path).unwrap();

    let source = FastWeightSnapshot::load_safetensors_mmap(&path, "coder_skill").unwrap();
    for (_, restore) in STRATEGIES {
        correctness(restore, &source.state_matrix);
    }
    let fixtures = [Dirty::Warm, Dirty::Full, Dirty::Sparse];
    let mut medians = vec![vec![Vec::new(); STRATEGIES.len()]; fixtures.len()];
    let mut sample_passes = vec![vec![0; STRATEGIES.len()]; fixtures.len()];
    for attempt in 0..TRIALS {
        for offset in 0..fixtures.len() {
            let case = (attempt + offset) % fixtures.len();
            for position in 0..STRATEGIES.len() {
                let index = (attempt + offset + position) % STRATEGIES.len();
                let snapshot =
                    FastWeightSnapshot::load_safetensors_mmap(&path, "coder_skill").unwrap();
                let (median, samples_below_limit) =
                    trial(&snapshot, fixtures[case], STRATEGIES[index].1);
                medians[case][index].push(median);
                sample_passes[case][index] += samples_below_limit;
            }
        }
    }
    for (case, dirty) in fixtures.into_iter().enumerate() {
        let baseline = medians[case][0].clone();
        for (index, (name, _)) in STRATEGIES.into_iter().enumerate() {
            let times = &mut medians[case][index];
            let wins = times
                .iter()
                .zip(&baseline)
                .filter(|(time, base)| time < base)
                .count();
            let passes = times.iter().filter(|&&time| time < LIMIT).count();
            times.sort_unstable_by(f64::total_cmp);
            println!(
                "fixture={dirty:?} strategy={name} p50_us={:.2} p90_us={:.2} trial_passes={passes}/{TRIALS} sample_passes={}/{} paired_wins={wins}/{TRIALS}",
                times[TRIALS / 2],
                times[TRIALS * 9 / 10],
                sample_passes[case][index],
                TRIALS * SAMPLES,
            );
        }
    }
}
