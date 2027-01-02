# Temporary same-runner snapshot restore experiment. No third-party dependencies.
from pathlib import Path
import subprocess
import sys

SOURCE = "crates/soma-runtime/src/steering.rs"
BASE = "5f1cd94c763f75f10ab31f5fa3a0de1749c68686"


def kernel(source: str) -> str:
    start = source.index("static SNAPSHOT_DISPATCH:")
    end = source.index("/// Bounded LRU pager", start)
    return source[start:end].replace(
        "fn restore_snapshot_parallel(", "pub fn restore_snapshot_parallel(", 1
    )


def replace_once(text: str, before: str, after: str) -> str:
    if text.count(before) != 1:
        raise ValueError(f"expected one instance of {before!r}")
    return text.replace(before, after, 1)


original = kernel(subprocess.check_output(["git", "show", f"{BASE}:{SOURCE}"], text=True))
candidate = kernel(Path(SOURCE).read_text())
copy = "    weights.copy_from_slice(state);"
clear = "    unsafe { std::ptr::write_bytes(momentum.as_mut_ptr(), 0, momentum.len()) }"
safety = "    // SAFETY: the slice contains initialized f32 values, and all-zero bits are +0.0."
fused = replace_once(
    candidate,
    f"{copy}\n{safety}\n{clear}",
    "    super::fused_cached(state, weights, momentum);",
)


def fixed_lanes(implementation: str) -> str:
    start = implementation.index("    restore_snapshot_queue(state, weights, momentum, reverse,")
    end = implementation.index("    true\n", start)
    return (
        implementation[:start]
        + "    super::fixed_lanes(pool, state, weights, momentum, reverse, restore_snapshot_block);\n"
        + implementation[end:]
    )


modules = dict(
    original=original,
    candidate=candidate,
    fused=fused,
    fixed=fixed_lanes(candidate),
    fixed_fused=fixed_lanes(fused),
)
example = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "crates/soma-runtime/examples/snapshot_restore_diagnostic.rs"
)
example.parent.mkdir(parents=True, exist_ok=True)
with example.open("x") as output:
    for name, implementation in modules.items():
        output.write(f"mod {name} {{\n{implementation}}}\n")
    output.write(Path("tools/snapshot-restore-diagnostic.rs").read_text())
