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
four = replace_once(candidate, "let group: [_; 2]", "let group: [_; 4]")
joint = replace_once(
    candidate,
    "    weights.copy_from_slice(state);\n"
    "    // SAFETY: the slice contains initialized f32 values, and all-zero bits are +0.0.\n"
    "    unsafe { std::ptr::write_bytes(momentum.as_mut_ptr(), 0, momentum.len()) }",
    "    for ((weight, momentum), &value) in weights.iter_mut().zip(momentum).zip(state) {\n"
    "        *weight = value;\n"
    "        *momentum = 0.0;\n"
    "    }",
)
cache_sized = replace_once(original, "64 * 1024 / size_of::<f32>()", "128 * 1024 / size_of::<f32>()")
modules = dict(original=original, candidate=candidate, four=four, joint=joint, cache_sized=cache_sized)
example = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "crates/soma-runtime/examples/snapshot_restore_diagnostic.rs"
)
example.parent.mkdir(parents=True, exist_ok=True)
with example.open("x") as output:
    for name, implementation in modules.items():
        output.write(f"mod {name} {{\n{implementation}}}\n")
    output.write(Path("tools/snapshot-restore-diagnostic.rs").read_text())
