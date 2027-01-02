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
zero = "    unsafe { std::ptr::write_bytes(momentum.as_mut_ptr(), 0, momentum.len()) }"
comment = "    // SAFETY: the slice contains initialized f32 values, and all-zero bits are +0.0."
clear_first = replace_once(
    candidate, f"{copy}\n{comment}\n{zero}", f"{comment}\n{zero};\n{copy}"
)


def copy_in_spans(kib: int) -> str:
    return replace_once(
        candidate,
        copy,
        f"    const COPY_FLOATS: usize = {kib} * 1024 / size_of::<f32>();\n"
        "    for (destination, source) in weights.chunks_mut(COPY_FLOATS).zip(state.chunks(COPY_FLOATS)) {\n"
        "        destination.copy_from_slice(source);\n"
        "    }",
    )


small_blocks = replace_once(candidate, "64 * 1024 / size_of::<f32>()", "32 * 1024 / size_of::<f32>()")
modules = dict(
    original=original,
    candidate=candidate,
    copy8=copy_in_spans(8),
    copy16=copy_in_spans(16),
    small_blocks=small_blocks,
    clear_first=clear_first,
)
example = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "crates/soma-runtime/examples/snapshot_restore_diagnostic.rs"
)
example.parent.mkdir(parents=True, exist_ok=True)
with example.open("x") as output:
    for name, implementation in modules.items():
        output.write(f"mod {name} {{\n{implementation}}}\n")
    output.write(Path("tools/snapshot-restore-diagnostic.rs").read_text())
