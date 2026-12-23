"""Parametrized Round-4 red-team and RFD4P regression matrix for colabfold-metal.

Tier-0 tests run on any platform (CPU static regression invariants + optional clang++ syntax check).
Tier-1 CLI tests run on macOS when COLABFOLD_METAL_TESTS=1 and ./cf-* binaries exist.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
METAL_TESTS = os.environ.get("COLABFOLD_METAL_TESTS") == "1" and sys.platform == "darwin"


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


# ------------------------------------------------------------------ Tier-0: static invariants

@pytest.mark.parametrize(
    ("rel", "required"),
    [
        ("core/core.h", ["struct JobFailure", "dieFatal", "struct Guard", "~Guard() { if (p) release(p); }"]),
        (
            "core/core.mm",
            [
                "throw JobFailure",
                "dieFatal",
                "struct AllocNameGuard",
                "void* old = slot.p;",
                "slot.p = nullptr;",
                "d.release(old);",
                "if (slot.p) d.release(slot.p);",
            ],
        ),
        ("core/host.h", ["parseStrictInt", "parseStrictU64", "parseStrictDouble", "parseScheduleSplit"]),
        (
            "core/host.cpp",
            [
                "catch (const JobFailure&",
                "catch (const std::exception&",
                "parseScheduleSplit",
                "fatal: failed to publish",
                "_exit(1);",
            ],
        ),
        (
            "af3/main.mm",
            [
                'parseStrictInt("--steps"',
                'parseStrictInt("--recycles"',
                'parseStrictDouble("--sigma-max"',
                'parseStrictDouble("--recycle-tolerance"',
                "InputGuard",
                "SwapPrefixGuard",
                "Af3FoldGuard",
            ],
        ),
        (
            "af3/diffusion.mm",
            [
                "#include <cstring>",
                'parseStrictDouble("--step-scale"',
                'parseStrictDouble("--motif-until"',
                'parseStrictDouble("--multistep-below"',
                "parseScheduleSplit",
                "struct DeviceBufGuard",
                "struct SampleScopeGuard",
                "SampleScopeGuard sampleGuard;",
            ],
        ),
        ("af3/output.mm", ["slotSigned < 0 || (size_t)slotSigned >= atomSlots"]),
        ("af2/main.mm", ['parseStrictInt("--recycles"', 'parseStrictDouble("--tolerance"', "Af2FoldGuard"]),
        (
            "ef2/main.mm",
            [
                'parseStrictInt("--steps"',
                'parseStrictInt("--passes"',
                'parseStrictInt("--inputs-window"',
                "Ef2FoldGuard",
            ],
        ),
        ("ef2/trunk.mm", ["#include <cstring>", 'die("--msa-draw=%s']),
        ("ef2/output.mm", ["out of range"]),
        (
            "bioemu2/main.mm",
            [
                'parseStrictInt("--steps"',
                'parseStrictDouble("--step-scale"',
                'parseStrictInt("--passes"',
                "FoldGuard",
            ],
        ),
        ("bioemu2/sampler.mm", ["out of range"]),
        ("rfd4p/rfd4p.h", ["bool any() const", "hasSeqReadout", "hasInsertion", "cfgHeads", "size_t framesLen"]),
        (
            "rfd4p/weights.mm",
            [
                '#include "featurise/json.h"',
                "malformed JSON",
                "unsupported tri_mult_gate",
                "unsupported pair_write",
                "autoencoder_config",
                "nn_ae",
                "D_.hasSeqReadout",
                "D_.hasInsertion",
                "incomplete sequence_readout head weights",
                "incomplete insertion head weights",
                "isAePairIndicator",
                "pair_to_single",
                "autoencoder pair-track checkpoints are not supported on Metal",
                "if (shape.size() <= 1) keepF32.insert(name);",
                'name.find("norm") != std::string::npos',
                "--config=%s not found",
            ],
        ),
        (
            "rfd4p/sampler.mm",
            [
                "struct BufGuard",
                "if (inverse && !partial)",
                "D_.latent != DD_.latent",
                "ED_.latent != latent",
                "rfd4p_policy::validSeqSpans(D_.seqDim, caOff, latOff, latent)",
                'requireLen("e/coorsNm", (size_t)n * 37 * 3);',
                'requireLen("e/bondCounts", (size_t)n * 370);',
                'M.len("g/chiralFrames") < (size_t)n * 6 * (size_t)frameWidth',
                'M.len("g/chiralOwners") < (size_t)n * 6',
                'M.len("g/noise") != needNoise',
                "noise stream exhausted",
                "D_.hasSeqReadout",
                "D_.hasInsertion",
            ],
        ),
        (
            "rfd4p/trunk.mm",
            [
                "flashAttnFits",
                "fusedGateFits",
                '(anyBias || triGate != 0u) ? "rfd4p_tri_ab_hmb" : "rfd4p_tri_ab_hm"',
                "D_.hasSeqReadout",
                "D_.hasInsertion",
            ],
        ),
        (
            "rfd4p/decoder.mm",
            [
                "meta/decHeads",
                "DD_.cfgHeads",
            ],
        ),
        (
            "rfd4p/encoder.mm",
            [
                "meta/encHeads",
                "ED_.cfgHeads",
                "resolveEncoderLayout",
                "L.ttDim <= 0 || L.ttDim > fdim || L.ttDim != ttEmbDim",
                'M.len("in/tokenType") != (size_t)n',
            ],
        ),
        ("rfd4p/chirality.mm", ["jacobiEigen4", "framesLen < needFrames || ownersLen < needOwners"]),
        ("rfd4p/ops.mm", ["eps"]),
        ("rfd4p/output.mm", ["if (!logits || emit[i] == 0 || seq[i] != 0) continue;"]),
        (
            "rfd4p/main.mm",
            [
                'parseStrictInt("--designs"',
                'parseStrictInt("--recycles"',
                'parseStrictInt("--repeat"',
                "configPath = a + 9;",
                "loadWeights(bundle, configPath);",
                'requireInput("in/pair"',
                'requireInput("in/pairCond"',
                "D_.hasSeqReadout != oracleHasSeqReadout",
                "D_.hasInsertion != oracleHasInsertion",
                "if (logitsS) check(",
                "if (insertionS) check(",
                "if (logits) check(",
                "if (insertion) check(",
            ],
        ),
    ],
)
def test_static_hardening_and_generality_markers(rel: str, required: list[str]) -> None:
    text = _read(rel)
    for token in required:
        assert token in text, f"{rel} missing expected token: {token}"


@pytest.mark.parametrize(
    ("rel", "forbidden"),
    [
        ("rfd4p/trunk.mm", r"D\s*!=\s*32"),
        ("rfd4p/decoder.mm", r"D\s*!=\s*32"),
        ("rfd4p/encoder.mm", r"D\s*!=\s*32"),
        ("rfd4p/rfd4p.metal", r"dim\s*==\s*32"),
        ("rfd4p/weights.mm", r'#include\s+"json\.h"'),
        ("rfd4p/weights.mm", r"WEIGHTS_DIR_"),
        ("rfd4p/decoder.mm", r"hasAePairTrack"),
        ("rfd4p/encoder.mm", r"hasAePairTrack"),
        ("rfd4p/decoder.mm", r"DD_\.D\s*%\s*64\s*==\s*0\s*\?\s*DD_\.D\s*/\s*64\s*:\s*12"),
        ("rfd4p/encoder.mm", r"ED_\.D\s*%\s*64\s*==\s*0\s*\?\s*ED_\.D\s*/\s*64\s*:\s*12"),
        ("rfd4p/decoder.mm", r"pairUpdateAt\("),
        ("rfd4p/encoder.mm", r"pairUpdateAt\("),
        ("af2/main.mm", r'parseStrictInt\("--recycles",\s*[^,]+,\s*0,\s*INT_MAX'),
        ("af3/main.mm", r'parseStrictInt\("--recycles",\s*[^,]+,\s*0,\s*INT_MAX'),
        ("af3/main.mm", r'parseStrictInt\("--steps",\s*[^,]+,\s*1,\s*INT_MAX'),
        ("af3/main.mm", r'parseStrictInt\("--samples",\s*[^,]+,\s*1,\s*INT_MAX'),
    ],
)
def test_forbidden_legacy_patterns(rel: str, forbidden: str) -> None:
    assert not re.search(forbidden, _read(rel)), f"{rel} still matches forbidden pattern: {forbidden}"


def test_rfd4p_bufguard_at_namespace_scope() -> None:
    text = _read("rfd4p/sampler.mm")
    bufguard_pos = text.index("struct BufGuard")
    generate_pos = text.index("int generate(")
    assert bufguard_pos < generate_pos, "BufGuard must be declared at namespace scope before generate()"
    body = text[generate_pos:]
    outer_pos = body.index("BufGuard outerBufs;")
    for check_token in (
        "if (inverse && !partial)",
        "rfd4p_policy::validSeqSpans(D_.seqDim, caOff, latOff, latent)",
        'requireLen("e/coorsNm", (size_t)n * 37 * 3);',
        "checkEncoderDims();",
        "ED_.latent != latent",
        'M.len("g/chiralFrames") < (size_t)n * 6 * (size_t)frameWidth',
        'M.len("g/chiralOwners") < (size_t)n * 6',
        'M.len("g/noise") != needNoise',
    ):
        assert body.index(check_token) < outer_pos, f"{check_token} must run before outerBufs allocations"


def test_af3_sample_guard_restores_ns_and_releases_buffers() -> None:
    text = _read("af3/diffusion.mm")
    sample_start = text.index("std::vector<float> sample(")
    sample_end = text.index("void freeDiffusion()", sample_start)
    body = text[sample_start:sample_end]
    assert body.index("SampleScopeGuard sampleGuard;") < body.index("NS = ns;")
    assert "sampleGuard.track(allocT<float>(all3))" in body
    assert "sampleGuard.track(uploadNew(rot.data(), rot.size()))" in body


def test_af3_input_and_prefix_guards_clean() -> None:
    text = _read("af3/main.mm")
    fold_start = text.index("int foldInput(")
    fold_end = text.index("int foldMain(", fold_start)
    body = text[fold_start:fold_end]
    # InputGuard must be constructed before M.loadInput(dir) and be the sole unloadInput site in foldInput.
    assert body.index("InputGuard") < body.index("M.loadInput(dir);")
    assert body.count("M.unloadInput()") == 1
    # Direct M.swapPrefix calls must live exclusively inside SwapPrefixGuard.
    guard_start = body.index("struct SwapPrefixGuard")
    guard_end = body.index("} prefixGuard;", guard_start)
    outside_guard = body[:guard_start] + body[guard_end:]
    assert "M.swapPrefix(" not in outside_guard


def test_rfd4p_main_no_dead_full_buffer_or_unfreed_strdup() -> None:
    text = _read("rfd4p/main.mm")
    assert "strdup(" not in text


SYNTAX_CHECK_FILES: list[tuple[str, str]] = [
    ("core", "core/host.cpp"),
    ("core", "core/model.cpp"),
    ("rfd4p", "rfd4p/chirality.mm"),
    ("rfd4p", "rfd4p/decoder.mm"),
    ("rfd4p", "rfd4p/encoder.mm"),
    ("rfd4p", "rfd4p/main.mm"),
    ("rfd4p", "rfd4p/ops.mm"),
    ("rfd4p", "rfd4p/output.mm"),
    ("rfd4p", "rfd4p/sampler.mm"),
    ("rfd4p", "rfd4p/trunk.mm"),
    ("rfd4p", "rfd4p/weights.mm"),
    ("af3", "af3/diffusion.mm"),
    ("af3", "af3/main.mm"),
    ("af3", "af3/output.mm"),
    ("af2", "af2/main.mm"),
    ("ef2", "ef2/main.mm"),
    ("ef2", "ef2/output.mm"),
    ("ef2", "ef2/trunk.mm"),
    ("bioemu2", "bioemu2/main.mm"),
    ("bioemu2", "bioemu2/sampler.mm"),
]


@pytest.mark.skipif(shutil.which("clang++") is None, reason="clang++ not available on PATH")
def test_clang_cpp17_syntax_and_headers(tmp_path: Path) -> None:
    """Compile-check all modified C++-parseable sources with build.sh's include order."""
    gen_dir = tmp_path / "build"
    gen_dir.mkdir()
    derive = subprocess.run(
        ["bash", str(ROOT / "rfd4p" / "derive.sh"), str(gen_dir), str(ROOT)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert derive.returncode == 0, f"rfd4p/derive.sh failed:\n{derive.stderr}"

    extra_flags = [] if sys.platform == "darwin" else ["-D_Float16=__fp16"]
    failures: list[str] = []
    for port, rel in SYNTAX_CHECK_FILES:
        inc = [
            "-I", str(ROOT / "core"),
            "-I", str(ROOT / port),
            "-I", str(gen_dir),
            "-I", str(ROOT / "cpp" / "featurise"),
            "-I", str(ROOT / "cpp"),
        ]
        if port == "af2":
            inc += ["-I", str(ROOT / "cpp" / "relax")]
        cmd = [
            "clang++",
            "-std=c++17",
            *extra_flags,
            "-Wall",
            "-Wno-unused-function",
            "-Wno-deprecated-declarations",
            "-Wno-unused-result",
            *inc,
            "-x",
            "c++",
            "-fsyntax-only",
            str(ROOT / rel),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            failures.append(f"=== {rel} ===\n{proc.stderr}")
    assert not failures, "\n".join(failures)


# ------------------------------------------------------------------ Tier-1: macOS Metal CLI refusal matrix

CLI_INVALID_CASES: list[tuple[str, list[str], str]] = [
    ("cf-af3", ["dummy_in", "--step-scale=nan"], "--step-scale=nan"),
    ("cf-af3", ["dummy_in", "--step-scale=-1"], "--step-scale=-1"),
    ("cf-af3", ["dummy_in", "--step-scale=0"], "--step-scale=0"),
    ("cf-af3", ["dummy_in", "--sigma-max=0"], "--sigma-max=0"),
    ("cf-af3", ["dummy_in", "--sigma-max=nan"], "--sigma-max=nan"),
    ("cf-af3", ["dummy_in", "--recycle-tolerance=nan"], "--recycle-tolerance=nan"),
    ("cf-af3", ["dummy_in", "--recycle-tolerance=-0.1"], "--recycle-tolerance=-0.1"),
    ("cf-af3", ["dummy_in", "--schedule-split=nan:2"], "--schedule-split="),
    ("cf-af3", ["dummy_in", "--schedule-split=10:0"], "--schedule-split="),
    ("cf-af3", ["dummy_in", "--steps=0"], "--steps=0"),
    ("cf-af3", ["dummy_in", "--steps=5abc"], "--steps=5abc"),
    ("cf-af3", ["dummy_in", "--steps=100001"], "--steps=100001"),
    ("cf-af3", ["dummy_in", "--recycles=-1"], "--recycles=-1"),
    ("cf-af3", ["dummy_in", "--recycles=1001"], "--recycles=1001"),
    ("cf-af3", ["dummy_in", "--recycles=2147483647"], "--recycles=2147483647"),
    ("cf-af3", ["dummy_in", "--samples=0"], "--samples=0"),
    ("cf-af3", ["dummy_in", "--motif-until=nan"], "--motif-until=nan"),
    ("cf-af3", ["dummy_in", "--multistep-below=nan"], "--multistep-below=nan"),
    ("cf-af2", ["dummy_in", "--recycles=-1"], "--recycles=-1"),
    ("cf-af2", ["dummy_in", "--recycles=1001"], "--recycles=1001"),
    ("cf-af2", ["dummy_in", "--recycles=2147483647"], "--recycles=2147483647"),
    ("cf-af2", ["dummy_in", "--tolerance=nan"], "--tolerance=nan"),
    ("cf-af2", ["dummy_in", "--tolerance=-1"], "--tolerance=-1"),
    ("cf-ef2", ["dummy_in", "--steps=0"], "--steps=0"),
    ("cf-ef2", ["dummy_in", "--steps=5abc"], "--steps=5abc"),
    ("cf-ef2", ["dummy_in", "--passes=0"], "--passes=0"),
    ("cf-ef2", ["dummy_in", "--passes=1001"], "--passes=1001"),
    ("cf-ef2", ["dummy_in", "--samples=0"], "--samples=0"),
    ("cf-ef2", ["dummy_in", "--samples=65"], "--samples=65"),
    ("cf-ef2", ["dummy_in", "--seed=-1"], "--seed=-1"),
    ("cf-ef2", ["dummy_in", "--inputs-window=-1"], "--inputs-window=-1"),
    ("cf-ef2", ["dummy_in", "--msa-draw=bogus"], "--msa-draw=bogus"),
    ("cf-bioemu2", ["dummy_in", "--steps=1"], "--steps=1"),
    ("cf-bioemu2", ["dummy_in", "--steps=5abc"], "--steps=5abc"),
    ("cf-bioemu2", ["dummy_in", "--samples=-1"], "--samples=-1"),
    ("cf-bioemu2", ["dummy_in", "--step-scale=0"], "--step-scale=0"),
    ("cf-bioemu2", ["dummy_in", "--step-scale=nan"], "--step-scale=nan"),
    ("cf-bioemu2", ["dummy_in", "--passes=0"], "--passes=0"),
    ("cf-bioemu2", ["dummy_in", "--passes=1001"], "--passes=1001"),
    ("cf-bioemu2", ["dummy_in", "--seed=-1"], "--seed=-1"),
    ("cf-rfd4p", ["--designs=0"], "--designs=0"),
    ("cf-rfd4p", ["--designs=-1"], "--designs=-1"),
    ("cf-rfd4p", ["--designs=100001"], "--designs=100001"),
    ("cf-rfd4p", ["--seed=-1"], "--seed=-1"),
    ("cf-rfd4p", ["--recycles=0"], "--recycles=0"),
    ("cf-rfd4p", ["--recycles=1001"], "--recycles=1001"),
    ("cf-rfd4p", ["--repeat=-1"], "--repeat=-1"),
]

CLI_VALID_CONTROL_CASES: list[tuple[str, list[str], str, list[str]]] = [
    (
        "cf-af3",
        ["nonexistent_input_dir", "--steps=10", "--recycles=3", "--step-scale=1.5"],
        "--weights=<dir> --family=<model>",
        ["--steps=", "--recycles=", "--step-scale="],
    ),
    (
        "cf-af2",
        ["nonexistent_input_dir", "--recycles=3", "--tolerance=0.5"],
        "--weights=<dir>: a directory holding af3-any-model's alphafold2/<model>*.bin.zst",
        ["--recycles=", "--tolerance="],
    ),
    (
        "cf-ef2",
        ["nonexistent_input_dir", "--steps=20", "--passes=5", "--samples=2"],
        "--weights=<dir> and --esmc-weights=<dir>",
        ["--steps=", "--passes=", "--samples="],
    ),
    (
        "cf-bioemu2",
        ["nonexistent_input_dir", "--steps=20", "--passes=2", "--step-scale=1.0"],
        "--weights=<af3-any-model's bioemu2 blob directory>",
        ["--steps=", "--passes=", "--step-scale="],
    ),
    (
        "cf-rfd4p",
        [
            "nonexistent_input_dir",
            "--weights=nonexistent_weights_dir",
            "--designs=2",
            "--recycles=2",
            "--seed=42",
            "--repeat=0",
        ],
        "nonexistent_weights_dir holds no *.bin.zst",
        ["--designs=", "--recycles=", "--seed=", "--repeat="],
    ),
]


@pytest.mark.skipif(not METAL_TESTS, reason="set COLABFOLD_METAL_TESTS=1 on macOS with built ./cf-* binaries")
@pytest.mark.parametrize(
    ("binary", "args", "expected_stderr"),
    CLI_INVALID_CASES,
    ids=[f"{b}:{a[-1]}" for b, a, _ in CLI_INVALID_CASES],
)
def test_metal_cli_rejects_malformed_flags(
    binary: str, args: list[str], expected_stderr: str, tmp_path: Path
) -> None:
    exe = ROOT / binary
    if not exe.exists():
        pytest.skip(f"{binary} not built in {ROOT}")
    proc = subprocess.run(
        [str(exe), *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode > 0, f"{binary} {args} exited {proc.returncode}: {proc.stderr}"
    assert expected_stderr in proc.stderr, (
        f"{binary} {args} stderr missing {expected_stderr!r}; got:\n{proc.stderr}"
    )


@pytest.mark.skipif(not METAL_TESTS, reason="set COLABFOLD_METAL_TESTS=1 on macOS with built ./cf-* binaries")
@pytest.mark.parametrize(
    ("binary", "args", "expected_stderr", "disallowed_flag_errors"),
    CLI_VALID_CONTROL_CASES,
    ids=[b for b, _, _, _ in CLI_VALID_CONTROL_CASES],
)
def test_metal_cli_valid_flags_pass_parsing(
    binary: str, args: list[str], expected_stderr: str, disallowed_flag_errors: list[str], tmp_path: Path
) -> None:
    exe = ROOT / binary
    if not exe.exists():
        pytest.skip(f"{binary} not built in {ROOT}")
    proc = subprocess.run(
        [str(exe), *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 1, f"{binary} {args} exited {proc.returncode}: {proc.stderr}"
    assert expected_stderr in proc.stderr, (
        f"{binary} {args} stderr missing {expected_stderr!r}; got:\n{proc.stderr}"
    )
    assert "usage:" not in proc.stderr, f"{binary} {args} fell back to usage text:\n{proc.stderr}"
    for token in disallowed_flag_errors:
        assert token not in proc.stderr, (
            f"{binary} {args} unexpectedly rejected valid flag {token!r}:\n{proc.stderr}"
        )
