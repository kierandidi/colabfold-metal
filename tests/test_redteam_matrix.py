"""Parametrized Round-4 red-team and RFD4P regression matrix for colabfold-metal.

Tier-0 tests run on any platform (CPU static regression invariants).
Tier-1 CLI tests run on macOS when COLABFOLD_METAL_TESTS=1 and ./cf-* binaries exist.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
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
        ("core/core.h", ["struct JobFailure", "dieFatal"]),
        ("core/core.mm", ["throw JobFailure", "dieFatal"]),
        ("core/host.h", ["parseStrictInt", "parseStrictU64", "parseStrictDouble", "parseScheduleSplit"]),
        ("core/host.cpp", ["catch (const JobFailure&", "catch (const std::exception&", "parseScheduleSplit"]),
        ("af3/main.mm", ["parseStrictInt(\"--steps\"", "parseStrictDouble(\"--sigma-max\"", "parseStrictDouble(\"--recycle-tolerance\"", "InputGuard", "Af3FoldGuard"]),
        ("af3/diffusion.mm", ["parseStrictDouble(\"--step-scale\"", "parseStrictDouble(\"--motif-until\"", "parseStrictDouble(\"--multistep-below\"", "parseScheduleSplit"]),
        ("af3/output.mm", ["slotSigned < 0 || (size_t)slotSigned >= atomSlots"]),
        ("af2/main.mm", ["parseStrictInt(\"--recycles\"", "parseStrictDouble(\"--tolerance\"", "Af2FoldGuard"]),
        ("ef2/main.mm", ["parseStrictInt(\"--steps\"", "parseStrictInt(\"--passes\"", "parseStrictInt(\"--inputs-window\"", "Ef2FoldGuard"]),
        ("ef2/trunk.mm", ["die(\"--msa-draw=%s"]),
        ("ef2/output.mm", ["out of range"]),
        ("bioemu2/main.mm", ["parseStrictInt(\"--steps\"", "parseStrictDouble(\"--step-scale\"", "parseStrictInt(\"--passes\"", "FoldGuard"]),
        ("bioemu2/sampler.mm", ["out of range"]),
        ("rfd4p/sampler.mm", ["BufGuard"]),
        ("rfd4p/trunk.mm", ["flashAttnFits", "fusedGateFits"]),
        ("rfd4p/chirality.mm", ["jacobiEigen4"]),
        ("rfd4p/ops.mm", ["eps"]),
        ("rfd4p/main.mm", ["parseStrictInt(\"--designs\"", "parseStrictInt(\"--recycles\"", "parseStrictInt(\"--repeat\""]),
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
    ],
)
def test_rfd4p_no_hardcoded_head_dim_32(rel: str, forbidden: str) -> None:
    assert not re.search(forbidden, _read(rel)), f"{rel} still hardcodes {forbidden}"


def test_rfd4p_main_no_dead_full_buffer_or_unfreed_strdup() -> None:
    text = _read("rfd4p/main.mm")
    assert "strdup(" not in text


# ------------------------------------------------------------------ Tier-1: macOS Metal CLI refusal matrix

CLI_INVALID_CASES: list[tuple[str, list[str]]] = [
    ("cf-af3", ["dummy_in", "--step-scale=nan"]),
    ("cf-af3", ["dummy_in", "--step-scale=-1"]),
    ("cf-af3", ["dummy_in", "--step-scale=0"]),
    ("cf-af3", ["dummy_in", "--sigma-max=0"]),
    ("cf-af3", ["dummy_in", "--sigma-max=nan"]),
    ("cf-af3", ["dummy_in", "--recycle-tolerance=nan"]),
    ("cf-af3", ["dummy_in", "--recycle-tolerance=-0.1"]),
    ("cf-af3", ["dummy_in", "--schedule-split=nan:2"]),
    ("cf-af3", ["dummy_in", "--schedule-split=10:0"]),
    ("cf-af3", ["dummy_in", "--steps=0"]),
    ("cf-af3", ["dummy_in", "--steps=5abc"]),
    ("cf-af3", ["dummy_in", "--recycles=-1"]),
    ("cf-af3", ["dummy_in", "--samples=0"]),
    ("cf-af3", ["dummy_in", "--motif-until=nan"]),
    ("cf-af3", ["dummy_in", "--multistep-below=nan"]),
    ("cf-af2", ["dummy_in", "--recycles=-1"]),
    ("cf-af2", ["dummy_in", "--tolerance=nan"]),
    ("cf-af2", ["dummy_in", "--tolerance=-1"]),
    ("cf-ef2", ["dummy_in", "--steps=0"]),
    ("cf-ef2", ["dummy_in", "--steps=5abc"]),
    ("cf-ef2", ["dummy_in", "--passes=0"]),
    ("cf-ef2", ["dummy_in", "--samples=0"]),
    ("cf-ef2", ["dummy_in", "--samples=65"]),
    ("cf-ef2", ["dummy_in", "--seed=-1"]),
    ("cf-ef2", ["dummy_in", "--inputs-window=-1"]),
    ("cf-ef2", ["dummy_in", "--msa-draw=bogus"]),
    ("cf-bioemu2", ["dummy_in", "--steps=1"]),
    ("cf-bioemu2", ["dummy_in", "--steps=5abc"]),
    ("cf-bioemu2", ["dummy_in", "--samples=-1"]),
    ("cf-bioemu2", ["dummy_in", "--step-scale=0"]),
    ("cf-bioemu2", ["dummy_in", "--step-scale=nan"]),
    ("cf-bioemu2", ["dummy_in", "--passes=0"]),
    ("cf-bioemu2", ["dummy_in", "--seed=-1"]),
    ("cf-rfd4p", ["--designs=0"]),
    ("cf-rfd4p", ["--designs=-1"]),
    ("cf-rfd4p", ["--seed=-1"]),
    ("cf-rfd4p", ["--recycles=0"]),
    ("cf-rfd4p", ["--repeat=-1"]),
]


@pytest.mark.skipif(not METAL_TESTS, reason="set COLABFOLD_METAL_TESTS=1 on macOS with built ./cf-* binaries")
@pytest.mark.parametrize(
    ("binary", "args"),
    CLI_INVALID_CASES,
    ids=[f"{b}:{a[-1]}" for b, a in CLI_INVALID_CASES],
)
def test_metal_cli_rejects_malformed_flags(binary: str, args: list[str], tmp_path: Path) -> None:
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
    assert proc.stderr.strip(), f"{binary} {args} produced empty stderr"
