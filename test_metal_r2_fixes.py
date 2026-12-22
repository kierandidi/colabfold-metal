"""Standalone CPU regression tests for Round-2 Metal kernel and host fixes.

Verifies source-level invariants across all Metal shaders and host headers plus
numerical/algorithmic CPU models of the fixed kernels:
  1. BioEmu2 ``be2_z_init_terms`` class bounds (``k >= 2 && k < 5``).
  2. BioEmu2 ``be2_window_attention_h`` / ``be2_token_attention`` padding value zeroing.
  3. Saturating float-to-half conversions (``lf_sat_half*``) across all ``.metal`` files.
  4. Boltz2 dynamic ``batch.method`` wiring in ``TargetFeatSumArgs`` / ``af3_target_feat_sum``.
  5. AF3 empty-MSA ``chosen`` guard in ``af3/trunk.mm:fillMsaRows``.
  6. 64-bit ``ulong`` index arithmetic in ``af2/af2.metal`` and ``lf_udiv64``.
  7. Attention ``0/0`` and all-``-INFINITY``-masked row NaN guards across ports.

Run directly with ``python3 test_metal_r2_fixes.py``.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import subprocess
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent
METAL_FILES = sorted(ROOT.glob("**/*.metal"))


def _read(relpath: str) -> str:
    return (ROOT / relpath).read_text(encoding="utf-8")


def _extract_function_body(src: str, signature_prefix: str) -> str:
    """Return the braced body of the first function matching ``signature_prefix``."""
    start = src.find(signature_prefix)
    if start < 0:
        raise AssertionError(f"Function signature not found: {signature_prefix}")
    brace = src.find("{", start)
    if brace < 0:
        raise AssertionError(f"Opening brace not found for: {signature_prefix}")
    depth = 0
    for idx in range(brace, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : idx + 1]
    raise AssertionError(f"Unbalanced braces for: {signature_prefix}")


def _lf_sat_half_py(v: float) -> np.float16:
    """Reference CPU model of ``lf_sat_half``: clamp finite values, preserve NaN/Inf."""
    fv = np.float32(v)
    if np.isfinite(fv):
        fv = np.float32(min(max(float(fv), -65504.0), 65504.0))
    return np.float16(fv)


def _lf_udiv64_py(x: int, d: int) -> int:
    """Reference CPU model of ``lf_udiv64`` from ``core/common.metal``."""
    assert x >= 0 and d > 0
    if x <= 0xFFFFFFFF:
        q = int(np.float32(x) * np.float32(1.0 / np.float32(d)))
        if (q + 1) * d <= x:
            q += 1
        elif q * d > x:
            q -= 1
        return q
    return x // d


class TestFix1BioEmu2ZInitBounds(unittest.TestCase):
    """Fix 1: ``be2_z_init_terms`` must guard ``k >= 2 && k < 5`` before ``row[k - 2]``."""

    def test_source_guard(self) -> None:
        body = _extract_function_body(_read("bioemu2/bioemu2.metal"), "kernel void be2_z_init_terms")
        self.assertIn("else if (k >= 2 && k < 5)", body)
        self.assertIn("row[k - 2]", body)

    def test_class_dispatch_bounds(self) -> None:
        row_onehot = [10.0, 20.0, 30.0]
        unspec, unsel = 1.0, 2.0

        def eval_class(k: int) -> float:
            if k == 0:
                return unspec
            if k == 1:
                return unsel
            if 2 <= k < 5:
                idx = k - 2
                assert 0 <= idx < len(row_onehot)
                return row_onehot[idx]
            return 0.0

        self.assertEqual(eval_class(0), unspec)
        self.assertEqual(eval_class(1), unsel)
        self.assertEqual([eval_class(k) for k in (2, 3, 4)], row_onehot)
        for bad_k in (-100, -2, -1, 5, 6, 42):
            self.assertEqual(eval_class(bad_k), 0.0)


class TestFix2BioEmu2WindowAttentionMasking(unittest.TestCase):
    """Fix 2: ``be2_window_attention_h`` and ``be2_token_attention`` must zero padded values."""

    def test_source_guards(self) -> None:
        src = _read("bioemu2/bioemu2.metal")
        win_body = _extract_function_body(src, "kernel void be2_window_attention_h")
        self.assertIn("if (ka >= 0 && ka < (int)a.N && a.pad[ka])", win_body)
        self.assertIn("*(threadgroup uint4*)(Vs + j * HD + d) = uint4(0);", win_body)

        tok_body = _extract_function_body(src, "kernel void be2_token_attention")
        self.assertIn("const float vm = a.keyMask[j] ? 1.f : 0.f;", tok_body)
        self.assertIn("e * vm * vr[d]", tok_body)

    def test_all_padded_window_produces_zero_not_garbage(self) -> None:
        rng = np.random.default_rng(7)
        k_len, hd = 128, 32
        be2_neg_inf = np.float32(-1e6)
        v_raw = rng.standard_normal((k_len, hd)).astype(np.float32) * 5.0 + 3.0
        q = rng.standard_normal((hd,)).astype(np.float32)
        k_raw = rng.standard_normal((k_len, hd)).astype(np.float32)
        bias = rng.standard_normal((k_len,)).astype(np.float32)
        pad = np.zeros(k_len, dtype=np.int32)

        def run_window(mask_kv: bool) -> np.ndarray:
            ks = np.where(pad[:, None] != 0, k_raw, 0.0) if mask_kv else k_raw
            vs = np.where(pad[:, None] != 0, v_raw, 0.0) if mask_kv else v_raw
            logits = np.where(
                pad != 0,
                (ks @ q + bias) * np.float32(math.log2(math.e)),
                be2_neg_inf,
            )
            mx = np.max(logits)
            weights = np.exp2(logits - mx)
            denom = float(np.sum(weights))
            inv = 1.0 / denom if denom > 0.0 else 0.0
            return (weights @ vs) * inv

        leaked = run_window(mask_kv=False)
        fixed = run_window(mask_kv=True)
        self.assertGreater(float(np.max(np.abs(leaked))), 1.0)
        np.testing.assert_allclose(fixed, np.zeros(hd, dtype=np.float32), atol=0.0)

        # Partially padded window must ignore padded values completely.
        pad[:16] = 1
        out_fixed = run_window(mask_kv=True)
        ref_logits = (k_raw[:16] @ q + bias[:16]) * np.float32(math.log2(math.e))
        ref_w = np.exp2(ref_logits - np.max(ref_logits))
        ref_out = (ref_w @ v_raw[:16]) / np.sum(ref_w)
        np.testing.assert_allclose(out_fixed, ref_out, rtol=1e-5, atol=1e-5)


class TestFix3SaturatingHalfConversions(unittest.TestCase):
    """Fix 3: All dynamic float-to-half casts across ``.metal`` files use ``lf_sat_half*``."""

    RAW_CAST_RE = re.compile(r"(?<!lf_sat_)(?:\(half\)|\bhalf[24]?\()")
    # Allowed non-saturating occurrences: helper defs, compile-time constants, half->half
    # shuffles/gathers, softmax exp2(<=0) weights, and gemm_tensor benchmark dummy init.
    ALLOWED_PATTERNS = (
        re.compile(r"return\s+\(half\)\(isfinite\(v\)\s*\?\s*clamp"),
        re.compile(r"return\s+half[24]\(select\(v,\s*clamp"),
        re.compile(r"\(half\)\s*\(?-?INFINITY\)?"),
        re.compile(r"half4\(-INFINITY\)"),
        re.compile(r"\(half\)\s*(?:0\.f|1\.f|30\.f|0)\b"),
        re.compile(r"half4\((?:0\.h|0)\)"),
        re.compile(r"half4\(src\[0\],\s*src\[2\],\s*src\[4\],\s*src\[6\]\)"),
        re.compile(r"half4\(tile1\[jr\]\[kr\],\s*tile1\[jr \+ 1\]\[kr\],\s*tile2\[jr\]\[kr\],\s*tile2\[jr \+ 1\]\[kr\]\)"),
        re.compile(r"half4\(src\[jr\]\[kr\],\s*src\[jr \+ 1\]\[kr\],\s*src\[jr \+ 2\]\[kr\],\s*src\[jr \+ 3\]\[kr\]\)"),
        re.compile(r"half4\(prod\[\(ulong\)\(cBase \+ 0\)"),
        re.compile(r"half2\(cg\[e(?:\s*\+\s*[123])?\],\s*cv\[e(?:\s*\+\s*[123])?\]\)"),
        re.compile(r"(?:pe\[t\]|Sh\[e\])\s*=\s*\(half\)(?:pv|v);"),
        re.compile(r"half\(\(i % [57]\) \* 0\.01f\)"),
    )

    def test_helpers_defined_in_all_three_metal_units(self) -> None:
        for rel in ("core/common.metal", "core/gemm.metal", "core/gemm_tensor.metal"):
            src = _read(rel)
            for helper in ("inline half lf_sat_half(float v)", "inline half2 lf_sat_half2(float2 v)", "inline half4 lf_sat_half4(float4 v)"):
                self.assertIn(helper, src, f"{helper} missing from {rel}")

    def test_no_residual_unsaturated_float_to_half_casts(self) -> None:
        self.assertGreaterEqual(len(METAL_FILES), 8)
        unexpected: list[str] = []
        clamp_outside_helper: list[str] = []
        clamp_re = re.compile(r"(?:\(half\)|half[24]?\()\s*clamp\([^)]*65504")

        for path in METAL_FILES:
            rel = path.relative_to(ROOT).as_posix()
            for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                code = raw_line.split("//", 1)[0]
                if clamp_re.search(code) and "isfinite" not in code:
                    clamp_outside_helper.append(f"{rel}:{lineno}: {raw_line.strip()}")
                for match in self.RAW_CAST_RE.finditer(code):
                    # Verify each occurrence on the line matches an explicit allowlist entry.
                    tail = code[max(0, match.start() - 24) :]
                    if not any(p.search(code) or p.search(tail) for p in self.ALLOWED_PATTERNS):
                        unexpected.append(f"{rel}:{lineno}: {raw_line.strip()}")
                        break

        self.assertEqual(clamp_outside_helper, [], f"Residual raw clamp-to-half sites: {clamp_outside_helper}")
        self.assertEqual(unexpected, [], f"Unexpected un-saturated half casts:\n" + "\n".join(unexpected))

    def test_lf_sat_half_semantics_and_af2_bias_upper_clamp(self) -> None:
        for big in (65505.0, 70000.0, 1e10, 3.4e38):
            self.assertEqual(float(_lf_sat_half_py(big)), 65504.0)
            self.assertEqual(float(_lf_sat_half_py(-big)), -65504.0)
        self.assertTrue(math.isinf(float(_lf_sat_half_py(math.inf))) and float(_lf_sat_half_py(math.inf)) > 0)
        self.assertTrue(math.isinf(float(_lf_sat_half_py(-math.inf))) and float(_lf_sat_half_py(-math.inf)) < 0)
        self.assertTrue(math.isnan(float(_lf_sat_half_py(math.nan))))
        for normal in (-65504.0, -12.5, 0.0, 1e-4, 42.25, 65504.0):
            self.assertEqual(float(_lf_sat_half_py(normal)), float(np.float16(np.float32(normal))))

        # AF2 pair bias: max(v * LOG2E, -6e4f) wrapped in lf_sat_half prevents +Inf on large positive v.
        large_pos_bias = max(1e5 * math.log2(math.e), -6e4)
        self.assertEqual(float(_lf_sat_half_py(large_pos_bias)), 65504.0)
        self.assertTrue(math.isfinite(float(_lf_sat_half_py(large_pos_bias))))


class TestFix4Boltz2DynamicMethod(unittest.TestCase):
    """Fix 4: ``TargetFeatSumArgs`` / ``af3_target_feat_sum`` wires dynamic ``batch.method``."""

    def test_source_and_host_wiring(self) -> None:
        kernels_h = _read("af3/kernels.h")
        self.assertRegex(kernels_h, r"struct TargetFeatSumArgs\s*\{[^}]*uint tokens, C;\s*int method;\s*uint pad;\s*\};")

        atom_mm = _read("af3/atom.mm")
        self.assertIn('M.has("batch.method") ? (int)M.meta("batch.method") : 1', atom_mm)

        af3_metal = _extract_function_body(_read("af3/af3.metal"), "kernel void af3_target_feat_sum")
        self.assertIn("a.wMethod[a.method * a.C + c]", af3_metal)
        self.assertNotIn("a.wMethod[1 * a.C + c]", af3_metal)

    def test_cpp_abi_layout(self) -> None:
        cc = shutil.which("g++") or shutil.which("clang++")
        if cc is None:
            self.skipTest("No host C++ compiler available")
        for port in ("af2", "af3", "bioemu2", "ef2", "rfd4p"):
            extra = (
                'static_assert(sizeof(TargetFeatSumArgs) % 8 == 0, "8-byte aligned");\n'
                'static_assert(sizeof(TargetFeatSumArgs) == 136, "TargetFeatSumArgs size");\n'
                'static_assert(offsetof(TargetFeatSumArgs, method) == 128, "method offset");\n'
                'static_assert(offsetof(TargetFeatSumArgs, pad) == 132, "pad offset");\n'
                if port == "af3"
                else ""
            )
            probe = f'#include <cstddef>\n#include <cstdint>\n#include "{port}/kernels.h"\n{extra}'
            res = subprocess.run(
                [cc, "-std=c++17", "-fsyntax-only", f"-I{ROOT / 'core'}", f"-I{ROOT}", "-D_Float16=uint16_t", "-x", "c++", "-"],
                input=probe,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"C++ ABI probe failed for {port}/kernels.h:\n{res.stderr}")


class TestFix5EmptyMsaChosenGuard(unittest.TestCase):
    """Fix 5: ``af3/trunk.mm:fillMsaRows`` guards empty ``chosen`` before indexing ``chosen[0]``."""

    def test_source_guard(self) -> None:
        body = _extract_function_body(_read("af3/trunk.mm"), "void fillMsaRows(")
        self.assertIn("if (chosen.empty()) { t.queryDrawn = false; return; }", body)
        self.assertIn("t.queryDrawn = !chosen.empty() && chosen[0] == 0;", body)

    def test_empty_and_nonempty_chosen_behavior(self) -> None:
        def fill_query_drawn(chosen: list[int]) -> tuple[int, bool]:
            s = len(chosen)
            if not chosen:
                return s, False
            return s, (chosen[0] == 0)

        self.assertEqual(fill_query_drawn([]), (0, False))
        self.assertEqual(fill_query_drawn([0, 4, 9]), (3, True))
        self.assertEqual(fill_query_drawn([2, 4]), (2, False))


class TestFix6Af2UlongIndexing(unittest.TestCase):
    """Fix 6: Residual 32-bit ``uint`` index products widened to ``ulong`` in ``af2/af2.metal``."""

    def test_no_unwidened_index_products_in_af2_and_af3_mask_norm(self) -> None:
        af2_src = _read("af2/af2.metal")
        bad_patterns = (
            re.compile(r"(?<!\(ulong\))a\.L\s*\*\s*a\.L"),
            re.compile(r"\[\s*(?:s|q|sr[01]?|i)\s*\*\s*(?:a\.)?L\b"),
            re.compile(r"\bconst\s+uint\s+ij\s*=\s*(?:i|sr)\s*\*\s*a\.L"),
            re.compile(r"\buint\s+ij\s*=\s*tg\.y\s*\*\s*ng\.x"),
        )
        hits: list[str] = []
        for lineno, line in enumerate(af2_src.splitlines(), 1):
            code = line.split("//", 1)[0]
            if any(p.search(code) for p in bad_patterns):
                hits.append(f"af2/af2.metal:{lineno}: {line.strip()}")
        self.assertEqual(hits, [], f"Found 32-bit index products:\n" + "\n".join(hits))

        mask_norm = _extract_function_body(_read("af3/af3.metal"), "kernel void af3_mask_norm")
        self.assertIn("if (t >= (ulong)a.L * a.L) return;", mask_norm)
        self.assertIn("a.mask[(ulong)q * a.L + i]", mask_norm)

    def test_64bit_indexing_above_u32_max(self) -> None:
        # Pair grid with L = 70000: L * L = 4.9e9 > 2^32 - 1.
        length = 70_000
        i_ref, j_ref = 65_000, 12_345
        t64 = i_ref * length + j_ref
        self.assertGreater(t64, 0xFFFFFFFF)
        # 32-bit truncation wraps and corrupts (i, j).
        t32 = t64 & 0xFFFFFFFF
        self.assertNotEqual(t32 // length, i_ref)
        # 64-bit lf_udiv64 recovers exact (i, j).
        i_got = _lf_udiv64_py(t64, length)
        j_got = t64 - i_got * length
        self.assertEqual((i_got, j_got), (i_ref, j_ref))

        # Fast-path values <= 2^32 - 1 match exact integer division too.
        for x, d in ((0, 1), (1, 1), (999_999, 137), (0xFFFFFFFF, 65537), (0xFFFFFFFF, 1)):
            self.assertEqual(_lf_udiv64_py(x, d), x // d)


class TestFix7AttentionZeroDivAndAllMaskedRows(unittest.TestCase):
    """Fix 7: Guard ``0/0 = NaN`` and all-``-INFINITY``-masked attention rows."""

    def test_source_division_guards(self) -> None:
        checks = [
            ("af2/af2.metal", "kernel void af2_global_attention", "Ls > 0.f ? A / Ls : 0.f"),
            ("core/common.metal", "kernel void lf_attention(", "l[r] > 0.f ? 1.f / l[r] : 0.f"),
            ("core/gemm_tensor.metal", "METAL_FUNC void lf_attn3_body(", "lv > 0.f ? 1.f / lv : 0.f"),
            ("af3/af3.metal", "kernel void af3_atom_attention(", "sum > 0.f ? 1.f / sum : 0.f"),
            ("af3/af3.metal", "kernel void af3_atom_attention_mma(", "sum > 0.f ? 1.f / sum : 0.f"),
            ("af3/af3.metal", "kernel void af3_msa_weights(", "s > 0.f ? 1.f / s : 0.f"),
            ("bioemu2/bioemu2.metal", "kernel void be2_window_attention_h(", "sum > 0.f ? 1.f / sum : 0.f"),
            ("bioemu2/bioemu2.metal", "kernel void be2_token_attention(", "sum > 0.f ? 1.f / sum : 0.f"),
        ]
        for rel, sig, expected in checks:
            body = _extract_function_body(_read(rel), sig)
            self.assertIn(expected, body, f"Missing guard {expected!r} in {rel} ({sig})")
        # lf_attn3_body has both vectorized (4-wide) and scalar epilogues.
        attn3 = _extract_function_body(_read("core/gemm_tensor.metal"), "METAL_FUNC void lf_attn3_body(")
        self.assertEqual(attn3.count("lv > 0.f ? 1.f / lv : 0.f"), 2)

    def test_online_softmax_empty_and_all_neg_inf_rows(self) -> None:
        def online_attention(logits_tiles: list[np.ndarray], v_tiles: list[np.ndarray], guarded: bool) -> np.ndarray:
            d = v_tiles[0].shape[1] if v_tiles else 8
            m = np.float32(-1e30)
            l = np.float32(0.0)
            o = np.zeros(d, dtype=np.float32)
            for s_tile, v_tile in zip(logits_tiles, v_tiles):
                row_max = np.float32(np.max(s_tile)) if s_tile.size else np.float32(-np.inf)
                mn = np.float32(max(float(m), float(row_max)))
                corr = np.float32(np.exp2(m - mn))
                pv = np.exp2(s_tile - mn).astype(np.float32)
                l = np.float32(l * corr + np.sum(pv, dtype=np.float32))
                o = o * corr + (pv @ v_tile).astype(np.float32)
                m = mn
            if guarded:
                inv = np.float32(1.0 / l) if l > 0.0 else np.float32(0.0)
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    inv = np.float32(1.0) / l
            with np.errstate(invalid="ignore"):
                return o * inv

        v = np.ones((16, 8), dtype=np.float32) * 2.5

        # Case A: empty key set (e.g. AF2 global attention with S == 0).
        out_empty_bad = online_attention([], [], guarded=False)
        out_empty_good = online_attention([], [], guarded=True)
        self.assertTrue(np.all(np.isnan(out_empty_bad)))
        np.testing.assert_allclose(out_empty_good, np.zeros(8, dtype=np.float32), atol=0.0)

        # Case B: all keys masked with -INFINITY bias across multiple tiles.
        neg_inf_tile = np.full(16, -np.inf, dtype=np.float32)
        out_inf_bad = online_attention([neg_inf_tile, neg_inf_tile], [v, v], guarded=False)
        out_inf_good = online_attention([neg_inf_tile, neg_inf_tile], [v, v], guarded=True)
        self.assertTrue(np.all(np.isnan(out_inf_bad)))
        np.testing.assert_allclose(out_inf_good, np.zeros(8, dtype=np.float32), atol=0.0)

        # Case C: mixed finite logits and -INFINITY padded keys match float64 reference.
        rng = np.random.default_rng(11)
        s0 = rng.standard_normal(16).astype(np.float32)
        s1 = np.concatenate([rng.standard_normal(8).astype(np.float32), np.full(8, -np.inf, dtype=np.float32)])
        v0 = rng.standard_normal((16, 8)).astype(np.float32)
        v1 = rng.standard_normal((16, 8)).astype(np.float32)
        got = online_attention([s0, s1], [v0, v1], guarded=True)
        s_all = np.concatenate([s0, s1]).astype(np.float64)
        v_all = np.concatenate([v0, v1], axis=0).astype(np.float64)
        w = np.exp2(s_all - np.max(s_all))
        ref = (w @ v_all) / np.sum(w)
        np.testing.assert_allclose(got, ref.astype(np.float32), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
