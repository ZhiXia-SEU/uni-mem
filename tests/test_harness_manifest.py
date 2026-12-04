"""Phase B: manifest primitives + the data→checkpoint transfer hop.

Two groups:
  A. ``uni_mem.harness.manifest`` primitives (compute/write/read/verify +
     mismatch raise + round-trip stability) — only ever exercised indirectly
     before, unit-tested directly here.
  B. ``uni_mem.sft.train_sft.copy_harness_manifest`` — the Phase-B hop that
     carries ``harness.json`` from the SFT data dir into the checkpoint dir,
     completing the data→checkpoint→RL hard-check chain. Includes a full-chain
     local proxy (build → write → copy → verify) standing in for the GPU
     trainer.
"""
from __future__ import annotations

import pytest

from uni_mem.harness import build_harness
from uni_mem.harness import manifest as harness_manifest
from uni_mem.sft.train_sft import _resolve_data_dir, copy_harness_manifest

V1 = "v4_3"


# --------------------------------------------------------------- A: primitives


def test_manifest_filename_constant():
    assert harness_manifest.MANIFEST_FILENAME == "harness.json"


def test_compute_spec_hash_deterministic_and_16hex():
    fields = {"system_prompt": "hello — é", "limit": 14, "nested": {"b": 2, "a": 1}}
    h1 = harness_manifest.compute_spec_hash_from_fields(fields)
    h2 = harness_manifest.compute_spec_hash_from_fields(dict(fields))
    assert h1 == h2  # deterministic across dict identity
    assert len(h1) == 16
    assert all(c in "0123456789abcdef" for c in h1)


def test_compute_spec_hash_insertion_order_invariant():
    a = harness_manifest.compute_spec_hash_from_fields({"x": 1, "y": 2})
    b = harness_manifest.compute_spec_hash_from_fields({"y": 2, "x": 1})
    assert a == b  # sort_keys → key order can't drift the hash


def test_compute_spec_hash_changes_with_fields():
    base = harness_manifest.compute_spec_hash_from_fields({"limit": 10})
    changed = harness_manifest.compute_spec_hash_from_fields({"limit": 11})
    assert base != changed


def test_write_read_roundtrip(tmp_path):
    manifest = {"version": V1, "spec_hash": "0123456789abcdef", "bake_params": {"mode": "rl"}}
    path = harness_manifest.write_manifest(tmp_path, manifest)
    assert path == tmp_path / "harness.json"
    assert path.exists()
    assert harness_manifest.read_manifest(tmp_path) == manifest


def test_write_manifest_is_byte_stable(tmp_path):
    """Deterministic serialization: writing the same dict twice → identical bytes."""
    manifest = {"version": V1, "spec_hash": "abc", "bake_params": {"b": 2, "a": 1}}
    p1 = harness_manifest.write_manifest(tmp_path / "one", manifest)
    p2 = harness_manifest.write_manifest(tmp_path / "two", dict(manifest))
    assert p1.read_bytes() == p2.read_bytes()


def test_read_manifest_absent_raises_filenotfound(tmp_path):
    with pytest.raises(FileNotFoundError):
        harness_manifest.read_manifest(tmp_path)


def test_verify_manifest_match(tmp_path):
    expected = {"version": V1, "spec_hash": "cafef00dcafef00d", "bake_params": {}}
    harness_manifest.write_manifest(tmp_path, expected)
    harness_manifest.verify_manifest(tmp_path, expected=expected)  # must not raise


def test_verify_manifest_mismatch_raises(tmp_path):
    harness_manifest.write_manifest(
        tmp_path,
        {"version": V1, "spec_hash": "deadbeef00000000", "bake_params": {}},
    )
    with pytest.raises(harness_manifest.HarnessMismatchError) as exc:
        harness_manifest.verify_manifest(
            tmp_path,
            expected={"version": "v2_fork", "spec_hash": "feedface11111111", "bake_params": {}},
        )
    msg = str(exc.value)
    assert "deadbeef00000000" in msg and "feedface11111111" in msg
    assert V1 in msg and "v2_fork" in msg


def test_verify_manifest_absent_raises_filenotfound(tmp_path):
    """verify reads first, so an absent manifest is a FileNotFoundError — which is
    why the RL side guards on existence before calling verify (warn+skip)."""
    with pytest.raises(FileNotFoundError):
        harness_manifest.verify_manifest(
            tmp_path, expected={"version": V1, "spec_hash": "x", "bake_params": {}}
        )


# ------------------------------------------------- B: data→checkpoint transfer


def _stamp_data_dir(data_dir, manifest):
    """Mimic generate_sft_data: an (empty) parquet file + harness.json beside it."""
    parquet = data_dir / "sft_data.parquet"
    parquet.parent.mkdir(parents=True, exist_ok=True)
    parquet.write_bytes(b"")
    harness_manifest.write_manifest(data_dir, manifest)
    return parquet


def test_resolve_data_dir_from_parquet_file(tmp_path):
    parquet = tmp_path / "sub" / "sft_data.parquet"
    parquet.parent.mkdir(parents=True)
    parquet.write_bytes(b"")
    assert _resolve_data_dir(str(parquet)) == parquet.parent
    assert _resolve_data_dir(parquet) == parquet.parent  # Path also accepted


def test_resolve_data_dir_from_directory(tmp_path):
    assert _resolve_data_dir(str(tmp_path)) == tmp_path


def test_resolve_data_dir_from_list_and_listconfig(tmp_path):
    parquet = tmp_path / "shard0.parquet"
    parquet.write_bytes(b"")
    assert _resolve_data_dir([str(parquet), "shard1.parquet"]) == tmp_path

    from omegaconf import OmegaConf  # local: verl passes ListConfig from yaml

    lc = OmegaConf.create([str(parquet), "shard1.parquet"])
    assert _resolve_data_dir(lc) == tmp_path


def test_copy_harness_manifest_byte_identical(tmp_path):
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpt" / "run-X"
    manifest = {"version": V1, "spec_hash": "0011223344556677", "bake_params": {"mode": "sft"}}
    parquet = _stamp_data_dir(data_dir, manifest)

    dst = copy_harness_manifest(str(parquet), str(ckpt_dir))

    assert dst == ckpt_dir / "harness.json"
    assert dst.exists()
    # byte-identical pass-through, and a logical read-back matches
    assert dst.read_bytes() == (data_dir / "harness.json").read_bytes()
    assert harness_manifest.read_manifest(ckpt_dir) == manifest


def test_copy_harness_manifest_absent_returns_none(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "sft_data.parquet").write_bytes(b"")  # parquet but no harness.json
    ckpt_dir = tmp_path / "ckpt"

    assert copy_harness_manifest(str(data_dir / "sft_data.parquet"), str(ckpt_dir)) is None
    assert not (ckpt_dir / "harness.json").exists()


def test_full_chain_build_write_copy_verify(tmp_path):
    """Local proxy for data→checkpoint→RL: the SFT-stamped manifest, once copied
    into the checkpoint dir, passes the RL verify against the same version — even
    though SFT builds mode='sft' and RL builds mode='rl' (spec_hash is
    answerer/mode-independent by design)."""
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpt"
    sft_manifest = build_harness(V1, mode="sft").manifest()
    parquet = _stamp_data_dir(data_dir, sft_manifest)

    copy_harness_manifest(str(parquet), str(ckpt_dir))

    rl_expected = build_harness(V1, mode="rl").manifest()
    harness_manifest.verify_manifest(ckpt_dir, expected=rl_expected)  # must not raise


def test_full_chain_version_mismatch_raises(tmp_path):
    """A checkpoint stamped with one harness must fail verify against another."""
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpt"
    parquet = _stamp_data_dir(data_dir, build_harness(V1, mode="sft").manifest())
    copy_harness_manifest(str(parquet), str(ckpt_dir))

    tampered = {"version": "v2_fork", "spec_hash": "ffffffffffffffff", "bake_params": {}}
    with pytest.raises(harness_manifest.HarnessMismatchError):
        harness_manifest.verify_manifest(ckpt_dir, expected=tampered)
