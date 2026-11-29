"""The external data root is chosen per machine by PED_ASSIST_DATA_ROOT (stdlib unittest)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from data import common  # noqa: E402


class TestDataRoot(unittest.TestCase):
    def test_env_var_sets_root(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {common.DATA_ROOT_ENV: d}):
            self.assertEqual(common.data_root(), Path(d).resolve())

    def test_default_is_ignored_artifacts_folder(self):
        with mock.patch.dict(os.environ, {common.DATA_ROOT_ENV: ""}):
            self.assertEqual(common.data_root(), (common.REPO_ROOT / "artifacts" / "datasets").resolve())

    def test_configs_are_read_from_the_repo(self):
        self.assertEqual(common.CONFIG_DIR, common.REPO_ROOT / "configs" / "datasets")
        for name in ("sources.yaml", "ontology.yaml", "baseline_sources.yaml"):
            self.assertTrue((common.CONFIG_DIR / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
