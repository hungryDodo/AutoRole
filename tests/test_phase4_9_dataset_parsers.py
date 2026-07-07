"""Tests for Phase 4.9 dataset parsers: CWRU and MHEALTH enhancements."""
import tempfile
from pathlib import Path

import numpy as np
import pytest


class TestCWRUParser:
    """Tests for CWRUParser class."""

    def test_cwru_parser_init_defaults(self):
        """Test CWRUParser initializes with correct defaults."""
        from swarm_sense.datasets.parsers.cwru import CWRUParser

        with tempfile.TemporaryDirectory() as tmpdir:
            parser = CWRUParser(data_dir=tmpdir)
            assert parser.sensor == "DE"
            assert parser.target_fs == 48000
            assert parser.window_size == 400
            assert parser.stride == 200
            assert parser.data_dir == Path(tmpdir)

    def test_cwru_parser_init_custom(self):
        """Test CWRUParser accepts custom parameters."""
        from swarm_sense.datasets.parsers.cwru import CWRUParser

        with tempfile.TemporaryDirectory() as tmpdir:
            parser = CWRUParser(
                data_dir=tmpdir,
                sensor="FE",
                target_fs=16000,
                window_size=800,
                stride=400,
            )
            assert parser.sensor == "FE"
            assert parser.target_fs == 16000
            assert parser.window_size == 800
            assert parser.stride == 400

    def test_cwru_parser_invalid_sensor(self):
        """Test CWRUParser rejects invalid sensor."""
        from swarm_sense.datasets.parsers.cwru import CWRUParser

        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError, match="Invalid sensor"):
                CWRUParser(data_dir=tmpdir, sensor="INVALID")

    def test_cwru_parser_get_role_config(self):
        """Test CWRUParser.get_role_config returns correct structure."""
        from swarm_sense.datasets.parsers.cwru import CWRUParser

        with tempfile.TemporaryDirectory() as tmpdir:
            parser = CWRUParser(data_dir=tmpdir, sensor="BA")
            config = parser.get_role_config()

            assert config["role_type"] == "perception_cwru"
            assert config["sensor"] == "BA"
            assert config["window_size"] == 400
            assert config["stride"] == 200
            assert config["sample_rate_hz"] == 48000
            assert config["num_classes"] == 4
            assert config["label_map"] == {0: "normal", 1: "ball", 2: "inner", 3: "outer"}

    def test_cwru_parser_no_mat_files(self):
        """Test CWRUParser.load raises FileNotFoundError when no .mat files."""
        from swarm_sense.datasets.parsers.cwru import CWRUParser

        with tempfile.TemporaryDirectory() as tmpdir:
            parser = CWRUParser(data_dir=tmpdir)
            with pytest.raises(FileNotFoundError, match="No .mat files found"):
                parser.load()

    def test_cwru_scipy_unavailable_check(self):
        """Test _check_scipy returns correct result."""
        from swarm_sense.datasets.parsers.cwru import _check_scipy

        result = _check_scipy()
        assert isinstance(result, bool)


class TestMHEALTHParser:
    """Tests for MHEALTHParser class."""

    def test_mhealth_parser_init_defaults(self):
        """Test MHEALTHParser initializes with correct defaults."""
        from swarm_sense.datasets.parsers.mhealth import MHEALTHParser

        with tempfile.TemporaryDirectory() as tmpdir:
            parser = MHEALTHParser(data_dir=tmpdir)
            assert parser.position == "chest"
            assert parser.window_size == 100
            assert parser.stride == 50
            assert parser.data_dir == Path(tmpdir)

    def test_mhealth_parser_init_custom(self):
        """Test MHEALTHParser accepts custom parameters."""
        from swarm_sense.datasets.parsers.mhealth import MHEALTHParser

        with tempfile.TemporaryDirectory() as tmpdir:
            parser = MHEALTHParser(
                data_dir=tmpdir,
                position="left_ankle",
                window_size=200,
                stride=100,
            )
            assert parser.position == "left_ankle"
            assert parser.window_size == 200
            assert parser.stride == 100

    def test_mhealth_parser_invalid_position(self):
        """Test MHEALTHParser rejects invalid position."""
        from swarm_sense.datasets.parsers.mhealth import MHEALTHParser

        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError, match="Invalid position"):
                MHEALTHParser(data_dir=tmpdir, position="right_leg")

    def test_mhealth_parser_get_role_config_chest(self):
        """Test MHEALTHParser.get_role_config for chest position."""
        from swarm_sense.datasets.parsers.mhealth import MHEALTHParser

        with tempfile.TemporaryDirectory() as tmpdir:
            parser = MHEALTHParser(data_dir=tmpdir, position="chest")
            config = parser.get_role_config()

            assert config["role_type"] == "perception_har"
            assert config["position"] == "chest"
            assert config["window_size"] == 100
            assert config["stride"] == 50
            assert config["sample_rate_hz"] == 50.0
            assert config["num_classes"] == 13
            assert 0 in config["label_map"]
            assert 12 in config["label_map"]

    def test_mhealth_parser_get_role_config_wrist(self):
        """Test MHEALTHParser.get_role_config for left_wrist position."""
        from swarm_sense.datasets.parsers.mhealth import MHEALTHParser

        with tempfile.TemporaryDirectory() as tmpdir:
            parser = MHEALTHParser(data_dir=tmpdir, position="left_wrist")
            config = parser.get_role_config()

            assert config["position"] == "left_wrist"
            assert config["role_type"] == "perception_har"

    def test_mhealth_parser_get_role_config_ankle(self):
        """Test MHEALTHParser.get_role_config for left_ankle position."""
        from swarm_sense.datasets.parsers.mhealth import MHEALTHParser

        with tempfile.TemporaryDirectory() as tmpdir:
            parser = MHEALTHParser(data_dir=tmpdir, position="left_ankle")
            config = parser.get_role_config()

            assert config["position"] == "left_ankle"
            assert config["role_type"] == "perception_har"


class TestParsersModule:
    """Tests for parsers module exports."""

    def test_cwru_parser_exported(self):
        """Test CWRUParser is exported from parsers module."""
        from swarm_sense.datasets.parsers import CWRUParser
        assert CWRUParser is not None

    def test_mhealth_parser_exported(self):
        """Test MHEALTHParser is exported from parsers module."""
        from swarm_sense.datasets.parsers import MHEALTHParser
        assert MHEALTHParser is not None

    def test_cwru_label_map_exported(self):
        """Test CWRU_LABEL_MAP is exported from parsers module."""
        from swarm_sense.datasets.parsers import CWRU_LABEL_MAP
        assert CWRU_LABEL_MAP == {0: "normal", 1: "ball", 2: "inner", 3: "outer"}

    def test_cwru_parse_function_exported(self):
        """Test parse_cwru is exported from parsers module."""
        from swarm_sense.datasets.parsers import parse_cwru
        assert parse_cwru is not None

    def test_mhealth_parse_function_exported(self):
        """Test parse_mhealth is exported from parsers module."""
        from swarm_sense.datasets.parsers import parse_mhealth
        assert parse_mhealth is not None


class TestCWRULabelFromFilename:
    """Tests for CWRU label extraction from filename."""

    def test_normal_baseline_files(self):
        """Test normal baseline file labels."""
        from swarm_sense.datasets.parsers.cwru import CWRUParser

        with tempfile.TemporaryDirectory() as tmpdir:
            parser = CWRUParser(data_dir=tmpdir)

            for num in [97, 98, 99, 100]:
                label = parser._label_from_filename(f"{num}.mat")
                assert label[0] == 0, f"File {num}.mat should be normal (label 0)"

    def test_ball_fault_files(self):
        """Test ball fault file labels."""
        from swarm_sense.datasets.parsers.cwru import CWRUParser

        with tempfile.TemporaryDirectory() as tmpdir:
            parser = CWRUParser(data_dir=tmpdir)

            for num in [105, 106, 107]:
                label = parser._label_from_filename(f"{num}.mat")
                assert label[0] == 1, f"File {num}.mat should be ball fault (label 1)"

    def test_inner_race_fault_files(self):
        """Test inner race fault file labels."""
        from swarm_sense.datasets.parsers.cwru import CWRUParser

        with tempfile.TemporaryDirectory() as tmpdir:
            parser = CWRUParser(data_dir=tmpdir)

            for num in [118, 119, 120]:
                label = parser._label_from_filename(f"{num}.mat")
                assert label[0] == 2, f"File {num}.mat should be inner race fault (label 2)"

    def test_outer_race_fault_files(self):
        """Test outer race fault file labels."""
        from swarm_sense.datasets.parsers.cwru import CWRUParser

        with tempfile.TemporaryDirectory() as tmpdir:
            parser = CWRUParser(data_dir=tmpdir)

            for num in [130, 131, 132]:
                label = parser._label_from_filename(f"{num}.mat")
                assert label[0] == 3, f"File {num}.mat should be outer race fault (label 3)"
