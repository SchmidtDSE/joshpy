"""Unit tests for the cli module."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from joshpy.cli import (
    CLIResult,
    DiscoverConfigConfig,
    ExportFileInfo,
    ExportPaths,
    InspectExportsConfig,
    InspectJshdConfig,
    JfrConfig,
    JoshCLI,
    NetcdfPreprocessConfig,
    GeotiffPreprocessConfig,
    CsvPreprocessConfig,
    RunConfig,
    RunRemoteConfig,
    ValidateConfig,
)
from joshpy.jar import JarMode


class TestCLIResult(unittest.TestCase):
    """Tests for CLIResult class."""

    def test_success_property_true(self):
        """success should be True for exit_code 0."""
        result = CLIResult(
            exit_code=0,
            stdout="output",
            stderr="",
            command=["java", "-jar", "test.jar"],
        )
        self.assertTrue(result.success)

    def test_success_property_false(self):
        """success should be False for non-zero exit_code."""
        result = CLIResult(
            exit_code=1,
            stdout="",
            stderr="error",
            command=["java", "-jar", "test.jar"],
        )
        self.assertFalse(result.success)

    def test_success_property_negative(self):
        """success should be False for negative exit_code (timeout)."""
        result = CLIResult(
            exit_code=-1,
            stdout="",
            stderr="timeout",
            command=["java", "-jar", "test.jar"],
        )
        self.assertFalse(result.success)


class TestRunConfig(unittest.TestCase):
    """Tests for RunConfig dataclass."""

    def test_basic_creation(self):
        """Basic config creation with required fields."""
        config = RunConfig(
            script=Path("simulation.josh"),
            simulation="Main",
        )
        self.assertEqual(config.script, Path("simulation.josh"))
        self.assertEqual(config.simulation, "Main")
        self.assertEqual(config.replicates, 1)
        self.assertFalse(config.use_float64)

    def test_all_fields(self):
        """Config with all fields set."""
        config = RunConfig(
            script=Path("simulation.josh"),
            simulation="Main",
            replicates=5,
            data={"config": Path("config.jshc"), "data": Path("data.jshd")},
            custom_tags={"param1": "value1"},
            crs="EPSG:4326",
            output_format="csv",
            output=Path("output.csv"),
            parallel=True,
            use_float64=True,
            verbose=True,
            upload_source=True,
            upload_config=True,
            upload_data=True,
            output_steps="0-10,50",
            seed=42,
        )
        self.assertEqual(config.replicates, 5)
        self.assertEqual(config.crs, "EPSG:4326")
        self.assertTrue(config.parallel)
        self.assertEqual(config.seed, 42)

    def test_frozen(self):
        """Config should be immutable."""
        config = RunConfig(
            script=Path("simulation.josh"),
            simulation="Main",
        )
        with self.assertRaises(AttributeError):
            config.simulation = "Other"  # type: ignore


class TestRunRemoteConfig(unittest.TestCase):
    """Tests for RunRemoteConfig dataclass."""

    def test_basic_creation(self):
        """Basic config with required fields."""
        config = RunRemoteConfig(
            script=Path("simulation.josh"),
            simulation="Main",
            api_key="test-api-key",
        )
        self.assertEqual(config.api_key, "test-api-key")
        self.assertEqual(config.replicates, 1)
        self.assertIsNone(config.endpoint)

    def test_with_endpoint(self):
        """Config with custom endpoint."""
        config = RunRemoteConfig(
            script=Path("simulation.josh"),
            simulation="Main",
            api_key="test-api-key",
            endpoint="https://custom.josh.cloud",
        )
        self.assertEqual(config.endpoint, "https://custom.josh.cloud")


class TestNetcdfPreprocessConfig(unittest.TestCase):
    """Tests for NetcdfPreprocessConfig dataclass."""

    def test_basic_creation(self):
        """Basic config with required fields and defaults."""
        config = NetcdfPreprocessConfig(
            script=Path("simulation.josh"),
            simulation="Main",
            data_file=Path("temperature.nc"),
            variable="temp",
            units="K",
            output=Path("temperature.jshd"),
        )
        self.assertEqual(config.variable, "temp")
        self.assertEqual(config.units, "K")
        self.assertFalse(config.amend)
        # Check defaults
        self.assertEqual(config.x_coord, "lon")
        self.assertEqual(config.y_coord, "lat")
        self.assertEqual(config.time_coord, "time")
        self.assertIsNone(config.timestep)
        self.assertIsNone(config.time_type)
        self.assertIsNone(config.time_start)
        self.assertIsNone(config.time_unit)
        self.assertIsNone(config.time_count)
        self.assertIsNone(config.time_increment)
        self.assertIsNone(config.time_interval)
        self.assertIsNone(config.time_instant)

    def test_with_custom_coordinates(self):
        """Config with custom coordinate names."""
        config = NetcdfPreprocessConfig(
            script=Path("simulation.josh"),
            simulation="Main",
            data_file=Path("data.nc"),
            variable="rainfall",
            units="mm/year",
            output=Path("data.jshd"),
            amend=True,
            x_coord="longitude",
            y_coord="latitude",
            time_coord="calendar_year",
            timestep=5,
        )
        self.assertTrue(config.amend)
        self.assertEqual(config.x_coord, "longitude")
        self.assertEqual(config.y_coord, "latitude")
        self.assertEqual(config.time_coord, "calendar_year")
        self.assertEqual(config.timestep, 5)

    def test_with_declared_temporal_axis(self):
        """Temporal-axis options should be retained."""
        config = NetcdfPreprocessConfig(
            script=Path("simulation.josh"),
            simulation="Main",
            data_file=Path("data.nc"),
            variable="rainfall",
            units="mm/year",
            output=Path("data.jshd"),
            time_type="ISO",
            time_start="2026-01-01",
            time_count=12,
            time_interval="P1M",
            time_instant="2026-01-01",
        )
        self.assertEqual(config.time_type, "ISO")
        self.assertEqual(config.time_start, "2026-01-01")
        self.assertEqual(config.time_count, 12)
        self.assertEqual(config.time_interval, "P1M")
        self.assertEqual(config.time_instant, "2026-01-01")

    def test_invalid_extension(self):
        """Should raise ValueError for non-NetCDF file."""
        with self.assertRaises(ValueError) as ctx:
            NetcdfPreprocessConfig(
                script=Path("simulation.josh"),
                simulation="Main",
                data_file=Path("data.tif"),
                variable="temp",
                units="K",
                output=Path("out.jshd"),
            )
        self.assertIn(".nc", str(ctx.exception))


class TestGeotiffPreprocessConfig(unittest.TestCase):
    """Tests for GeotiffPreprocessConfig dataclass."""

    def test_basic_creation(self):
        """Basic config with required fields."""
        config = GeotiffPreprocessConfig(
            script=Path("simulation.josh"),
            simulation="Main",
            data_file=Path("cover.tif"),
            band=0,
            units="percent",
            output=Path("cover.jshd"),
            timestep=0,
        )
        self.assertEqual(config.band, 0)
        self.assertEqual(config.timestep, 0)
        self.assertFalse(config.amend)

    def test_with_crs(self):
        """Config with CRS specified."""
        config = GeotiffPreprocessConfig(
            script=Path("simulation.josh"),
            simulation="Main",
            data_file=Path("cover.tiff"),
            band=1,
            units="meters",
            output=Path("elev.jshd"),
            timestep=0,
            crs="EPSG:4326",
            amend=True,
        )
        self.assertEqual(config.band, 1)
        self.assertEqual(config.crs, "EPSG:4326")
        self.assertTrue(config.amend)

    def test_negative_band(self):
        """Should raise ValueError for negative band."""
        with self.assertRaises(ValueError) as ctx:
            GeotiffPreprocessConfig(
                script=Path("simulation.josh"),
                simulation="Main",
                data_file=Path("cover.tif"),
                band=-1,
                units="percent",
                output=Path("cover.jshd"),
                timestep=0,
            )
        self.assertIn("band", str(ctx.exception))

    def test_negative_timestep(self):
        """Should raise ValueError for negative timestep."""
        with self.assertRaises(ValueError) as ctx:
            GeotiffPreprocessConfig(
                script=Path("simulation.josh"),
                simulation="Main",
                data_file=Path("cover.tif"),
                band=0,
                units="percent",
                output=Path("cover.jshd"),
                timestep=-1,
            )
        self.assertIn("timestep", str(ctx.exception))

    def test_invalid_extension(self):
        """Should raise ValueError for non-GeoTIFF file."""
        with self.assertRaises(ValueError) as ctx:
            GeotiffPreprocessConfig(
                script=Path("simulation.josh"),
                simulation="Main",
                data_file=Path("data.nc"),
                band=0,
                units="percent",
                output=Path("out.jshd"),
                timestep=0,
            )
        self.assertIn(".tif", str(ctx.exception))


class TestCsvPreprocessConfig(unittest.TestCase):
    """Tests for CsvPreprocessConfig dataclass."""

    def test_basic_creation(self):
        """Basic config with required fields."""
        config = CsvPreprocessConfig(
            script=Path("simulation.josh"),
            simulation="Main",
            data_file=Path("stations.csv"),
            variable="precipitation",
            units="mm",
            output=Path("precip.jshd"),
            timestep=0,
        )
        self.assertEqual(config.variable, "precipitation")
        self.assertEqual(config.timestep, 0)
        self.assertFalse(config.amend)

    def test_with_options(self):
        """Config with optional fields."""
        config = CsvPreprocessConfig(
            script=Path("simulation.josh"),
            simulation="Main",
            data_file=Path("points.csv"),
            variable="elevation",
            units="m",
            output=Path("elev.jshd"),
            timestep=5,
            amend=True,
            crs="EPSG:4326",
            parallel=True,
        )
        self.assertEqual(config.timestep, 5)
        self.assertTrue(config.amend)
        self.assertEqual(config.crs, "EPSG:4326")
        self.assertTrue(config.parallel)

    def test_negative_timestep(self):
        """Should raise ValueError for negative timestep."""
        with self.assertRaises(ValueError) as ctx:
            CsvPreprocessConfig(
                script=Path("simulation.josh"),
                simulation="Main",
                data_file=Path("data.csv"),
                variable="temp",
                units="K",
                output=Path("out.jshd"),
                timestep=-1,
            )
        self.assertIn("timestep", str(ctx.exception))

    def test_invalid_extension(self):
        """Should raise ValueError for non-CSV file."""
        with self.assertRaises(ValueError) as ctx:
            CsvPreprocessConfig(
                script=Path("simulation.josh"),
                simulation="Main",
                data_file=Path("data.nc"),
                variable="temp",
                units="K",
                output=Path("out.jshd"),
                timestep=0,
            )
        self.assertIn(".csv", str(ctx.exception))


class TestValidateConfig(unittest.TestCase):
    """Tests for ValidateConfig dataclass."""

    def test_basic_creation(self):
        """Basic config with required fields."""
        config = ValidateConfig(script=Path("simulation.josh"))
        self.assertFalse(config.verbose)
        self.assertFalse(config.upload_source)


class TestDiscoverConfigConfig(unittest.TestCase):
    """Tests for DiscoverConfigConfig dataclass."""

    def test_basic_creation(self):
        """Basic config with required fields."""
        config = DiscoverConfigConfig(script=Path("simulation.josh"))
        self.assertEqual(config.script, Path("simulation.josh"))


class TestInspectJshdConfig(unittest.TestCase):
    """Tests for InspectJshdConfig dataclass."""

    def test_basic_creation(self):
        """Basic config with all required fields."""
        config = InspectJshdConfig(
            jshd_file=Path("data.jshd"),
            variable="temperature",
            timestep=5,
            x=10,
            y=20,
        )
        self.assertEqual(config.variable, "temperature")
        self.assertEqual(config.timestep, 5)
        self.assertEqual(config.x, 10)
        self.assertEqual(config.y, 20)


class TestJoshCLI(unittest.TestCase):
    """Tests for JoshCLI class."""

    # Use the DEV jar mode for tests
    JAR_MODE = JarMode.DEV

    def test_init_with_path(self):
        """CLI should accept JarMode."""
        cli = JoshCLI(josh_jar=self.JAR_MODE)
        # Just verify it resolved to a path that exists
        self.assertTrue(cli._resolved_jar.exists())

    def test_init_with_missing_jar_raises(self):
        """CLI should raise FileNotFoundError for missing jar."""
        with self.assertRaises(FileNotFoundError):
            JoshCLI(josh_jar=Path("/nonexistent/joshsim.jar"))

    @patch("subprocess.run")
    def test_run_basic(self, mock_run):
        """run() should build correct command."""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="output",
            stderr="",
        )

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
        )

        result = cli.run(config)

        self.assertTrue(result.success)
        # Verify command structure
        cmd = mock_run.call_args[0][0]
        self.assertIn("java", cmd)
        self.assertIn("-jar", cmd)
        self.assertIn("run", cmd)
        self.assertIn("Main", cmd)
        self.assertTrue(any("simulation.josh" in c for c in cmd))

    @patch("subprocess.run")
    def test_run_with_replicates(self, mock_run):
        """run() should include --replicates when > 1."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            replicates=5,
        )

        cli.run(config)

        cmd = mock_run.call_args[0][0]
        replicates_idx = cmd.index("--replicates")
        self.assertEqual(cmd[replicates_idx + 1], "5")

    @patch("subprocess.run")
    def test_run_with_replicate_indices(self, mock_run):
        """run() emits --replicate-indices and omits --replicates when set."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            replicates=10,
            replicate_indices=[3, 7, 8],
        )

        cli.run(config)

        cmd = mock_run.call_args[0][0]
        self.assertIn("--replicate-indices=3,7,8", cmd)
        self.assertNotIn("--replicates", cmd)

    @patch("subprocess.run")
    def test_run_with_data_files(self, mock_run):
        """run() should include --data flags for data files."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            data={"editor": Path("/path/to/editor.jshc")},
        )

        cli.run(config)

        cmd = mock_run.call_args[0][0]
        self.assertIn("--data", cmd)
        # Find the data value — name gets extension appended when missing
        data_idx = cmd.index("--data")
        self.assertIn("editor.jshc=", cmd[data_idx + 1])

    @patch("subprocess.run")
    def test_run_with_custom_tags(self, mock_run):
        """run() should include --custom-tag flags."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            custom_tags={"param1": "value1", "param2": "value2"},
        )

        cli.run(config)

        cmd = mock_run.call_args[0][0]
        tag_indices = [i for i, c in enumerate(cmd) if c == "--custom-tag"]
        tags = [cmd[i + 1] for i in tag_indices]
        self.assertIn("param1=value1", tags)
        self.assertIn("param2=value2", tags)

    @patch("subprocess.run")
    def test_run_with_options(self, mock_run):
        """run() should include all optional flags."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            crs="EPSG:4326",
            output_format="csv",
            output=Path("/path/to/output.csv"),
            parallel=True,
            use_float64=True,
            verbose=True,
            output_steps="0-10",
            seed=42,
        )

        cli.run(config)

        cmd = mock_run.call_args[0][0]
        self.assertIn("--crs", cmd)
        self.assertIn("EPSG:4326", cmd)
        self.assertIn("--output-format", cmd)
        self.assertIn("csv", cmd)
        self.assertIn("--output", cmd)
        self.assertIn("--parallel", cmd)
        self.assertIn("--use-float-64", cmd)
        self.assertIn("--verbose", cmd)
        self.assertIn("--output-steps", cmd)
        self.assertIn("0-10", cmd)
        self.assertIn("--seed", cmd)
        self.assertIn("42", cmd)

    @patch("subprocess.run")
    def test_run_with_enable_profiler(self, mock_run):
        """run() should include --enable-profiler when enabled."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            enable_profiler=True,
        )

        cli.run(config)

        cmd = mock_run.call_args[0][0]
        self.assertIn("--enable-profiler", cmd)

    @patch("subprocess.run")
    def test_run_without_enable_profiler(self, mock_run):
        """run() should not include --enable-profiler by default."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
        )

        cli.run(config)

        cmd = mock_run.call_args[0][0]
        self.assertNotIn("--enable-profiler", cmd)

    @patch("subprocess.run")
    def test_run_remote(self, mock_run):
        """run_remote() should build correct command."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunRemoteConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            api_key="test-key",
            replicates=3,
        )

        result = cli.run_remote(config)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertIn("runRemote", cmd)
        self.assertIn("--api-key", cmd)
        self.assertIn("test-key", cmd)
        self.assertIn("--replicates", cmd)
        self.assertIn("3", cmd)

    @patch("subprocess.run")
    def test_run_remote_with_replicate_indices(self, mock_run):
        """runRemote() emits --replicate-indices and omits --replicates when set."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunRemoteConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            replicates=10,
            replicate_indices=[3, 7, 8],
        )

        cli.run_remote(config)

        cmd = mock_run.call_args[0][0]
        self.assertIn("--replicate-indices=3,7,8", cmd)
        self.assertNotIn("--replicates", cmd)

    @patch("subprocess.run")
    def test_preprocess_netcdf(self, mock_run):
        """preprocess() should build correct command for NetCDF."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = NetcdfPreprocessConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            data_file=Path("/path/to/temperature.nc"),
            variable="temp",
            units="K",
            output=Path("/path/to/temperature.jshd"),
            amend=True,
            x_coord="longitude",
            y_coord="latitude",
            time_coord="time",
        )

        result = cli.preprocess(config)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertIn("preprocess", cmd)
        self.assertIn("temp", cmd)
        self.assertIn("K", cmd)
        self.assertIn("--amend", cmd)
        self.assertIn("--x-coord", cmd)
        self.assertIn("longitude", cmd)
        self.assertIn("--y-coord", cmd)
        self.assertIn("latitude", cmd)
        self.assertIn("--time-dim", cmd)
        self.assertIn("time", cmd)
        # NetCDF without timestep should NOT have --timestep
        self.assertNotIn("--timestep", cmd)
        for flag in (
            "--time-type", "--time-start", "--time-unit", "--time-count",
            "--time-increment", "--time-interval", "--time-instant",
        ):
            self.assertNotIn(flag, cmd)

    @patch("subprocess.run")
    def test_preprocess_netcdf_no_time_dim(self, mock_run):
        """preprocess() should emit --no-time-dim for a flat, timeless source."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = NetcdfPreprocessConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            data_file=Path("/path/to/temperature.nc"),
            variable="temp",
            units="K",
            output=Path("/path/to/temperature.jshd"),
            time_coord=None,
        )

        result = cli.preprocess(config)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertIn("--no-time-dim", cmd)
        self.assertNotIn("--time-dim", cmd)

    @patch("subprocess.run")
    def test_preprocess_netcdf_with_timestep(self, mock_run):
        """preprocess() should include --timestep for NetCDF when specified."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = NetcdfPreprocessConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            data_file=Path("/path/to/temperature.nc"),
            variable="temp",
            units="K",
            output=Path("/path/to/temperature.jshd"),
            timestep=5,
        )

        result = cli.preprocess(config)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertIn("--timestep", cmd)
        self.assertIn("5", cmd)

    @patch("subprocess.run")
    def test_preprocess_netcdf_with_declared_temporal_axis(self, mock_run):
        """preprocess() should emit all declared temporal-axis flags."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = NetcdfPreprocessConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            data_file=Path("/path/to/temperature.nc"),
            variable="temp",
            units="K",
            output=Path("/path/to/temperature.jshd"),
            time_type="count",
            time_start=2015,
            time_unit="year",
            time_count=86,
            time_increment=1,
            time_interval="P1Y",
            time_instant="2026-01-01",
        )

        cli.preprocess(config)

        cmd = mock_run.call_args[0][0]
        expected = {
            "--time-type": "count",
            "--time-start": "2015",
            "--time-unit": "year",
            "--time-count": "86",
            "--time-increment": "1",
            "--time-interval": "P1Y",
            "--time-instant": "2026-01-01",
        }
        for flag, value in expected.items():
            self.assertEqual(cmd[cmd.index(flag) + 1], value)

    @patch("subprocess.run")
    def test_preprocess_geotiff(self, mock_run):
        """preprocess() should build correct command for GeoTIFF."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = GeotiffPreprocessConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            data_file=Path("/path/to/cover.tif"),
            band=0,
            units="percent",
            output=Path("/path/to/cover.jshd"),
            timestep=0,
            crs="EPSG:4326",
        )

        result = cli.preprocess(config)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertIn("preprocess", cmd)
        self.assertIn("0", cmd)  # band index
        self.assertIn("percent", cmd)
        self.assertIn("--timestep", cmd)  # Required for GeoTIFF
        self.assertIn("--crs", cmd)
        self.assertIn("EPSG:4326", cmd)
        # GeoTIFF should NOT have coord dimension flags
        self.assertNotIn("--x-coord", cmd)
        self.assertNotIn("--y-coord", cmd)
        self.assertNotIn("--time-dim", cmd)

    @patch("subprocess.run")
    def test_preprocess_csv(self, mock_run):
        """preprocess() should build correct command for CSV."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = CsvPreprocessConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            data_file=Path("/path/to/stations.csv"),
            variable="precipitation",
            units="mm",
            output=Path("/path/to/precip.jshd"),
            timestep=0,
        )

        result = cli.preprocess(config)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertIn("preprocess", cmd)
        self.assertIn("precipitation", cmd)  # variable name
        self.assertIn("mm", cmd)
        self.assertIn("--timestep", cmd)  # Required for CSV
        self.assertIn("0", cmd)

    @patch("subprocess.run")
    def test_validate(self, mock_run):
        """validate() should build correct command."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = ValidateConfig(
            script=Path("/path/to/simulation.josh"),
            verbose=True,
        )

        result = cli.validate(config)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertIn("validate", cmd)
        self.assertIn("--verbose", cmd)

    @patch("subprocess.run")
    def test_discover_config(self, mock_run):
        """discover_config() should build correct command."""
        mock_run.return_value = MagicMock(returncode=0, stdout="configVar1\nconfigVar2", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = DiscoverConfigConfig(script=Path("/path/to/simulation.josh"))

        result = cli.discover_config(config)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertIn("discoverConfig", cmd)

    @patch("subprocess.run")
    def test_inspect_jshd(self, mock_run):
        """inspect_jshd() should build correct command."""
        mock_run.return_value = MagicMock(returncode=0, stdout="value: 25.5", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = InspectJshdConfig(
            jshd_file=Path("/path/to/data.jshd"),
            variable="temperature",
            timestep=5,
            x=10,
            y=20,
        )

        result = cli.inspect_jshd(config)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertIn("inspectJshd", cmd)
        self.assertIn("temperature", cmd)
        self.assertIn("5", cmd)
        self.assertIn("10", cmd)
        self.assertIn("20", cmd)

    @patch("subprocess.run")
    def test_timeout_handling(self, mock_run):
        """CLI should handle timeout gracefully."""
        import subprocess

        mock_run.side_effect = subprocess.TimeoutExpired(cmd=["java"], timeout=30)

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
        )

        result = cli.run(config, timeout=30)

        self.assertFalse(result.success)
        self.assertEqual(result.exit_code, -1)
        self.assertIn("timed out", result.stderr)

    @patch("subprocess.run")
    def test_exception_handling(self, mock_run):
        """CLI should handle exceptions gracefully."""
        mock_run.side_effect = OSError("Java not found")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
        )

        result = cli.run(config)

        self.assertFalse(result.success)
        self.assertEqual(result.exit_code, -1)
        self.assertIn("Java not found", result.stderr)


class TestJfrConfig(unittest.TestCase):
    """Tests for JfrConfig dataclass."""

    def test_defaults(self):
        """JfrConfig should have sensible defaults."""
        config = JfrConfig(output=Path("/tmp/recording.jfr"))
        self.assertEqual(config.output, Path("/tmp/recording.jfr"))
        self.assertEqual(config.settings, "profile")
        self.assertIsNone(config.maxsize)

    def test_custom_settings(self):
        """JfrConfig should accept custom settings and maxsize."""
        config = JfrConfig(
            output=Path("/tmp/recording.jfr"),
            settings="default",
            maxsize="500m",
        )
        self.assertEqual(config.settings, "default")
        self.assertEqual(config.maxsize, "500m")

    def test_frozen(self):
        """JfrConfig should be immutable."""
        config = JfrConfig(output=Path("/tmp/recording.jfr"))
        with self.assertRaises(AttributeError):
            config.settings = "default"  # type: ignore[misc]


class TestJfr(unittest.TestCase):
    """Tests for JFR integration in JoshCLI."""

    JAR_MODE = JarMode.DEV

    @patch("subprocess.run")
    def test_run_with_jfr(self, mock_run):
        """run() with JFR should insert JVM flags before -jar."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
        )
        jfr = JfrConfig(output=Path("/tmp/recording.jfr"))

        result = cli.run(config, jfr=jfr)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]

        # Find the JFR flag
        jfr_flags = [c for c in cmd if c.startswith("-XX:StartFlightRecording")]
        self.assertEqual(len(jfr_flags), 1)
        jfr_flag = jfr_flags[0]

        # Verify contents
        self.assertIn("filename=", jfr_flag)
        self.assertIn("recording.jfr", jfr_flag)
        self.assertIn("settings=profile", jfr_flag)
        self.assertIn("dumponexit=true", jfr_flag)

        # Verify ordering: JFR flag must come before -jar
        jfr_idx = cmd.index(jfr_flag)
        jar_idx = cmd.index("-jar")
        self.assertLess(jfr_idx, jar_idx)

    @patch("subprocess.run")
    def test_run_without_jfr(self, mock_run):
        """run() without JFR should not have any -XX: flags."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
        )

        cli.run(config)

        cmd = mock_run.call_args[0][0]
        xx_flags = [c for c in cmd if c.startswith("-XX:")]
        self.assertEqual(len(xx_flags), 0)

    @patch("subprocess.run")
    def test_jfr_with_maxsize(self, mock_run):
        """JFR with maxsize should include it in the flag."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
        )
        jfr = JfrConfig(output=Path("/tmp/recording.jfr"), maxsize="500m")

        cli.run(config, jfr=jfr)

        cmd = mock_run.call_args[0][0]
        jfr_flag = [c for c in cmd if c.startswith("-XX:StartFlightRecording")][0]
        self.assertIn("maxsize=500m", jfr_flag)

    @patch("subprocess.run")
    def test_jfr_with_default_settings(self, mock_run):
        """JFR with settings='default' should use that in the flag."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
        )
        jfr = JfrConfig(output=Path("/tmp/recording.jfr"), settings="default")

        cli.run(config, jfr=jfr)

        cmd = mock_run.call_args[0][0]
        jfr_flag = [c for c in cmd if c.startswith("-XX:StartFlightRecording")][0]
        self.assertIn("settings=default", jfr_flag)

    @patch("subprocess.run")
    def test_preprocess_with_jfr(self, mock_run):
        """preprocess() with JFR should insert JVM flags before -jar."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = NetcdfPreprocessConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            data_file=Path("/path/to/data.nc"),
            variable="temp",
            units="K",
            output=Path("/path/to/output.jshd"),
        )
        jfr = JfrConfig(output=Path("/tmp/preprocess.jfr"))

        cli.preprocess(config, jfr=jfr)

        cmd = mock_run.call_args[0][0]
        jfr_flags = [c for c in cmd if c.startswith("-XX:StartFlightRecording")]
        self.assertEqual(len(jfr_flags), 1)

        # Verify ordering
        jfr_idx = cmd.index(jfr_flags[0])
        jar_idx = cmd.index("-jar")
        self.assertLess(jfr_idx, jar_idx)

    @patch("subprocess.run")
    def test_validate_with_jfr(self, mock_run):
        """validate() with JFR should insert JVM flags before -jar."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = ValidateConfig(script=Path("/path/to/simulation.josh"))
        jfr = JfrConfig(output=Path("/tmp/validate.jfr"))

        cli.validate(config, jfr=jfr)

        cmd = mock_run.call_args[0][0]
        jfr_flags = [c for c in cmd if c.startswith("-XX:StartFlightRecording")]
        self.assertEqual(len(jfr_flags), 1)

    @patch("subprocess.run")
    def test_summarize_jfr(self, mock_run):
        """summarize_jfr() should invoke 'jfr summary'."""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="Flight Recording summary",
            stderr="",
        )

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        result = cli.summarize_jfr(Path("/tmp/recording.jfr"))

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertEqual(cmd[1], "summary")
        self.assertIn("recording.jfr", cmd[2])

    @patch("subprocess.run")
    def test_summarize_jfr_derives_bin_from_java_path(self, mock_run):
        """summarize_jfr() should derive jfr binary from java_path when in bin/."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE, java_path="/usr/lib/jvm/java-21/bin/java")
        cli.summarize_jfr(Path("/tmp/recording.jfr"))

        cmd = mock_run.call_args[0][0]
        self.assertEqual(cmd[0], "/usr/lib/jvm/java-21/bin/jfr")


class TestPerJobJfr(unittest.TestCase):
    """Tests for _per_job_jfr helper."""

    def test_inserts_run_hash(self):
        """_per_job_jfr should insert run_hash before extension."""
        from joshpy.jobs import _per_job_jfr

        jfr = JfrConfig(output=Path("/tmp/profile.jfr"))
        result = _per_job_jfr(jfr, "abc123def456")
        self.assertEqual(result.output, Path("/tmp/profile_abc123def456.jfr"))

    def test_preserves_settings(self):
        """_per_job_jfr should preserve settings and maxsize."""
        from joshpy.jobs import _per_job_jfr

        jfr = JfrConfig(output=Path("/tmp/profile.jfr"), settings="default", maxsize="500m")
        result = _per_job_jfr(jfr, "abc123")
        self.assertEqual(result.settings, "default")
        self.assertEqual(result.maxsize, "500m")

    def test_no_extension(self):
        """_per_job_jfr should default to .jfr when no extension."""
        from joshpy.jobs import _per_job_jfr

        jfr = JfrConfig(output=Path("/tmp/profile"))
        result = _per_job_jfr(jfr, "abc123")
        self.assertEqual(result.output, Path("/tmp/profile_abc123.jfr"))


class TestInspectExportsConfig(unittest.TestCase):
    """Tests for InspectExportsConfig dataclass."""

    def test_basic_creation(self):
        """Basic config with required fields."""
        config = InspectExportsConfig(
            script=Path("simulation.josh"),
            simulation="Main",
        )
        self.assertEqual(config.script, Path("simulation.josh"))
        self.assertEqual(config.simulation, "Main")
        self.assertTrue(config.json_output)
        self.assertEqual(config.custom_tags, {})

    def test_frozen(self):
        """Config should be immutable."""
        config = InspectExportsConfig(
            script=Path("simulation.josh"),
            simulation="Main",
        )
        with self.assertRaises(AttributeError):
            config.simulation = "Other"  # type: ignore


class TestExportFileInfo(unittest.TestCase):
    """Tests for ExportFileInfo dataclass."""

    def test_basic_creation(self):
        """Basic creation with all fields."""
        info = ExportFileInfo(
            raw='"file:///tmp/output.csv"',
            protocol="file",
            host="",
            path="/tmp/output.csv",
            file_type="csv",
        )
        self.assertEqual(info.protocol, "file")
        self.assertEqual(info.path, "/tmp/output.csv")
        self.assertEqual(info.file_type, "csv")


class TestExportPaths(unittest.TestCase):
    """Tests for ExportPaths dataclass."""

    def test_get_patch_path_when_present(self):
        """get_patch_path returns path when patch export is configured."""
        paths = ExportPaths(
            simulation="Main",
            export_files={
                "patch": ExportFileInfo(
                    raw='"file:///tmp/output.csv"',
                    protocol="file",
                    host="",
                    path="/tmp/output.csv",
                    file_type="csv",
                ),
                "meta": None,
                "entity": None,
            },
            debug_files={
                "organism": None,
                "patch": None,
                "agent": None,
                "disturbance": None,
            },
        )
        self.assertEqual(paths.get_patch_path(), "/tmp/output.csv")

    def test_get_patch_path_when_missing(self):
        """get_patch_path returns None when patch export is not configured."""
        paths = ExportPaths(
            simulation="Main",
            export_files={"patch": None, "meta": None, "entity": None},
            debug_files={
                "organism": None,
                "patch": None,
                "agent": None,
                "disturbance": None,
            },
        )
        self.assertIsNone(paths.get_patch_path())

    def test_resolve_path_with_template_variables(self):
        """resolve_path correctly substitutes template variables."""
        paths = ExportPaths(
            simulation="Main",
            export_files={"patch": None, "meta": None, "entity": None},
            debug_files={
                "organism": None,
                "patch": None,
                "agent": None,
                "disturbance": None,
            },
        )
        resolved = paths.resolve_path(
            "/tmp/output_{maxGrowth}_{replicate}.csv",
            maxGrowth=50,
            replicate=0,
        )
        self.assertEqual(resolved, Path("/tmp/output_50_0.csv"))

    def test_resolve_path_missing_variable_raises(self):
        """resolve_path raises KeyError for missing template variables."""
        paths = ExportPaths(
            simulation="Main",
            export_files={"patch": None, "meta": None, "entity": None},
            debug_files={
                "organism": None,
                "patch": None,
                "agent": None,
                "disturbance": None,
            },
        )
        with self.assertRaises(KeyError):
            paths.resolve_path("/tmp/output_{maxGrowth}_{replicate}.csv", maxGrowth=50)


class TestInspectExports(unittest.TestCase):
    """Tests for JoshCLI.inspect_exports method."""

    # Use the DEV jar mode for tests
    JAR_MODE = JarMode.DEV
    EXAMPLES_DIR = Path(__file__).parent.parent / "examples"

    @patch("subprocess.run")
    def test_inspect_exports_parses_json(self, mock_run):
        """inspect_exports correctly parses JSON output."""
        json_output = """{
  "simulation": "Main",
  "exportFiles": {
    "patch": {
      "raw": "\\"file:///tmp/hello_josh_{maxGrowth}_{replicate}.csv\\"",
      "protocol": "file",
      "host": "",
      "path": "/tmp/hello_josh_{maxGrowth}_{replicate}.csv",
      "fileType": "csv"
    },
    "meta": null,
    "entity": null
  },
  "debugFiles": {
    "organism": null,
    "patch": null,
    "agent": null,
    "disturbance": null
  }
}"""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout=json_output,
            stderr="",
        )

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = InspectExportsConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
        )

        result = cli.inspect_exports(config)

        self.assertEqual(result.simulation, "Main")
        self.assertIsNotNone(result.export_files["patch"])
        self.assertEqual(
            result.export_files["patch"].path, "/tmp/hello_josh_{maxGrowth}_{replicate}.csv"
        )
        self.assertEqual(result.export_files["patch"].protocol, "file")
        self.assertEqual(result.export_files["patch"].file_type, "csv")
        self.assertIsNone(result.export_files["meta"])
        self.assertIsNone(result.export_files["entity"])
        self.assertIsNone(result.debug_files["organism"])

    @patch("subprocess.run")
    def test_inspect_exports_omits_json_flag_when_true(self, mock_run):
        """inspect_exports omits --json flag when json_output is True (default).

        Note: --json is a toggle flag. Default is true, so we don't pass it.
        Passing --json would toggle it OFF.
        """
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout='{"simulation": "Main", "exportFiles": {}, "debugFiles": {}}',
            stderr="",
        )

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = InspectExportsConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            json_output=True,
        )

        cli.inspect_exports(config)

        cmd = mock_run.call_args[0][0]
        self.assertNotIn("--json", cmd)  # Not included - default is true
        self.assertIn("inspect-exports", cmd)
        self.assertIn("Main", cmd)

    @patch("subprocess.run")
    def test_inspect_exports_includes_json_flag_when_false(self, mock_run):
        """inspect_exports includes --no-json flag when json_output is False.

        Note: --json/--no-json both default to false; omitting both already gives
        JSON, so --no-json is added to request human-readable output instead.
        """
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="Simulation: Main\n...",  # Human-readable output
            stderr="",
        )

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = InspectExportsConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            json_output=False,
        )

        # This will fail to parse JSON, but we're just testing the flag is present
        try:
            cli.inspect_exports(config)
        except Exception:
            pass  # Expected - can't parse human-readable as JSON

        cmd = mock_run.call_args[0][0]
        self.assertIn("--no-json", cmd)  # Included to request plain text

    @patch("subprocess.run")
    def test_inspect_exports_raises_on_failure(self, mock_run):
        """inspect_exports raises RuntimeError on non-zero exit code."""
        mock_run.return_value = MagicMock(
            returncode=1,
            stdout="",
            stderr="Error: Simulation not found",
        )

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = InspectExportsConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="NonExistent",
        )

        with self.assertRaises(RuntimeError) as context:
            cli.inspect_exports(config)

        self.assertIn("inspect-exports failed", str(context.exception))
        self.assertIn("exit code 1", str(context.exception))

    @patch("subprocess.run")
    def test_inspect_exports_passes_custom_tags(self, mock_run):
        """Each custom tag becomes one --custom-tag name=value pair."""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout='{"simulation": "Main", "exportFiles": {}, "debugFiles": {}}',
            stderr="",
        )

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = InspectExportsConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            custom_tags={"prefix": "minio://bucket/runs", "site": "JOTR016"},
        )

        cli.inspect_exports(config)

        cmd = mock_run.call_args[0][0]
        pairs = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--custom-tag"]
        self.assertEqual(pairs, ["prefix=minio://bucket/runs", "site=JOTR016"])

    @patch("subprocess.run")
    def test_inspect_exports_no_custom_tag_option_without_tags(self, mock_run):
        """With no tags, no --custom-tag is passed, so older Josh builds still work."""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout='{"simulation": "Main", "exportFiles": {}, "debugFiles": {}}',
            stderr="",
        )

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        cli.inspect_exports(
            InspectExportsConfig(script=Path("/path/to/simulation.josh"), simulation="Main")
        )

        self.assertNotIn("--custom-tag", mock_run.call_args[0][0])

    @patch("subprocess.run")
    def test_inspect_exports_names_old_build_when_tags_rejected(self, mock_run):
        """A build without josh#536 rejects --custom-tag; the error says so."""
        mock_run.return_value = MagicMock(
            returncode=2,
            stdout="",
            stderr="Unknown options: '--custom-tag', 'prefix=file:///tmp/out'\nUsage: ...",
        )

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = InspectExportsConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
            custom_tags={"prefix": "file:///tmp/out"},
        )

        with self.assertRaises(RuntimeError) as context:
            cli.inspect_exports(config)

        self.assertIn("exit code 2", str(context.exception))
        self.assertIn("josh#536", str(context.exception))

    @patch("subprocess.run")
    def test_inspect_exports_handles_all_exports_none(self, mock_run):
        """inspect_exports handles case where all exports are null."""
        json_output = """{
  "simulation": "Main",
  "exportFiles": {
    "patch": null,
    "meta": null,
    "entity": null
  },
  "debugFiles": {
    "organism": null,
    "patch": null,
    "agent": null,
    "disturbance": null
  }
}"""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout=json_output,
            stderr="",
        )

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = InspectExportsConfig(
            script=Path("/path/to/simulation.josh"),
            simulation="Main",
        )

        result = cli.inspect_exports(config)

        self.assertEqual(result.simulation, "Main")
        self.assertIsNone(result.export_files["patch"])
        self.assertIsNone(result.export_files["meta"])
        self.assertIsNone(result.export_files["entity"])
        self.assertIsNone(result.get_patch_path())


class TestInspectExportsIntegration(unittest.TestCase):
    """Integration tests for inspect_exports using local jar."""

    # Use the DEV jar mode for tests
    JAR_MODE = JarMode.DEV
    EXAMPLES_DIR = Path(__file__).parent.parent / "examples"
    JAVA_PATH = Path(__file__).parent.parent / ".pixi" / "envs" / "default" / "bin" / "java"

    def test_inspect_exports_real_file(self):
        """Integration test: inspect_exports parses real Josh file."""
        script_path = self.EXAMPLES_DIR / "hello_cli_configurable.josh"
        if not script_path.exists():
            self.skipTest(f"Example file not found: {script_path}")
        if not self.JAVA_PATH.exists():
            self.skipTest(f"Java not found at: {self.JAVA_PATH}")

        cli = JoshCLI(josh_jar=self.JAR_MODE, java_path=str(self.JAVA_PATH))
        config = InspectExportsConfig(
            script=script_path,
            simulation="Main",
        )

        result = cli.inspect_exports(config)

        self.assertEqual(result.simulation, "Main")
        self.assertIsNotNone(result.export_files["patch"])
        self.assertEqual(result.export_files["patch"].protocol, "file")
        self.assertEqual(result.export_files["patch"].file_type, "csv")
        self.assertIn("{maxGrowth}", result.export_files["patch"].path)
        self.assertIn("{replicate}", result.export_files["patch"].path)

    def test_inspect_exports_nonexistent_simulation_raises(self):
        """Integration test: inspect_exports raises for nonexistent simulation."""
        script_path = self.EXAMPLES_DIR / "hello_cli_configurable.josh"
        if not script_path.exists():
            self.skipTest(f"Example file not found: {script_path}")
        if not self.JAVA_PATH.exists():
            self.skipTest(f"Java not found at: {self.JAVA_PATH}")

        cli = JoshCLI(josh_jar=self.JAR_MODE, java_path=str(self.JAVA_PATH))
        config = InspectExportsConfig(
            script=script_path,
            simulation="NonExistentSimulation",
        )

        with self.assertRaises(RuntimeError):
            cli.inspect_exports(config)


class TestFlattenArgs(unittest.TestCase):
    """Arg-building tests for flatten (mocked execution)."""

    JAR_MODE = JarMode.DEV

    @patch.object(JoshCLI, "_execute")
    def test_builds_args_with_base_and_output(self, mock_execute):
        from joshpy.cli import FlattenConfig

        mock_execute.return_value = MagicMock(
            success=True, exit_code=0, stdout="flat", stderr=""
        )
        cli = JoshCLI(josh_jar=self.JAR_MODE)
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "model.josh"
            entry.write_text("start simulation Main\nend simulation\n")
            out = Path(tmp) / "flat.josh"
            out.write_text("flat")  # _execute is mocked; pre-seed the file it "wrote"
            cli.flatten(
                FlattenConfig(entry=entry, output=out, import_base=Path(tmp))
            )

            args = mock_execute.call_args[0][0]
            self.assertEqual(args[0], "flatten")
            self.assertIn("--import-base", args)
            self.assertIn("--output", args)

    @patch.object(JoshCLI, "_execute")
    def test_raises_on_failure(self, mock_execute):
        from joshpy.cli import FlattenConfig

        mock_execute.return_value = MagicMock(
            success=False, exit_code=3, stdout="", stderr="Cannot find imported file"
        )
        cli = JoshCLI(josh_jar=self.JAR_MODE)
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "model.josh"
            entry.write_text('import "nope.josh"\n')
            with self.assertRaises(RuntimeError):
                cli.flatten(FlattenConfig(entry=entry))


class TestFlattenIntegration(unittest.TestCase):
    """Integration tests for flatten using the DEV jar."""

    JAR_MODE = JarMode.DEV
    JAVA_PATH = Path(__file__).parent.parent / ".pixi" / "envs" / "default" / "bin" / "java"

    def _cli(self):
        if not self.JAVA_PATH.exists():
            self.skipTest(f"Java not found at: {self.JAVA_PATH}")
        return JoshCLI(josh_jar=self.JAR_MODE, java_path=str(self.JAVA_PATH))

    def _make_model(self, root: Path) -> Path:
        (root / "overlays").mkdir(parents=True, exist_ok=True)
        (root / "overlays" / "fire.josh").write_text(
            "start disturbance Fire\n"
            "  threshold.init = config example.fireThreshold\n"
            "end disturbance\n"
        )
        entry = root / "model.josh"
        entry.write_text(
            'import "overlays/fire.josh"\n\n'
            "start simulation Main\n"
            "  grid.size = 10 count\n"
            "end simulation\n"
        )
        return entry

    def test_flatten_inlines_import_to_stdout(self):
        from joshpy.cli import FlattenConfig

        cli = self._cli()
        with tempfile.TemporaryDirectory() as tmp:
            entry = self._make_model(Path(tmp))
            flat = cli.flatten(FlattenConfig(entry=entry))

        # Overlay body inlined; entry body preserved; import statement gone.
        self.assertIn("start disturbance Fire", flat)
        self.assertIn("start simulation Main", flat)
        self.assertNotIn("import ", flat)

    def test_flatten_writes_output_file(self):
        from joshpy.cli import FlattenConfig

        cli = self._cli()
        with tempfile.TemporaryDirectory() as tmp:
            entry = self._make_model(Path(tmp))
            out = Path(tmp) / "flat.josh"
            flat = cli.flatten(FlattenConfig(entry=entry, output=out))

            self.assertTrue(out.exists())
            self.assertEqual(flat, out.read_text())
            self.assertIn("start disturbance Fire", out.read_text())

    def test_flatten_missing_import_raises(self):
        from joshpy.cli import FlattenConfig

        cli = self._cli()
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "bad.josh"
            entry.write_text('import "nope.josh"\n')
            with self.assertRaises(RuntimeError):
                cli.flatten(FlattenConfig(entry=entry))


class TestInspectImportsArgs(unittest.TestCase):
    """Arg-building tests for inspect-imports (mocked execution)."""

    JAR_MODE = JarMode.DEV

    @patch.object(JoshCLI, "_execute")
    def test_builds_args_and_parses_json(self, mock_execute):
        from joshpy.cli import InspectImportsConfig

        mock_execute.return_value = MagicMock(
            success=True,
            exit_code=0,
            stdout=(
                '{"entry": "/m/model.josh", "imports": ['
                '{"path": "overlays/fire.josh", '
                '"resolvedPath": "/m/overlays/fire.josh", '
                '"sourceFile": "/m/model.josh", "line": 1}]}'
            ),
            stderr="",
        )
        cli = JoshCLI(josh_jar=self.JAR_MODE)
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "model.josh"
            entry.write_text('import "overlays/fire.josh"\n')
            imports = cli.inspect_imports(
                InspectImportsConfig(entry=entry, import_base=Path(tmp))
            )

        args = mock_execute.call_args[0][0]
        self.assertEqual(args[0], "inspect-imports")
        self.assertIn("--import-base", args)
        # --json is a default-true toggle; must NOT be passed for JSON output.
        self.assertNotIn("--json", args)
        self.assertEqual(len(imports), 1)
        self.assertEqual(imports[0].path, "overlays/fire.josh")
        self.assertEqual(imports[0].resolved_path, Path("/m/overlays/fire.josh"))
        self.assertEqual(imports[0].line, 1)

    @patch.object(JoshCLI, "_execute")
    def test_human_readable_toggles_json_off(self, mock_execute):
        from joshpy.cli import InspectImportsConfig

        mock_execute.return_value = MagicMock(
            success=True, exit_code=0, stdout='{"imports": []}', stderr=""
        )
        cli = JoshCLI(josh_jar=self.JAR_MODE)
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "model.josh"
            entry.write_text("start simulation Main\nend simulation\n")
            cli.inspect_imports(
                InspectImportsConfig(entry=entry, json_output=False)
            )
        self.assertIn("--no-json", mock_execute.call_args[0][0])

    @patch.object(JoshCLI, "_execute")
    def test_raises_on_failure(self, mock_execute):
        from joshpy.cli import InspectImportsConfig

        mock_execute.return_value = MagicMock(
            success=False, exit_code=3, stdout="", stderr="Cannot find imported file"
        )
        cli = JoshCLI(josh_jar=self.JAR_MODE)
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "model.josh"
            entry.write_text('import "nope.josh"\n')
            with self.assertRaises(RuntimeError):
                cli.inspect_imports(InspectImportsConfig(entry=entry))


class TestInspectImportsIntegration(unittest.TestCase):
    """Integration tests for inspect-imports using the DEV jar."""

    JAR_MODE = JarMode.DEV
    JAVA_PATH = Path(__file__).parent.parent / ".pixi" / "envs" / "default" / "bin" / "java"

    def _cli(self):
        if not self.JAVA_PATH.exists():
            self.skipTest(f"Java not found at: {self.JAVA_PATH}")
        return JoshCLI(josh_jar=self.JAR_MODE, java_path=str(self.JAVA_PATH))

    def _make_model(self, root: Path) -> Path:
        """Entry -> overlays/fire.josh -> overlays/shared.josh (transitive)."""
        (root / "overlays").mkdir(parents=True, exist_ok=True)
        (root / "overlays" / "shared.josh").write_text(
            "start unit shared\nend unit\n"
        )
        (root / "overlays" / "fire.josh").write_text(
            'import "shared.josh"\n'
            "start disturbance Fire\n"
            "end disturbance\n"
        )
        entry = root / "model.josh"
        entry.write_text(
            'import "overlays/fire.josh"\n\n'
            "start simulation Main\n"
            "  grid.size = 10 count\n"
            "end simulation\n"
        )
        return entry

    def test_returns_transitive_closure(self):
        from joshpy.cli import InspectImportsConfig

        cli = self._cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = self._make_model(root)
            imports = cli.inspect_imports(
                InspectImportsConfig(entry=entry, import_base=root)
            )

        # Transitive: both the directly-imported overlay and its nested import.
        paths = {i.path for i in imports}
        self.assertEqual(paths, {"overlays/fire.josh", "shared.josh"})
        resolved = {i.resolved_path.name for i in imports}
        self.assertEqual(resolved, {"fire.josh", "shared.josh"})

    def test_entry_outside_import_base_resolves(self):
        """joshpy's real case: rendered entry in a job dir, base = source tree."""
        from joshpy.cli import InspectImportsConfig

        cli = self._cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            self._make_model(src)
            # Rendered entry lives outside the source tree.
            rendered = root / "model_rendered.josh"
            rendered.write_text((src / "model.josh").read_text())
            imports = cli.inspect_imports(
                InspectImportsConfig(entry=rendered, import_base=src)
            )
            # resolvedPath (the field we key off) points into the source tree
            # and is correct even though the entry lives outside import_base.
            self.assertTrue(imports)
            for info in imports:
                self.assertTrue(info.resolved_path.is_absolute())
                self.assertTrue(info.resolved_path.exists())
                self.assertTrue(info.resolved_path.is_relative_to(src))

    def test_no_import_model_empty(self):
        from joshpy.cli import InspectImportsConfig

        cli = self._cli()
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "plain.josh"
            entry.write_text("start simulation Main\nend simulation\n")
            imports = cli.inspect_imports(InspectImportsConfig(entry=entry))
        self.assertEqual(imports, [])


class TestInspectExternalsConfig(unittest.TestCase):
    """Tests for InspectExternalsConfig dataclass."""

    def test_basic_creation(self):
        """Basic config with only the required entry field."""
        from joshpy.cli import InspectExternalsConfig

        config = InspectExternalsConfig(entry=Path("simulation.josh"))
        self.assertEqual(config.entry, Path("simulation.josh"))
        self.assertIsNone(config.import_base)
        self.assertTrue(config.json_output)

    def test_frozen(self):
        """Config should be immutable."""
        from joshpy.cli import InspectExternalsConfig

        config = InspectExternalsConfig(entry=Path("simulation.josh"))
        with self.assertRaises(AttributeError):
            config.entry = Path("other.josh")  # type: ignore


class TestInspectExternalsArgs(unittest.TestCase):
    """Arg-building tests for inspect-externals (mocked execution)."""

    JAR_MODE = JarMode.DEV

    @patch.object(JoshCLI, "_execute")
    def test_builds_args_and_parses_json(self, mock_execute):
        from joshpy.cli import InspectExternalsConfig

        mock_execute.return_value = MagicMock(
            success=True,
            exit_code=0,
            stdout='{"entry": "/m/model.josh", "externals": ["precipitation", "temperature"]}',
            stderr="",
        )
        cli = JoshCLI(josh_jar=self.JAR_MODE)
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "model.josh"
            entry.write_text("start patch Default\n  temp.init = sample external temperature\n")
            externals = cli.inspect_externals(
                InspectExternalsConfig(entry=entry, import_base=Path(tmp))
            )

        args = mock_execute.call_args[0][0]
        self.assertEqual(args[0], "inspect-externals")
        self.assertIn("--import-base", args)
        # --json/--no-json both default to false; omitting both already gives JSON.
        self.assertNotIn("--json", args)
        self.assertNotIn("--no-json", args)
        self.assertEqual(externals, ["precipitation", "temperature"])

    @patch.object(JoshCLI, "_execute")
    def test_human_readable_requests_no_json(self, mock_execute):
        from joshpy.cli import InspectExternalsConfig

        mock_execute.return_value = MagicMock(
            success=True, exit_code=0, stdout='{"externals": []}', stderr=""
        )
        cli = JoshCLI(josh_jar=self.JAR_MODE)
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "model.josh"
            entry.write_text("start simulation Main\nend simulation\n")
            cli.inspect_externals(
                InspectExternalsConfig(entry=entry, json_output=False)
            )
        self.assertIn("--no-json", mock_execute.call_args[0][0])

    @patch.object(JoshCLI, "_execute")
    def test_raises_on_failure(self, mock_execute):
        from joshpy.cli import InspectExternalsConfig

        mock_execute.return_value = MagicMock(
            success=False, exit_code=3, stdout="", stderr="Cannot find imported file"
        )
        cli = JoshCLI(josh_jar=self.JAR_MODE)
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "model.josh"
            entry.write_text('import "nope.josh"\n')
            with self.assertRaises(RuntimeError):
                cli.inspect_externals(InspectExternalsConfig(entry=entry))


class TestInspectExternalsIntegration(unittest.TestCase):
    """Integration tests for inspect-externals using the DEV jar."""

    JAR_MODE = JarMode.DEV
    JAVA_PATH = Path(__file__).parent.parent / ".pixi" / "envs" / "default" / "bin" / "java"

    def _cli(self):
        if not self.JAVA_PATH.exists():
            self.skipTest(f"Java not found at: {self.JAVA_PATH}")
        cli = JoshCLI(josh_jar=self.JAR_MODE, java_path=str(self.JAVA_PATH))
        help_result = cli._execute(["--help"])
        if "inspect-externals" not in help_result.stdout:
            self.skipTest(
                "Cached dev jar predates the inspect-externals command "
                "(run `pixi run get-jars --force` to refresh it)"
            )
        return cli

    def test_finds_external_in_imported_file(self):
        """An external reference in an imported file is still discovered."""
        from joshpy.cli import InspectExternalsConfig

        cli = self._cli()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "overlays").mkdir()
            (root / "overlays" / "weather.josh").write_text(
                "start patch Default\n"
                "  precipitation.init = sample external precipitation\n"
                "end patch\n"
            )
            entry = root / "model.josh"
            entry.write_text(
                'import "overlays/weather.josh"\n\n'
                "start simulation Main\n"
                "  grid.size = 10 count\n"
                "end simulation\n"
            )
            externals = cli.inspect_externals(
                InspectExternalsConfig(entry=entry, import_base=root)
            )
        self.assertEqual(externals, ["precipitation"])

    def test_no_external_reference_is_empty(self):
        from joshpy.cli import InspectExternalsConfig

        cli = self._cli()
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "plain.josh"
            entry.write_text("start simulation Main\nend simulation\n")
            externals = cli.inspect_externals(InspectExternalsConfig(entry=entry))
        self.assertEqual(externals, [])


class TestStreamOutput(unittest.TestCase):
    """Tests for stream_output parameter in JoshCLI."""

    JAR_MODE = JarMode.DEV

    @patch("subprocess.run")
    def test_default_uses_subprocess_run(self, mock_run):
        """stream_output=False (default) should use subprocess.run."""
        mock_run.return_value = MagicMock(returncode=0, stdout="out", stderr="")
        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(script=Path("/path/sim.josh"), simulation="Main")

        result = cli.run(config)

        mock_run.assert_called_once()
        self.assertTrue(result.success)
        self.assertEqual(result.stdout, "out")

    @patch("subprocess.Popen")
    def test_stream_output_uses_popen(self, mock_popen):
        """stream_output=True should use Popen, not subprocess.run."""
        # Set up a mock process whose stdout/stderr are iterable
        mock_proc = MagicMock()
        mock_proc.stdout = iter(["Step 1 done\n", "Step 2 done\n"])
        mock_proc.stderr = iter([""])
        mock_proc.wait.return_value = None
        mock_proc.returncode = 0
        mock_popen.return_value = mock_proc

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(script=Path("/path/sim.josh"), simulation="Main")

        result = cli.run(config, stream_output=True)

        mock_popen.assert_called_once()
        self.assertTrue(result.success)
        self.assertIn("Step 1 done", result.stdout)
        self.assertIn("Step 2 done", result.stdout)

    @patch("subprocess.Popen")
    def test_stream_output_captures_stderr(self, mock_popen):
        """stream_output=True should capture stderr in CLIResult."""
        mock_proc = MagicMock()
        mock_proc.stdout = iter(["ok\n"])
        mock_proc.stderr = iter(["warning: something\n"])
        mock_proc.wait.return_value = None
        mock_proc.returncode = 1
        mock_popen.return_value = mock_proc

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(script=Path("/path/sim.josh"), simulation="Main")

        result = cli.run(config, stream_output=True)

        self.assertFalse(result.success)
        self.assertEqual(result.exit_code, 1)
        self.assertIn("warning: something", result.stderr)

    @patch("subprocess.Popen")
    def test_stream_output_writes_to_sys_stdout(self, mock_popen):
        """stream_output=True should write lines to sys.stdout."""
        import io

        mock_proc = MagicMock()
        mock_proc.stdout = iter(["hello\n"])
        mock_proc.stderr = iter([])
        mock_proc.wait.return_value = None
        mock_proc.returncode = 0
        mock_popen.return_value = mock_proc

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(script=Path("/path/sim.josh"), simulation="Main")

        captured = io.StringIO()
        with patch("sys.stdout", captured):
            cli.run(config, stream_output=True)

        self.assertIn("hello", captured.getvalue())

    @patch("subprocess.Popen")
    def test_stream_output_timeout(self, mock_popen):
        """stream_output=True with timeout should report timeout."""
        import subprocess as sp

        mock_proc = MagicMock()
        mock_proc.stdout = iter(["partial\n"])
        mock_proc.stderr = iter([])
        mock_proc.wait.side_effect = sp.TimeoutExpired(cmd=["java"], timeout=5)
        mock_proc.kill.return_value = None
        mock_popen.return_value = mock_proc

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunConfig(script=Path("/path/sim.josh"), simulation="Main")

        result = cli.run(config, stream_output=True, timeout=5)

        self.assertEqual(result.exit_code, -1)
        self.assertIn("timed out", result.stderr)

    @patch("subprocess.Popen")
    def test_stream_output_run_remote(self, mock_popen):
        """stream_output should also work with run_remote()."""
        mock_proc = MagicMock()
        mock_proc.stdout = iter(["remote step\n"])
        mock_proc.stderr = iter([])
        mock_proc.wait.return_value = None
        mock_proc.returncode = 0
        mock_popen.return_value = mock_proc

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = RunRemoteConfig(
            script=Path("/path/sim.josh"),
            simulation="Main",
            api_key="key",
        )

        result = cli.run_remote(config, stream_output=True)

        mock_popen.assert_called_once()
        self.assertTrue(result.success)
        self.assertIn("remote step", result.stdout)


class TestStageFromMinioConfig(unittest.TestCase):
    """Tests for StageFromMinioConfig."""

    def test_defaults(self):
        from joshpy.cli import StageFromMinioConfig

        config = StageFromMinioConfig(
            output_dir=Path("/tmp/out"),
            prefix="batch-jobs/abc/inputs/",
        )
        self.assertEqual(config.output_dir, Path("/tmp/out"))
        self.assertEqual(config.prefix, "batch-jobs/abc/inputs/")
        self.assertIsNone(config.minio_endpoint)
        self.assertIsNone(config.minio_access_key)
        self.assertIsNone(config.minio_secret_key)
        self.assertIsNone(config.minio_bucket)

    def test_frozen(self):
        from joshpy.cli import StageFromMinioConfig

        config = StageFromMinioConfig(output_dir=Path("/tmp"), prefix="p/")
        with self.assertRaises(AttributeError):
            config.prefix = "other/"


class TestStageFromMinio(unittest.TestCase):
    """Tests for JoshCLI.stage_from_minio()."""

    JAR_MODE = JarMode.LOCAL

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_basic_args(self, mock_run, _mock_jar):
        """stage_from_minio() should build correct CLI args."""
        from joshpy.cli import StageFromMinioConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = StageFromMinioConfig(
            output_dir=Path("/tmp/out"),
            prefix="batch-jobs/abc/inputs/",
        )
        cli.stage_from_minio(config)

        cmd = mock_run.call_args[0][0]
        self.assertIn("stageFromMinio", cmd)
        self.assertIn("--output-dir", cmd)
        self.assertIn("--prefix", cmd)
        prefix_idx = cmd.index("--prefix")
        self.assertEqual(cmd[prefix_idx + 1], "batch-jobs/abc/inputs/")

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_minio_flags_only_when_set(self, mock_run, _mock_jar):
        """Only non-None minio flags should be passed."""
        from joshpy.cli import StageFromMinioConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)

        # With no minio flags
        config_no_minio = StageFromMinioConfig(
            output_dir=Path("/tmp/out"), prefix="p/"
        )
        cli.stage_from_minio(config_no_minio)
        cmd = mock_run.call_args[0][0]
        self.assertNotIn("--minio-endpoint", cmd)
        self.assertNotIn("--minio-access-key", cmd)
        self.assertNotIn("--minio-secret-key", cmd)
        self.assertNotIn("--minio-bucket", cmd)

        # With all minio flags
        config_with_minio = StageFromMinioConfig(
            output_dir=Path("/tmp/out"),
            prefix="p/",
            minio_endpoint="https://storage.example.com",
            minio_access_key="AKID",
            minio_secret_key="SECRET",
            minio_bucket="my-bucket",
        )
        cli.stage_from_minio(config_with_minio)
        cmd = mock_run.call_args[0][0]
        self.assertIn("--minio-endpoint", cmd)
        self.assertIn("--minio-access-key", cmd)
        self.assertIn("--minio-secret-key", cmd)
        self.assertIn("--minio-bucket", cmd)
        ep_idx = cmd.index("--minio-endpoint")
        self.assertEqual(cmd[ep_idx + 1], "https://storage.example.com")
        bucket_idx = cmd.index("--minio-bucket")
        self.assertEqual(cmd[bucket_idx + 1], "my-bucket")

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_extra_flags(self, mock_run, _mock_jar):
        """config_file, ensure_bucket_exists, minio_path only emitted when set."""
        from joshpy.cli import StageFromMinioConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        cli = JoshCLI(josh_jar=self.JAR_MODE)

        cli.stage_from_minio(
            StageFromMinioConfig(
                output_dir=Path("/tmp/out"),
                prefix="p/",
                config_file=Path("/etc/josh.json"),
                ensure_bucket_exists=True,
                minio_path="models/v1/",
            ),
        )
        cmd = mock_run.call_args[0][0]
        self.assertTrue(any(c.startswith("--config-file=") for c in cmd))
        self.assertIn("--ensure-bucket-exists", cmd)
        self.assertIn("--minio-path=models/v1/", cmd)


class TestStageToMinio(unittest.TestCase):
    """Tests for JoshCLI.stage_to_minio()."""

    JAR_MODE = JarMode.LOCAL

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_basic_args(self, mock_run, _mock_jar):
        """stage_to_minio() should build correct CLI args."""
        from joshpy.cli import StageToMinioConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = StageToMinioConfig(
            input_dir=Path("/tmp/inputs"),
            prefix="batch-jobs/abc/inputs/",
        )
        cli.stage_to_minio(config)

        cmd = mock_run.call_args[0][0]
        self.assertIn("stageToMinio", cmd)
        self.assertIn("--input-dir", cmd)
        self.assertIn("--prefix", cmd)
        prefix_idx = cmd.index("--prefix")
        self.assertEqual(cmd[prefix_idx + 1], "batch-jobs/abc/inputs/")

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_minio_flags_only_when_set(self, mock_run, _mock_jar):
        """Only non-None minio flags should be passed."""
        from joshpy.cli import StageToMinioConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)

        # With no minio flags
        config_no_minio = StageToMinioConfig(
            input_dir=Path("/tmp/inputs"), prefix="p/"
        )
        cli.stage_to_minio(config_no_minio)
        cmd = mock_run.call_args[0][0]
        self.assertNotIn("--minio-endpoint", cmd)
        self.assertNotIn("--minio-access-key", cmd)
        self.assertNotIn("--minio-secret-key", cmd)
        self.assertNotIn("--minio-bucket", cmd)

        # With all minio flags
        config_with_minio = StageToMinioConfig(
            input_dir=Path("/tmp/inputs"),
            prefix="p/",
            minio_endpoint="https://storage.example.com",
            minio_access_key="AKID",
            minio_secret_key="SECRET",
            minio_bucket="my-bucket",
        )
        cli.stage_to_minio(config_with_minio)
        cmd = mock_run.call_args[0][0]
        self.assertIn("--minio-endpoint", cmd)
        self.assertIn("--minio-bucket", cmd)
        ep_idx = cmd.index("--minio-endpoint")
        self.assertEqual(cmd[ep_idx + 1], "https://storage.example.com")

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_extra_flags(self, mock_run, _mock_jar):
        """config_file, ensure_bucket_exists, minio_path only emitted when set."""
        from joshpy.cli import StageToMinioConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        cli = JoshCLI(josh_jar=self.JAR_MODE)

        # Defaults: none of the extras
        cli.stage_to_minio(
            StageToMinioConfig(input_dir=Path("/tmp/inputs"), prefix="p/"),
        )
        cmd = mock_run.call_args[0][0]
        self.assertFalse(any(c.startswith("--config-file=") for c in cmd))
        self.assertNotIn("--ensure-bucket-exists", cmd)
        self.assertFalse(any(c.startswith("--minio-path=") for c in cmd))

        # All extras set
        cli.stage_to_minio(
            StageToMinioConfig(
                input_dir=Path("/tmp/inputs"),
                prefix="p/",
                config_file=Path("/etc/josh.json"),
                ensure_bucket_exists=True,
                minio_path="models/v1/",
            ),
        )
        cmd = mock_run.call_args[0][0]
        self.assertTrue(any(c.startswith("--config-file=") for c in cmd))
        self.assertIn("--ensure-bucket-exists", cmd)
        self.assertIn("--minio-path=models/v1/", cmd)


class TestStageToMinioConfig(unittest.TestCase):
    """Tests for StageToMinioConfig dataclass."""

    def test_basic_creation(self):
        from joshpy.cli import StageToMinioConfig

        config = StageToMinioConfig(
            input_dir=Path("/tmp/inputs"), prefix="batch-jobs/abc/"
        )
        self.assertEqual(config.input_dir, Path("/tmp/inputs"))
        self.assertEqual(config.prefix, "batch-jobs/abc/")
        self.assertIsNone(config.minio_endpoint)

    def test_frozen(self):
        from joshpy.cli import StageToMinioConfig

        config = StageToMinioConfig(
            input_dir=Path("/tmp/inputs"), prefix="p/"
        )
        with self.assertRaises(AttributeError):
            config.prefix = "other/"


class TestBatchRemote(unittest.TestCase):
    """Tests for JoshCLI.batch_remote()."""

    JAR_MODE = JarMode.LOCAL

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_basic_args(self, mock_run, _mock_jar):
        """batch_remote() should build correct CLI args."""
        from joshpy.cli import BatchRemoteConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = BatchRemoteConfig(
            simulation="Main",
            target="gke-test",
            minio_prefix="sweeps/test/",
        )
        result = cli.batch_remote(config)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertIn("batchRemote", cmd)
        self.assertIn("Main", cmd)
        self.assertIn("--target=gke-test", cmd)
        self.assertIn("--minio-prefix=sweeps/test/", cmd)
        # No positional script arg anymore; simulation is trailing positional
        self.assertFalse(any("sim.josh" in c for c in cmd))
        # Simulation name is the trailing positional (after all flags)
        self.assertEqual(cmd[-1], "Main")

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_replicates(self, mock_run, _mock_jar):
        """batch_remote() should include --replicates when > 1."""
        from joshpy.cli import BatchRemoteConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = BatchRemoteConfig(
            simulation="Main",
            target="gke-test",
            minio_prefix="sweeps/test/",
            replicates=5,
        )
        cli.batch_remote(config)

        cmd = mock_run.call_args[0][0]
        self.assertIn("--replicates=5", cmd)

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_replicate_indices(self, mock_run, _mock_jar):
        """batch_remote() emits --replicate-indices and omits --replicates/-start."""
        from joshpy.cli import BatchRemoteConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = BatchRemoteConfig(
            simulation="Main",
            target="gke-test",
            minio_prefix="sweeps/test/",
            replicates=5,
            replicate_start=2,
            replicate_indices=[3, 7, 8],
        )
        cli.batch_remote(config)

        cmd = mock_run.call_args[0][0]
        self.assertIn("--replicate-indices=3,7,8", cmd)
        self.assertNotIn("--replicates=5", cmd)
        self.assertFalse(any(c.startswith("--replicate-start") for c in cmd))

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_replicates_default_omitted(self, mock_run, _mock_jar):
        """batch_remote() should omit --replicates when == 1."""
        from joshpy.cli import BatchRemoteConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = BatchRemoteConfig(
            simulation="Main",
            target="gke-test",
            minio_prefix="sweeps/test/",
        )
        cli.batch_remote(config)

        cmd = mock_run.call_args[0][0]
        self.assertFalse(any("--replicates" in c for c in cmd))

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_no_wait(self, mock_run, _mock_jar):
        """batch_remote() should include --no-wait flag."""
        from joshpy.cli import BatchRemoteConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = BatchRemoteConfig(
            simulation="Main",
            target="gke-test",
            minio_prefix="sweeps/test/",
            no_wait=True,
        )
        cli.batch_remote(config)

        cmd = mock_run.call_args[0][0]
        self.assertIn("--no-wait", cmd)

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_no_wait_default_omitted(self, mock_run, _mock_jar):
        """batch_remote() should omit --no-wait when False."""
        from joshpy.cli import BatchRemoteConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = BatchRemoteConfig(
            simulation="Main",
            target="gke-test",
            minio_prefix="sweeps/test/",
        )
        cli.batch_remote(config)

        cmd = mock_run.call_args[0][0]
        self.assertNotIn("--no-wait", cmd)

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_poll_interval_and_timeout(self, mock_run, _mock_jar):
        """batch_remote() should include --poll-interval and --timeout."""
        from joshpy.cli import BatchRemoteConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = BatchRemoteConfig(
            simulation="Main",
            target="gke-test",
            minio_prefix="sweeps/test/",
            poll_interval=30,
            timeout=600,
        )
        cli.batch_remote(config)

        cmd = mock_run.call_args[0][0]
        self.assertIn("--poll-interval=30", cmd)
        self.assertIn("--timeout=600", cmd)

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_require_prestaged(self, mock_run, _mock_jar):
        """batch_remote() should include --require-prestaged when set."""
        from joshpy.cli import BatchRemoteConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = BatchRemoteConfig(
            simulation="Main",
            target="gke-test",
            minio_prefix="sweeps/test/",
            require_prestaged=True,
        )
        cli.batch_remote(config)

        cmd = mock_run.call_args[0][0]
        self.assertIn("--require-prestaged", cmd)

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_custom_tags_emitted(self, mock_run, _mock_jar):
        """batch_remote() should emit --custom-tag name=value for each tag."""
        from joshpy.cli import BatchRemoteConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = BatchRemoteConfig(
            simulation="Main",
            target="gke-test",
            minio_prefix="sweeps/test/",
            custom_tags={"run_hash": "abcdef012345", "label": "exp-1"},
        )
        cli.batch_remote(config)

        cmd = mock_run.call_args[0][0]
        # Each tag becomes two adjacent args: "--custom-tag", "name=value"
        self.assertIn("--custom-tag", cmd)
        self.assertIn("run_hash=abcdef012345", cmd)
        self.assertIn("label=exp-1", cmd)
        # Sanity: two pairs for two tags
        self.assertEqual(cmd.count("--custom-tag"), 2)

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_custom_tags_empty_default_omitted(self, mock_run, _mock_jar):
        """Empty custom_tags dict emits no --custom-tag flags."""
        from joshpy.cli import BatchRemoteConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = BatchRemoteConfig(
            simulation="Main",
            target="gke-test",
            minio_prefix="sweeps/test/",
        )
        cli.batch_remote(config)

        cmd = mock_run.call_args[0][0]
        self.assertNotIn("--custom-tag", cmd)

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_replicate_start(self, mock_run, _mock_jar):
        """batch_remote() should emit --replicate-start=K when nonzero."""
        from joshpy.cli import BatchRemoteConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = BatchRemoteConfig(
            simulation="Main",
            target="gke-test",
            minio_prefix="sweeps/test/",
            replicate_start=7,
        )
        cli.batch_remote(config)

        cmd = mock_run.call_args[0][0]
        self.assertIn("--replicate-start=7", cmd)

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_replicate_start_default_omitted(self, mock_run, _mock_jar):
        """batch_remote() should omit --replicate-start when 0."""
        from joshpy.cli import BatchRemoteConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = BatchRemoteConfig(
            simulation="Main",
            target="gke-test",
            minio_prefix="sweeps/test/",
        )
        cli.batch_remote(config)

        cmd = mock_run.call_args[0][0]
        self.assertFalse(any("--replicate-start" in c for c in cmd))


class TestBatchRemoteConfig(unittest.TestCase):
    """Tests for BatchRemoteConfig dataclass."""

    def test_basic_creation(self):
        from joshpy.cli import BatchRemoteConfig

        config = BatchRemoteConfig(
            simulation="Main",
            target="gke-test",
            minio_prefix="sweeps/test/",
        )
        self.assertEqual(config.simulation, "Main")
        self.assertEqual(config.target, "gke-test")
        self.assertEqual(config.minio_prefix, "sweeps/test/")
        self.assertEqual(config.replicates, 1)
        self.assertFalse(config.no_wait)
        self.assertIsNone(config.poll_interval)
        self.assertIsNone(config.timeout)
        self.assertFalse(config.require_prestaged)
        # stage_from_local_dir is intentionally not exposed — joshpy's
        # staging model is always explicit stage_to_minio + require_prestaged.
        self.assertFalse(hasattr(config, "stage_from_local_dir"))

    def test_frozen(self):
        from joshpy.cli import BatchRemoteConfig

        config = BatchRemoteConfig(
            simulation="Main",
            target="gke-test",
            minio_prefix="sweeps/test/",
        )
        with self.assertRaises(AttributeError):
            config.target = "other"


class TestPreprocessBatchNetcdf(unittest.TestCase):
    """Tests for JoshCLI.preprocess_batch() with NetcdfPreprocessBatchConfig."""

    JAR_MODE = JarMode.LOCAL

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_basic_args(self, mock_run, _mock_jar):
        """preprocess_batch() should build correct CLI args."""
        from joshpy.cli import NetcdfPreprocessBatchConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = NetcdfPreprocessBatchConfig(
            script=Path("/path/to/sim.josh"),
            simulation="Main",
            data_file=Path("/path/to/data.nc"),
            variable="temperature",
            units="K",
            output=Path("/path/to/output.jshd"),
            target="gke-test",
        )
        result = cli.preprocess_batch(config)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertIn("preprocessBatch", cmd)
        self.assertTrue(any("sim.josh" in c for c in cmd))
        self.assertIn("Main", cmd)
        self.assertTrue(any("data.nc" in c for c in cmd))
        self.assertIn("temperature", cmd)
        self.assertIn("K", cmd)
        self.assertTrue(any("output.jshd" in c for c in cmd))
        self.assertIn("--target=gke-test", cmd)
        # x_coord/y_coord/time_coord default to lon/lat/time and are always emitted
        self.assertIn("--x-coord=lon", cmd)
        self.assertIn("--y-coord=lat", cmd)
        self.assertIn("--time-dim=time", cmd)

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_positional_arg_order(self, mock_run, _mock_jar):
        """preprocessBatch positional args must be in correct order."""
        from joshpy.cli import NetcdfPreprocessBatchConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = NetcdfPreprocessBatchConfig(
            script=Path("/path/to/sim.josh"),
            simulation="Main",
            data_file=Path("/path/to/data.nc"),
            variable="temp",
            units="K",
            output=Path("/path/to/out.jshd"),
            target="gke-test",
        )
        cli.preprocess_batch(config)

        cmd = mock_run.call_args[0][0]
        # Find indices of positional args after "preprocessBatch"
        pb_idx = cmd.index("preprocessBatch")
        self.assertIn("Main", cmd[pb_idx + 2:pb_idx + 3])
        self.assertIn("temp", cmd)
        self.assertIn("K", cmd)
        # --target should come after positional args
        target_idx = cmd.index("--target=gke-test")
        self.assertGreater(target_idx, pb_idx + 6)

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_optional_flags(self, mock_run, _mock_jar):
        """preprocess_batch() should include optional flags only when set."""
        from joshpy.cli import NetcdfPreprocessBatchConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        cli = JoshCLI(josh_jar=self.JAR_MODE)

        # Defaults: no optional flags beyond x-coord/y-coord/time-dim
        cli.preprocess_batch(
            NetcdfPreprocessBatchConfig(
                script=Path("/s.josh"), simulation="M",
                data_file=Path("/d.nc"), variable="v", units="u",
                output=Path("/o.jshd"), target="t",
            ),
        )
        cmd = mock_run.call_args[0][0]
        for flag in ("--crs=", "--timestep=", "--default-value=", "--parallel",
                     "--amend", "--no-wait", "--poll-interval=", "--timeout=",
                     "--time-type=", "--time-start=", "--time-unit=", "--time-count=",
                     "--time-increment=", "--time-interval=", "--time-instant="):
            self.assertFalse(
                any(c == flag or c.startswith(flag) for c in cmd),
                f"unexpected {flag} in defaults",
            )

        # All set
        cli.preprocess_batch(
            NetcdfPreprocessBatchConfig(
                script=Path("/s.josh"), simulation="M",
                data_file=Path("/d.nc"), variable="v", units="u",
                output=Path("/o.jshd"), target="t",
                crs="EPSG:4326",
                x_coord="lon", y_coord="lat", time_coord="time",
                timestep=0, default_value=-999.0,
                parallel=True, amend=True,
                no_wait=True, poll_interval=30, timeout=600,
                time_type="count", time_start="2015", time_unit="year",
                time_count=10, time_increment=1, time_interval="P1M",
                time_instant="2020",
            ),
        )
        cmd = mock_run.call_args[0][0]
        self.assertIn("--crs=EPSG:4326", cmd)
        self.assertIn("--x-coord=lon", cmd)
        self.assertIn("--y-coord=lat", cmd)
        self.assertIn("--time-dim=time", cmd)
        self.assertIn("--timestep=0", cmd)
        self.assertIn("--default-value=-999.0", cmd)
        self.assertIn("--parallel", cmd)
        self.assertIn("--amend", cmd)
        self.assertIn("--no-wait", cmd)
        self.assertIn("--poll-interval=30", cmd)
        self.assertIn("--timeout=600", cmd)
        self.assertIn("--time-type=count", cmd)
        self.assertIn("--time-start=2015", cmd)
        self.assertIn("--time-unit=year", cmd)
        self.assertIn("--time-count=10", cmd)
        self.assertIn("--time-increment=1", cmd)
        self.assertIn("--time-interval=P1M", cmd)
        self.assertIn("--time-instant=2020", cmd)

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_no_time_dim(self, mock_run, _mock_jar):
        """time_coord=None should emit --no-time-dim and suppress --time-dim."""
        from joshpy.cli import NetcdfPreprocessBatchConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        cli = JoshCLI(josh_jar=self.JAR_MODE)

        cli.preprocess_batch(
            NetcdfPreprocessBatchConfig(
                script=Path("/s.josh"), simulation="M",
                data_file=Path("/d.nc"), variable="v", units="u",
                output=Path("/o.jshd"), target="t",
                time_coord=None,
            ),
        )
        cmd = mock_run.call_args[0][0]
        self.assertIn("--no-time-dim", cmd)
        self.assertFalse(any(c.startswith("--time-dim=") for c in cmd))

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_symlinked_data_file_arg_is_not_resolved_through(self, mock_run, _mock_jar):
        """preprocess_batch() must pass a symlink's own path, not resolve() through it.

        preprocessBatch derives its upload scope from the script's parent
        directory and requires data_file to resolve as a path inside it
        (josh's PreprocessBatchCommand). GridSpec's batch methods satisfy
        that by symlinking the real data file into the same directory as
        the rendered stub script. If this method used Path.resolve() (which
        follows symlinks) instead of Path.absolute(), the CLI arg would
        silently become the symlink's real target -- outside the staged
        directory -- defeating that colocation and reproducing the original
        "dataFile is outside input directory" failure after uploading the
        whole scope regardless.
        """
        from joshpy.cli import NetcdfPreprocessBatchConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        cli = JoshCLI(josh_jar=self.JAR_MODE)

        with tempfile.TemporaryDirectory() as real_dir, \
                tempfile.TemporaryDirectory() as staging_dir:
            real_data_file = Path(real_dir) / "data.nc"
            real_data_file.write_bytes(b"fake netcdf")

            script_path = Path(staging_dir) / "Preprocess.josh"
            script_path.write_text("start simulation Preprocess\nend simulation\n")

            staged_data_file = Path(staging_dir) / "data.nc"
            os.symlink(real_data_file.resolve(), staged_data_file)

            cli.preprocess_batch(
                NetcdfPreprocessBatchConfig(
                    script=script_path,
                    simulation="Preprocess",
                    data_file=staged_data_file,
                    variable="tas",
                    units="K",
                    output=Path(staging_dir) / "out.jshd",
                    target="gke-test",
                ),
            )

        cmd = mock_run.call_args[0][0]
        pb_idx = cmd.index("preprocessBatch")
        data_file_arg = cmd[pb_idx + 3]

        # The passed arg must be the symlink's own path (inside staging_dir),
        # not the real file it points to (inside real_dir).
        self.assertEqual(Path(data_file_arg).parent, Path(staging_dir))
        self.assertNotEqual(Path(data_file_arg).parent, Path(real_dir))
        self.assertTrue(data_file_arg.endswith("data.nc"))


class TestPreprocessBatchGeotiff(unittest.TestCase):
    """Tests for JoshCLI.preprocess_batch() with GeotiffPreprocessBatchConfig."""

    JAR_MODE = JarMode.LOCAL

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_basic_args(self, mock_run, _mock_jar):
        """preprocess_batch() should build correct CLI args for GeoTIFF."""
        from joshpy.cli import GeotiffPreprocessBatchConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = GeotiffPreprocessBatchConfig(
            script=Path("/path/to/sim.josh"),
            simulation="Main",
            data_file=Path("/path/to/cover.tif"),
            band=0,
            units="percent",
            output=Path("/path/to/cover.jshd"),
            target="gke-test",
            timestep=0,
            crs="EPSG:4326",
        )
        result = cli.preprocess_batch(config)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertIn("preprocessBatch", cmd)
        self.assertIn("0", cmd)  # band index
        self.assertIn("percent", cmd)
        self.assertIn("--target=gke-test", cmd)
        self.assertIn("--timestep=0", cmd)  # Required for GeoTIFF
        self.assertIn("--crs=EPSG:4326", cmd)
        # GeoTIFF should NOT have NetCDF-only coordinate/time-axis flags
        for flag in ("--x-coord=", "--y-coord=", "--time-dim=", "--no-time-dim",
                     "--time-type="):
            self.assertFalse(any(c.startswith(flag) for c in cmd), f"unexpected {flag}")


class TestPreprocessBatchCsv(unittest.TestCase):
    """Tests for JoshCLI.preprocess_batch() with CsvPreprocessBatchConfig."""

    JAR_MODE = JarMode.LOCAL

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_basic_args(self, mock_run, _mock_jar):
        """preprocess_batch() should build correct CLI args for CSV."""
        from joshpy.cli import CsvPreprocessBatchConfig

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = CsvPreprocessBatchConfig(
            script=Path("/path/to/sim.josh"),
            simulation="Main",
            data_file=Path("/path/to/stations.csv"),
            variable="precipitation",
            units="mm",
            output=Path("/path/to/precip.jshd"),
            target="gke-test",
            timestep=0,
        )
        result = cli.preprocess_batch(config)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertIn("preprocessBatch", cmd)
        self.assertIn("precipitation", cmd)  # variable/column name
        self.assertIn("mm", cmd)
        self.assertIn("--target=gke-test", cmd)
        self.assertIn("--timestep=0", cmd)  # Required for CSV


class TestPollBatch(unittest.TestCase):
    """Tests for JoshCLI.poll_batch()."""

    JAR_MODE = JarMode.LOCAL

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_basic_args(self, mock_run, _mock_jar):
        """poll_batch() should build correct CLI args."""
        from joshpy.cli import PollBatchConfig

        mock_run.return_value = MagicMock(returncode=0, stdout='{"status":"complete"}', stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        config = PollBatchConfig(job_id="abc-123", target="gke-test")
        result = cli.poll_batch(config)

        self.assertTrue(result.success)
        cmd = mock_run.call_args[0][0]
        self.assertIn("pollBatch", cmd)
        self.assertIn("abc-123", cmd)
        self.assertIn("--target=gke-test", cmd)

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_exit_code_2_running(self, mock_run, _mock_jar):
        """poll_batch() exit code 2 means job is still running."""
        from joshpy.cli import PollBatchConfig

        mock_run.return_value = MagicMock(returncode=2, stdout="", stderr="")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        result = cli.poll_batch(PollBatchConfig(job_id="abc", target="t"))
        self.assertFalse(result.success)
        self.assertEqual(result.exit_code, 2)

    @patch("joshpy.jar.JarManager.get_jar", return_value=Path("/fake/joshsim-fat.jar"))
    @patch("subprocess.run")
    def test_exit_code_100_poll_failure(self, mock_run, _mock_jar):
        """poll_batch() exit code 100 means transient poll failure."""
        from joshpy.cli import PollBatchConfig

        mock_run.return_value = MagicMock(returncode=100, stdout="", stderr="poll failed")

        cli = JoshCLI(josh_jar=self.JAR_MODE)
        result = cli.poll_batch(PollBatchConfig(job_id="abc", target="t"))
        self.assertEqual(result.exit_code, 100)


class TestPollBatchConfig(unittest.TestCase):
    """Tests for PollBatchConfig dataclass."""

    def test_basic_creation(self):
        from joshpy.cli import PollBatchConfig

        config = PollBatchConfig(job_id="abc-123", target="gke-test")
        self.assertEqual(config.job_id, "abc-123")
        self.assertEqual(config.target, "gke-test")

    def test_frozen(self):
        from joshpy.cli import PollBatchConfig

        config = PollBatchConfig(job_id="abc", target="t")
        with self.assertRaises(AttributeError):
            config.job_id = "other"


class TestNetcdfPreprocessBatchConfig(unittest.TestCase):
    """Tests for NetcdfPreprocessBatchConfig dataclass."""

    def test_basic_creation(self):
        """Basic config with required fields and defaults."""
        from joshpy.cli import NetcdfPreprocessBatchConfig

        config = NetcdfPreprocessBatchConfig(
            script=Path("/path/to/sim.josh"),
            simulation="Main",
            data_file=Path("/path/to/data.nc"),
            variable="temp",
            units="K",
            output=Path("/path/to/out.jshd"),
            target="gke-test",
        )
        self.assertEqual(config.variable, "temp")
        self.assertEqual(config.target, "gke-test")
        self.assertEqual(config.x_coord, "lon")
        self.assertEqual(config.y_coord, "lat")
        self.assertEqual(config.time_coord, "time")
        self.assertIsNone(config.timestep)

    def test_frozen(self):
        from joshpy.cli import NetcdfPreprocessBatchConfig

        config = NetcdfPreprocessBatchConfig(
            script=Path("/path/to/sim.josh"),
            simulation="Main",
            data_file=Path("/path/to/data.nc"),
            variable="temp",
            units="K",
            output=Path("/path/to/out.jshd"),
            target="gke-test",
        )
        with self.assertRaises(AttributeError):
            config.target = "other"

    def test_invalid_extension(self):
        """Should raise ValueError for non-NetCDF file."""
        from joshpy.cli import NetcdfPreprocessBatchConfig

        with self.assertRaises(ValueError) as ctx:
            NetcdfPreprocessBatchConfig(
                script=Path("/path/to/sim.josh"),
                simulation="Main",
                data_file=Path("/path/to/data.tif"),
                variable="temp",
                units="K",
                output=Path("/path/to/out.jshd"),
                target="gke-test",
            )
        self.assertIn(".nc", str(ctx.exception))


class TestGeotiffPreprocessBatchConfig(unittest.TestCase):
    """Tests for GeotiffPreprocessBatchConfig dataclass."""

    def test_basic_creation(self):
        """Basic config with required fields."""
        from joshpy.cli import GeotiffPreprocessBatchConfig

        config = GeotiffPreprocessBatchConfig(
            script=Path("/path/to/sim.josh"),
            simulation="Main",
            data_file=Path("/path/to/cover.tif"),
            band=0,
            units="percent",
            output=Path("/path/to/cover.jshd"),
            target="gke-test",
            timestep=0,
        )
        self.assertEqual(config.band, 0)
        self.assertEqual(config.timestep, 0)
        self.assertEqual(config.target, "gke-test")

    def test_negative_band(self):
        """Should raise ValueError for negative band."""
        from joshpy.cli import GeotiffPreprocessBatchConfig

        with self.assertRaises(ValueError) as ctx:
            GeotiffPreprocessBatchConfig(
                script=Path("/path/to/sim.josh"),
                simulation="Main",
                data_file=Path("/path/to/cover.tif"),
                band=-1,
                units="percent",
                output=Path("/path/to/cover.jshd"),
                target="gke-test",
                timestep=0,
            )
        self.assertIn("band", str(ctx.exception))

    def test_negative_timestep(self):
        """Should raise ValueError for negative timestep."""
        from joshpy.cli import GeotiffPreprocessBatchConfig

        with self.assertRaises(ValueError) as ctx:
            GeotiffPreprocessBatchConfig(
                script=Path("/path/to/sim.josh"),
                simulation="Main",
                data_file=Path("/path/to/cover.tif"),
                band=0,
                units="percent",
                output=Path("/path/to/cover.jshd"),
                target="gke-test",
                timestep=-1,
            )
        self.assertIn("timestep", str(ctx.exception))

    def test_invalid_extension(self):
        """Should raise ValueError for non-GeoTIFF file."""
        from joshpy.cli import GeotiffPreprocessBatchConfig

        with self.assertRaises(ValueError) as ctx:
            GeotiffPreprocessBatchConfig(
                script=Path("/path/to/sim.josh"),
                simulation="Main",
                data_file=Path("/path/to/data.nc"),
                band=0,
                units="percent",
                output=Path("/path/to/out.jshd"),
                target="gke-test",
                timestep=0,
            )
        self.assertIn(".tif", str(ctx.exception))


class TestCsvPreprocessBatchConfig(unittest.TestCase):
    """Tests for CsvPreprocessBatchConfig dataclass."""

    def test_basic_creation(self):
        """Basic config with required fields."""
        from joshpy.cli import CsvPreprocessBatchConfig

        config = CsvPreprocessBatchConfig(
            script=Path("/path/to/sim.josh"),
            simulation="Main",
            data_file=Path("/path/to/stations.csv"),
            variable="precipitation",
            units="mm",
            output=Path("/path/to/precip.jshd"),
            target="gke-test",
            timestep=0,
        )
        self.assertEqual(config.variable, "precipitation")
        self.assertEqual(config.timestep, 0)
        self.assertEqual(config.target, "gke-test")

    def test_negative_timestep(self):
        """Should raise ValueError for negative timestep."""
        from joshpy.cli import CsvPreprocessBatchConfig

        with self.assertRaises(ValueError) as ctx:
            CsvPreprocessBatchConfig(
                script=Path("/path/to/sim.josh"),
                simulation="Main",
                data_file=Path("/path/to/data.csv"),
                variable="temp",
                units="K",
                output=Path("/path/to/out.jshd"),
                target="gke-test",
                timestep=-1,
            )
        self.assertIn("timestep", str(ctx.exception))

    def test_invalid_extension(self):
        """Should raise ValueError for non-CSV file."""
        from joshpy.cli import CsvPreprocessBatchConfig

        with self.assertRaises(ValueError) as ctx:
            CsvPreprocessBatchConfig(
                script=Path("/path/to/sim.josh"),
                simulation="Main",
                data_file=Path("/path/to/data.nc"),
                variable="temp",
                units="K",
                output=Path("/path/to/out.jshd"),
                target="gke-test",
                timestep=0,
            )
        self.assertIn(".csv", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
