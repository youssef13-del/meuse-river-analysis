"""Regression tests with synthetic observations only."""

import hashlib
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from run_pipeline import run
from src import acquire, harmonise, imputation, matching, questions, validation


class PipelineTests(unittest.TestCase):
    def test_archive_integrity_uses_original_bytes(self):
        raw = b'{"data": []}'
        info = dict(file="raw/FR/sample.json", bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        with ZipFile(BytesIO(), "w") as archive:
            archive.writestr("meuse_data/" + info["file"], raw)
            self.assertTrue(acquire.verify_file(archive, info)[1]["integrity_ok"])
            self.assertFalse(acquire.verify_file(archive, dict(info, bytes=1))[1]["integrity_ok"])

    def test_missing_inputs_do_not_change_working_directory(self):
        original = Path.cwd()
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "national CSVs"):
                run(folder)
            with self.assertRaises(FileNotFoundError):
                run(folder, Path(folder) / "missing.zip", from_stage=6)
            with self.assertRaises(FileNotFoundError):
                run(folder, from_stage=7)
            self.assertEqual(Path.cwd(), original)

    def test_dutch_missing_codes_survive_unit_conversion(self):
        samples = [999999999, 9.99999e37, 120]
        frame = pd.DataFrame(
            dict(
                country="NL",
                variable="water_level",
                unit_raw="cm",
                unit="m",
                value_raw=samples,
                value=[x * 0.01 for x in samples],
                conversion_factor=0.01,
                latitude=51.0,
                longitude=5.0,
                harmonisation_flags="",
                status="UNKNOWN",
            )
        )
        checked = harmonise.check_values(frame, harmonise.Report())
        self.assertEqual(checked.quality_flag.tolist(), ["missing", "missing", "unvalidated"])
        self.assertTrue(checked.value.iloc[:2].isna().all())
        self.assertAlmostEqual(checked.value.iloc[2], 1.2)

    def test_negative_water_level_is_preserved(self):
        frame = pd.DataFrame(
            dict(
                row_id=["a", "b"],
                variable=["water_level", "discharge"],
                value=["-1", "-2"],
                value_num=[-1.0, -2.0],
                status="UNKNOWN",
                quality_flag="unvalidated",
            )
        )
        result, log = validation.repair_obvious_errors(frame)
        self.assertEqual(result.value.tolist(), ["-1", ""])
        self.assertEqual(log.old_value.tolist(), ["-2"])
        self.assertEqual(frame.value.tolist(), ["-1", "-2"])

    def test_complete_series_and_invalidated_gaps(self):
        for repaired in (False, True):
            with self.subTest(repaired=repaired):
                data = pd.DataFrame(
                    dict(
                        row_id=[1, 2, 3],
                        value=[1.0, np.nan if repaired else 2.0, 3.0],
                        is_repaired=[False, repaired, False],
                        in_study_period=True,
                        series_id="sample",
                        period="P1",
                        station_id="s1",
                        station_name="Example",
                        country="BE",
                        variable="discharge",
                        aggregation="mean",
                        unit="m3/s",
                        height_reference="none",
                        time_step="hourly",
                        method="test",
                        time_utc=pd.date_range("2021-07-01", periods=3, freq="h", tz="UTC"),
                        status="UNKNOWN",
                        quality_flag="unvalidated",
                    )
                )
                series = imputation.make_series(data)
                gaps, members = imputation.find_gaps(series)
                scores, _ = imputation.evaluate(gaps, series)
                out, decisions, log = imputation.fill_gaps(data, series, gaps, members, scores)
                imputation.verify(data, out, decisions, log)
                self.assertFalse(out.is_imputed.any())
                self.assertEqual(len(decisions), int(repaired))

    def test_irregular_time_grid_is_rejected(self):
        data = pd.DataFrame(
            dict(
                series_id="sample",
                period="P1",
                station_id="s1",
                variable="discharge",
                aggregation="mean",
                unit="m3/s",
                height_reference="none",
                time_step="hourly",
                time_utc=["2021-07-01T00:00Z", "2021-07-01T02:00Z"],
            )
        )
        with self.assertRaisesRegex(ValueError, "irrégulière"):
            imputation.make_series(data)

    def test_interpolation_uses_two_observed_bounds(self):
        self.assertIsNone(imputation.interpolate(np.array([np.nan, 4.0]), 0, 1))
        np.testing.assert_allclose(
            imputation.interpolate(np.array([1.0, np.nan, np.nan, 4.0]), 1, 3), [2.0, 3.0]
        )

    def test_chooz_sign_is_independent_of_country_order(self):
        pairs = pd.DataFrame(
            {
                "a": [matching.FR, matching.BE, "other"],
                "b": [matching.BE, matching.FR, matching.FR],
                "difference": [-4.0, 4.0, 100.0],
                "period": "P1",
            }
        )
        self.assertEqual(questions.chooz_differences(pairs).difference.tolist(), [4.0, 4.0])
        self.assertTrue(questions.chooz_differences(pairs.iloc[:0]).empty)

    def test_daily_matching_accepts_boolean_and_text_flags(self):
        data = pd.DataFrame(
            dict(
                country=["X", "Y"],
                source="sample",
                station_id_source="01",
                variable="discharge",
                aggregation="mean",
                time_step="daily",
                unit="m3/s",
                period="P1",
                in_study_period=[True, "True"],
                observation_date="2021-07-01",
                value=[8.0, 5.0],
                quality_flag="valid",
            )
        )
        daily = matching.compare_daily(data, "X|sample|01", "Y|sample|01")
        self.assertEqual(daily.difference.tolist(), [3.0])
