import json
import warnings
from fractions import Fraction
from pathlib import Path

import astropy.time
import astropy.units
import numpy as np
import numpy.testing as npt
import pyarrow as pa
import pyarrow.compute as pc
import pytest
import quivr as qv

from ..time import Timestamp


class Wrapper(qv.Table):
    id = qv.LargeStringColumn()
    times = Timestamp.as_column(nullable=True)


def test_timestamp_cache_digest_is_order_sensitive():
    t1 = Timestamp.from_mjd(
        np.array([60000.0, 60000.25, 60000.5, 60000.75]), scale="tdb"
    )
    t2 = Timestamp.from_mjd(
        np.array([60000.0, 60000.5, 60000.25, 60000.75]), scale="tdb"
    )

    # These collide under the coarse (n, first, last, sum_mod) signature.
    assert t1.signature(scale="tdb") == t2.signature(scale="tdb")
    assert t1.cache_digest(scale="tdb") != t2.cache_digest(scale="tdb")


def test_timestamp_cache_digest_is_stable_for_identical_inputs():
    t = Timestamp.from_mjd(np.array([59000.1, 59000.2, 59000.3]), scale="utc")
    t_copy = Timestamp.from_mjd(np.array([59000.1, 59000.2, 59000.3]), scale="utc")
    assert t.cache_digest(scale="tdb") == t_copy.cache_digest(scale="tdb")


def test_timestamp_cache_digest_detects_1ns_differences():
    # Keep coarse signature fields identical while changing two rows by +/- 1 ns.
    t1 = Timestamp.from_kwargs(
        days=[60000, 60000, 60000, 60000],
        nanos=[0, 100, 200, 300],
        scale="tdb",
    )
    t2 = Timestamp.from_kwargs(
        days=[60000, 60000, 60000, 60000],
        nanos=[0, 101, 199, 300],
        scale="tdb",
    )

    assert t1.signature(scale="tdb") == t2.signature(scale="tdb")
    assert t1.cache_digest(scale="tdb") != t2.cache_digest(scale="tdb")


class TestTimeUnits:

    ts = Timestamp.from_kwargs(
        days=[0, 10000, 20000],
        nanos=[0, 1_000_000_000, 2_000_000_000],
    )

    empty = Timestamp.empty()

    with_nulls = qv.concatenate(
        [
            Wrapper.from_kwargs(times=ts, id=["a", "b", "c"]),
            Wrapper.from_kwargs(times=None, id=["d", "e", "f"]),
        ]
    ).times

    def test_micros(self):
        have = self.ts.micros()
        assert have.to_pylist() == [0, 1_000_000, 2_000_000]

        have = self.empty.micros()
        assert len(have) == 0

        have = self.with_nulls.micros()
        assert have.to_pylist() == [0, 1_000_000, 2_000_000, None, None, None]

    def test_millis(self):
        have = self.ts.millis()
        assert have.to_pylist() == [0, 1000, 2000]

        have = self.empty.millis()
        assert len(have) == 0

        have = self.with_nulls.millis()
        assert have.to_pylist() == [0, 1000, 2000, None, None, None]

    def test_seconds(self):
        have = self.ts.seconds()
        assert have.to_pylist() == [0, 1, 2]

        have = self.empty.seconds()
        assert len(have) == 0

        have = self.with_nulls.seconds()
        assert have.to_pylist() == [0, 1, 2, None, None, None]


class TestMJDConversions:
    ts = Timestamp.from_kwargs(
        days=[0, 10000, 20000],
        nanos=[0, 43200_000_000_000, 86400_000_000_000 - 1],
    )

    empty = Timestamp.empty()

    with_nulls = qv.concatenate(
        [
            Wrapper.from_kwargs(times=ts, id=["a", "b", "c"]),
            Wrapper.from_kwargs(times=None, id=["d", "e", "f"]),
        ]
    ).times

    def test_mjd(self):
        have = self.ts.mjd()
        assert have.to_pylist() == [0, 10000.5, 20000.999999999999]

    def test_empty(self):
        have = self.empty.mjd()
        assert len(have) == 0

    def test_with_nulls(self):
        have = self.with_nulls.mjd()
        assert have.to_pylist() == [0, 10000.5, 20000.999999999999, None, None, None]

    def test_from_list_ints(self):
        data = [0, 10000, 20000]
        have = Timestamp.from_mjd(data)
        assert have.days.to_pylist() == [0, 10000, 20000]
        assert have.nanos.to_pylist() == [0, 0, 0]

    def test_from_list_floats(self):
        data = [0.0, 10000.5, 20000.75]
        have = Timestamp.from_mjd(data)
        assert have.days.to_pylist() == [0, 10000, 20000]
        assert have.nanos.to_pylist() == [0, 43200_000_000_000, 64800_000_000_000]

    def test_from_numpy_ints(self):
        data = np.array([0, 10000, 20000], dtype=np.int64)
        have = Timestamp.from_mjd(data)
        assert have.days.to_pylist() == [0, 10000, 20000]
        assert have.nanos.to_pylist() == [0, 0, 0]

    def test_from_numpy_floats(self):
        data = np.array([0.0, 10000.5, 20000.75], dtype=np.float64)
        have = Timestamp.from_mjd(data)
        assert have.days.to_pylist() == [0, 10000, 20000]
        assert have.nanos.to_pylist() == [0, 43200_000_000_000, 64800_000_000_000]

    def test_from_pyarrow_ints(self):
        data = pa.array([0, 10000, 20000], type=pa.int64())
        have = Timestamp.from_mjd(data)
        assert have.days.to_pylist() == [0, 10000, 20000]
        assert have.nanos.to_pylist() == [0, 0, 0]

    def test_from_pyarrow_floats(self):
        data = pa.array([0.0, 10000.5, 20000.75], type=pa.float64())
        have = Timestamp.from_mjd(data)
        assert have.days.to_pylist() == [0, 10000, 20000]
        assert have.nanos.to_pylist() == [0, 43200_000_000_000, 64800_000_000_000]

    def test_from_pyarrow_table_float(self):
        """
        This test case exercises chunked arrays, which have slightly different behavior
        """
        data = pa.table({"mjd": [0.0, 10000.5, 20000.75]})
        have = Timestamp.from_mjd(data["mjd"])
        assert have.days.to_pylist() == [0, 10000, 20000]
        assert have.nanos.to_pylist() == [0, 43200_000_000_000, 64800_000_000_000]


class TestETConversions:
    @staticmethod
    def _rational_et(days: int, nanos: int) -> float:
        total_nanos = (days - 51_544) * 86_400_000_000_000 + nanos - 43_200_000_000_000
        return float(Fraction(total_nanos, 1_000_000_000))

    def test_j2000_epoch_and_day_offsets(self):
        have = Timestamp.from_et([0.0, 86_400.0, -86_400.0])
        assert have.scale == "tdb"
        assert have.days.to_pylist() == [51_544, 51_545, 51_543]
        assert have.nanos.to_pylist() == [
            43_200_000_000_000,
            43_200_000_000_000,
            43_200_000_000_000,
        ]

    def test_fractional_et_preserves_split_date_precision(self):
        # Frozen split-date values derived directly from the SPICE definition:
        # J2000 TDB plus ET seconds, rounded to the nearest nanosecond.
        et = np.array(
            [
                -43_200.000_000_001,
                -43_199.999_999_999,
                43_199.999_999_999,
                43_200.000_000_001,
                782_395_269.182_404_9,
                782_568_069.182_404_9,
            ]
        )
        have = Timestamp.from_et(et)
        assert have.days.to_pylist() == [51_543, 51_544, 51_544, 51_545, 60_600, 60_602]
        assert have.nanos.to_pylist() == [
            86_399_999_999_999,
            1,
            86_399_999_999_999,
            1,
            69_182_404_876,
            69_182_404_876,
        ]

    def test_et_uses_split_epoch_rational_oracle(self):
        days = np.array(
            [
                np.iinfo(np.int64).min,
                51_543,
                51_544,
                51_544,
                51_544,
                51_545,
                60_600,
                np.iinfo(np.int64).max,
            ],
            dtype=np.int64,
        )
        nanos = np.array(
            [
                0,
                86_399_999_999_999,
                0,
                43_199_999_999_999,
                43_200_000_000_000,
                0,
                69_182_404_876,
                86_399_999_999_999,
            ],
            dtype=np.int64,
        )
        times = Timestamp.from_kwargs(days=days, nanos=nanos, scale="tdb")
        expected = np.array(
            [self._rational_et(int(day), int(nano)) for day, nano in zip(days, nanos)]
        )
        npt.assert_array_equal(times.et().to_numpy(zero_copy_only=False), expected)

    def test_et_round_trip_is_exact_for_representable_contemporary_inputs(self):
        et = np.array(
            [
                -100_000_000.0,
                -86_400.25,
                -0.5,
                0.0,
                0.5,
                86_400.25,
                782_395_269.182_404_9,
                782_568_069.182_404_9,
            ]
        )
        npt.assert_array_equal(
            Timestamp.from_et(et).et().to_numpy(zero_copy_only=False), et
        )

    def test_et_preserves_dense_chunked_nullable_all_null_and_empty(self):
        chunked = pa.chunked_array(
            [[782_395_269.182_404_9, None], [-1e-9, 0.0]], type=pa.float64()
        )
        times = Timestamp.from_et(chunked)
        assert times.et().to_pylist() == [782_395_269.182_404_9, None, -1e-9, 0.0]

        all_null = Timestamp.from_et(pa.array([None, None], type=pa.float64()))
        assert all_null.et().to_pylist() == [None, None]
        assert Timestamp.from_et([]).et().to_pylist() == []

    @pytest.mark.parametrize("scale", ["tdb", "utc", "tai", "tt"])
    def test_et_round_trip_preserves_supported_physical_scale_routes(self, scale):
        et = np.array([782_395_269.182_404_9, 782_438_469.182_404_9])
        times = Timestamp.from_et(et, scale=scale)
        assert times.scale == scale
        npt.assert_array_equal(times.et().to_numpy(zero_copy_only=False), et)

    @pytest.mark.parametrize("scale", ["tdb", "utc", "tai", "tt"])
    def test_nullable_et_preserves_supported_physical_scale_routes(self, scale):
        et = pa.array([782_395_269.182_404_9, None, 782_438_469.182_404_9])
        times = Timestamp.from_et(et, scale=scale)
        assert times.scale == scale
        assert times.et().to_pylist() == [
            782_395_269.182_404_9,
            None,
            782_438_469.182_404_9,
        ]

    def test_et_post_python_rescale_uses_split_tdb_epoch(self):
        ut1 = Timestamp.from_kwargs(days=[60_600], nanos=[0], scale="ut1")
        tdb = ut1.rescale("tdb")
        expected = np.array(
            [self._rational_et(tdb.days[0].as_py(), tdb.nanos[0].as_py())]
        )
        npt.assert_array_equal(ut1.et().to_numpy(zero_copy_only=False), expected)

    def test_from_et_nanosecond_storage_can_conflate_adjacent_floats(self):
        adjacent = np.array([1_000_000.0, np.nextafter(1_000_000.0, np.inf)])
        assert adjacent[0] != adjacent[1]
        for scale in ("tdb", "utc", "tai", "tt"):
            times = Timestamp.from_et(adjacent, scale=scale)
            assert times.days[0].as_py() == times.days[1].as_py()
            assert times.nanos[0].as_py() == times.nanos[1].as_py()
            npt.assert_array_equal(
                times.et().to_numpy(zero_copy_only=False),
                np.array([1_000_000.0, 1_000_000.0]),
            )

    def test_requested_utc_scale_rescales_from_tdb(self):
        have = Timestamp.from_et([782_395_269.182_404_9], scale="utc")
        assert have.scale == "utc"
        # Independent Astropy two-part-JD reference used by the telescope
        # coverage qualification. The established Core TDB-model residual is
        # about 13 microseconds at this epoch, so bound it to 50 microseconds.
        expected_mjd_utc = 60_600.000_000_000_175
        assert abs(have.mjd()[0].as_py() - expected_mjd_utc) * 86_400 < 50e-6
        npt.assert_allclose(
            have.et().to_numpy(zero_copy_only=False),
            np.array([782_395_269.182_404_9]),
            rtol=0,
            atol=1e-6,
        )

    def test_empty_and_null_inputs(self):
        empty = Timestamp.from_et([])
        assert len(empty) == 0
        assert empty.scale == "tdb"

        with_null = Timestamp.from_et(
            pa.chunked_array([[0.0, None], [86_400.0]], type=pa.float64())
        )
        assert with_null.days.to_pylist() == [51_544, None, 51_545]
        assert with_null.nanos.to_pylist() == [
            43_200_000_000_000,
            None,
            43_200_000_000_000,
        ]

        with_null_utc = Timestamp.from_et(pa.array([0.0, None]), scale="utc")
        assert with_null_utc.scale == "utc"
        assert with_null_utc.days[0].as_py() is not None
        assert with_null_utc.days[1].as_py() is None
        assert with_null_utc.nanos[1].as_py() is None

    @pytest.mark.parametrize(
        ("arrow_type", "values", "expected_nanos"),
        [
            (
                pa.float32(),
                [[0.5, None], [12_345.25, -43_200.5]],
                [43_200_500_000_000, None, 55_545_250_000_000, 86_399_500_000_000],
            ),
            (
                pa.int64(),
                [[1, None], [12_345, -43_201]],
                [43_201_000_000_000, None, 55_545_000_000_000, 86_399_000_000_000],
            ),
        ],
        ids=["float32", "int64"],
    )
    def test_chunked_numeric_inputs_are_cast_consistently(
        self, arrow_type, values, expected_nanos
    ):
        have = Timestamp.from_et(pa.chunked_array(values, type=arrow_type))
        assert have.days.to_pylist() == [51_544, None, 51_544, 51_543]
        assert have.nanos.to_pylist() == expected_nanos

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_rejects_non_finite_et(self, value):
        with pytest.raises(ValueError, match="ET seconds must be finite"):
            Timestamp.from_et([value])

    @pytest.mark.parametrize("value", [float(2**63), -float(2**63) - 2048.0])
    def test_rejects_out_of_range_et(self, value):
        with pytest.raises(ValueError, match="outside the supported range"):
            Timestamp.from_et([value])

    def test_rejects_unknown_output_scale(self):
        with pytest.raises(ValueError, match="Rescale from tdb to unknown"):
            Timestamp.from_et([0.0], scale="unknown")


class TestAstropyTime:
    ts = Timestamp.from_kwargs(
        days=[0, 50000, 60000],
        nanos=[0, 43200_000_000_000, 86400_000_000_000 - 1],
    )

    empty = Timestamp.empty()

    def test_to_astropy(self):
        have = self.ts.to_astropy()
        want = astropy.time.Time(
            [
                "1858-11-17T00:00:00.000000000",
                "1995-10-10T12:00:00.000000000",
                "2023-02-25T23:59:59.999999999",
            ],
            scale="tai",
        )

        npt.assert_allclose(have.mjd, want.mjd)

    def test_from_astropy(self):
        at = astropy.time.Time(
            [
                "1858-11-17T00:00:00.000000000",
                "1995-10-10T12:00:00.000000000",
                "2023-02-25T23:59:59.999999999",
            ],
            scale="tai",
        )
        have = Timestamp.from_astropy(at)
        assert have == self.ts

    def test_to_astropy_singleton(self):
        have = self.ts[0].to_astropy()
        want = astropy.time.Time("1858-11-17T00:00:00.000000000", scale="tai")
        assert have.mjd == want.mjd

    def test_from_astropy_scalar(self):
        at = astropy.time.Time("1858-11-17T00:00:00.000000000", scale="tai")
        have = Timestamp.from_astropy(at)
        assert have == self.ts[0]

    def test_empty(self):
        have = self.empty.to_astropy()
        assert len(have) == 0

    def test_roundtrip_scalar_zero(self):
        zero_astropy_time = astropy.time.Time(0, val2=0, format="mjd")

        from_at = Timestamp.from_astropy(zero_astropy_time)
        assert from_at.days[0].as_py() == 0
        assert from_at.nanos[0].as_py() == 0

        roundtrip = from_at.to_astropy()
        assert zero_astropy_time == roundtrip

    def test_roundtrip_second_precision(self):
        t1 = astropy.time.Time("2020-01-01T00:00:00.000000000", scale="tai")
        t2 = t1 + 1 * astropy.units.second

        have1 = Timestamp.from_astropy(t1)
        have2 = have1.add_seconds(1)

        assert have2.to_astropy() == t2

    def test_to_iso8601(self):
        """Test that the to_iso8601 method correctly converts times to ISO 8601 format"""
        have = self.ts.to_iso8601()
        want = pa.array(
            [
                "1858-11-17T00:00:00.000",
                "1995-10-10T12:00:00.000",
                "2023-02-26T00:00:00.000",  # We lose precision with astropy
            ]
        )
        assert pc.all(pc.equal(have, want)).as_py()

        # Test empty case
        have = self.empty.to_iso8601()
        assert len(have) == 0

    @pytest.mark.parametrize("scale", ["tai", "tt", "utc", "tdb"])
    def test_iso8601_rust_parity(self, scale):
        values = [
            "1858-11-17T00:00:00.000000000",
            "1995-10-10T12:34:56.123456789",
            (
                "2016-12-31T23:59:60.000000000"
                if scale == "utc"
                else "2017-01-01T00:00:00.000000000"
            ),
            "2023-02-25T23:59:59.999999999",
        ]
        have = Timestamp.from_iso8601(values, scale=scale)
        want = Timestamp.from_astropy(
            astropy.time.Time(values, format="isot", scale=scale)
        )
        assert have == want
        assert have.to_iso8601().to_pylist() == want.to_astropy().isot.tolist()

    def test_iso8601_scalar_and_z_suffix(self):
        have = Timestamp.from_iso8601("2022-01-01T00:00:00Z", scale="utc")
        assert len(have) == 1
        assert have.to_iso8601().to_pylist() == ["2022-01-01T00:00:00.000"]

    def test_iso8601_native_timing(self):
        from adam_core import _rust_native as _rn

        values = ["2022-01-01T00:00:00.000", "2022-06-01T12:34:56.789"]
        times = Timestamp.from_iso8601(values, scale="utc")
        samples = _rn.benchmark_timestamp_iso_numpy(
            times.days.to_numpy(zero_copy_only=False),
            times.nanos.to_numpy(zero_copy_only=False),
            "utc",
            values,
            1,
            2,
            1,
        )
        assert len(samples) == 2
        assert all(sample[0] >= 0.0 for sample in samples)


class TestTimeMath:

    t1 = Timestamp.from_kwargs(
        days=[0, 50000, 60000],
        nanos=[0, 43200_000_000_000, 86400_000_000_000 - 1],
    )

    def test_add_nanos_out_of_range(self):
        MIN_VAL = -86400_000_000_000
        MAX_VAL = 86400_000_000_000 - 1
        # Scalars:
        with pytest.raises(ValueError):
            self.t1.add_nanos(MIN_VAL - 1)
        with pytest.raises(ValueError):
            self.t1.add_nanos(MAX_VAL + 1)

        # Arrays:
        with pytest.raises(ValueError):
            self.t1.add_nanos([MIN_VAL - 1, 0, 0])
        with pytest.raises(ValueError):
            self.t1.add_nanos([0, MAX_VAL + 1, 0])
        with pytest.raises(ValueError):
            self.t1.add_nanos([0, 0, MIN_VAL - 1])
        with pytest.raises(ValueError):
            self.t1.add_nanos([0, 0, MAX_VAL + 1])

    def test_add_seconds_out_of_range(self):
        MIN_VAL = -86400
        MAX_VAL = 86400 - 1
        # Scalars:
        with pytest.raises(ValueError):
            self.t1.add_seconds(MIN_VAL - 1)
        with pytest.raises(ValueError):
            self.t1.add_seconds(MAX_VAL + 1)

        # Arrays:
        with pytest.raises(ValueError):
            self.t1.add_seconds([MIN_VAL - 1, 0, 0])
        with pytest.raises(ValueError):
            self.t1.add_seconds([0, MAX_VAL + 1, 0])

    def test_add_millis_out_of_range(self):
        MIN_VAL = -86400_000
        MAX_VAL = 86400_000 - 1
        # Scalars:
        with pytest.raises(ValueError):
            self.t1.add_millis(MIN_VAL - 1)
        with pytest.raises(ValueError):
            self.t1.add_millis(MAX_VAL + 1)

        # Arrays:
        with pytest.raises(ValueError):
            self.t1.add_millis([MIN_VAL - 1, 0, 0])
        with pytest.raises(ValueError):
            self.t1.add_millis([0, MAX_VAL + 1, 0])

    def test_add_micros_out_of_range(self):
        MIN_VAL = -86400_000_000
        MAX_VAL = 86400_000_000 - 1
        # Scalars:
        with pytest.raises(ValueError):
            self.t1.add_micros(MIN_VAL - 1)
        with pytest.raises(ValueError):
            self.t1.add_micros(MAX_VAL + 1)

        # Arrays:
        with pytest.raises(ValueError):
            self.t1.add_micros([MIN_VAL - 1, 0, 0])
        with pytest.raises(ValueError):
            self.t1.add_micros([0, MAX_VAL + 1, 0])

    def test_add_nanos_scalar(self):
        have = self.t1.add_nanos(1)
        assert have.days.to_pylist() == [0, 50000, 60001]
        assert have.nanos.to_pylist() == [1, 43200_000_000_001, 0]

        have = self.t1.add_nanos(-1)
        assert have.days.to_pylist() == [-1, 50000, 60000]
        assert have.nanos.to_pylist() == [
            86400_000_000_000 - 1,
            43200_000_000_000 - 1,
            86400_000_000_000 - 2,
        ]

        have = self.t1.add_nanos(43200_000_000_000)
        assert have.days.to_pylist() == [0, 50001, 60001]
        assert have.nanos.to_pylist() == [43200_000_000_000, 0, 43200_000_000_000 - 1]

    def test_add_nanos_array(self):
        have = self.t1.add_nanos([1, 2, 3])
        assert have.days.to_pylist() == [0, 50000, 60001]
        assert have.nanos.to_pylist() == [1, 43200_000_000_002, 2]

        have = self.t1.add_nanos([-1, -2, -3])
        assert have.days.to_pylist() == [-1, 50000, 60000]
        assert have.nanos.to_pylist() == [
            86400_000_000_000 - 1,
            43200_000_000_000 - 2,
            86400_000_000_000 - 4,
        ]

    def test_add_seconds(self):
        have = self.t1.add_seconds(1)
        assert have.days.to_pylist() == [0, 50000, 60001]
        assert have.nanos.to_pylist() == [
            1_000_000_000,
            43200_000_000_000 + 1_000_000_000,
            1_000_000_000 - 1,
        ]

        have = self.t1.add_seconds(-1)
        assert have.days.to_pylist() == [-1, 50000, 60000]
        assert have.nanos.to_pylist() == [
            86400_000_000_000 - 1_000_000_000,
            43200_000_000_000 - 1_000_000_000,
            86400_000_000_000 - 1_000_000_000 - 1,
        ]

        have = self.t1.add_seconds([1, 2, 3])
        assert have.days.to_pylist() == [0, 50000, 60001]
        assert have.nanos.to_pylist() == [
            1_000_000_000,
            43200_000_000_000 + 2_000_000_000,
            3_000_000_000 - 1,
        ]

    def test_add_millis(self):
        have = self.t1.add_millis(1)
        assert have.days.to_pylist() == [0, 50000, 60001]
        assert have.nanos.to_pylist() == [
            1_000_000,
            43200_000_000_000 + 1_000_000,
            1_000_000 - 1,
        ]

        have = self.t1.add_millis(-1)
        assert have.days.to_pylist() == [-1, 50000, 60000]
        assert have.nanos.to_pylist() == [
            86400_000_000_000 - 1_000_000,
            43200_000_000_000 - 1_000_000,
            86400_000_000_000 - 1_000_000 - 1,
        ]

        have = self.t1.add_millis([1, 2, 3])
        assert have.days.to_pylist() == [0, 50000, 60001]
        assert have.nanos.to_pylist() == [
            1_000_000,
            43200_000_000_000 + 2_000_000,
            3_000_000 - 1,
        ]

    def test_add_micros(self):
        have = self.t1.add_micros(1)
        assert have.days.to_pylist() == [0, 50000, 60001]
        assert have.nanos.to_pylist() == [1_000, 43200_000_000_000 + 1_000, 1_000 - 1]

        have = self.t1.add_micros(-1)
        assert have.days.to_pylist() == [-1, 50000, 60000]
        assert have.nanos.to_pylist() == [
            86400_000_000_000 - 1_000,
            43200_000_000_000 - 1_000,
            86400_000_000_000 - 1_000 - 1,
        ]

        have = self.t1.add_micros([1, 2, 3])
        assert have.days.to_pylist() == [0, 50000, 60001]
        assert have.nanos.to_pylist() == [1_000, 43200_000_000_000 + 2_000, 3_000 - 1]

    def test_add_days(self):
        have = self.t1.add_days(1)
        assert have.days.to_pylist() == [1, 50001, 60001]
        assert have.nanos.to_pylist() == self.t1.nanos.to_pylist()

        have = self.t1.add_days(-1)
        assert have.days.to_pylist() == [-1, 49999, 59999]
        assert have.nanos.to_pylist() == self.t1.nanos.to_pylist()

        have = self.t1.add_days([1, 2, 3])
        assert have.days.to_pylist() == [1, 50002, 60003]
        assert have.nanos.to_pylist() == self.t1.nanos.to_pylist()

    def test_equals_array(self):
        t1 = self.t1
        t2 = self.t1

        assert pc.all(t1.equals_array(t2)).as_py()

        t3 = t2.add_nanos(1)
        assert not pc.all(t1.equals_array(t3)).as_py()
        assert pc.all(t1.equals_array(t3, precision="us")).as_py()

        t4 = Timestamp.from_kwargs(
            days=t1.days,
            nanos=t1.nanos,
            scale="utc",
        )
        with pytest.raises(ValueError):
            t1.equals_array(t4)

    def test_equals_scalar(self):
        t1 = Timestamp.from_kwargs(
            days=[50000, 60000, 70000],
            nanos=[0, 1, 2],
        )

        have = t1.equals_scalar(days=50000, nanos=0)
        assert have.to_pylist() == [True, False, False]

    def test_equals_scalar_precision(self):
        t1 = Timestamp.from_kwargs(
            days=[0, 0, 1, 1, 2, 2],
            nanos=[
                500,
                86400_000_000_000 - 500,
                500,
                86400_000_000_000 - 500,
                500,
                86400_000_000_000 - 500,
            ],
        )
        have = t1.equals_scalar(days=1, nanos=0, precision="us")
        assert have.to_pylist() == [False, True, True, False, False, False]

    def test_difference_scalar(self):
        # Compute difference from days=1, nanos=100
        cases = [
            {
                "in_days": 0,
                "in_nanos": 0,
                "out_days": -2,
                "out_nanos": 86400_000_000_000 - 100,
            },
            {
                "in_days": 0,
                "in_nanos": 50,
                "out_days": -2,
                "out_nanos": 86400_000_000_000 - 50,
            },
            {"in_days": 0, "in_nanos": 200, "out_days": -1, "out_nanos": 100},
            {
                "in_days": 1,
                "in_nanos": 50,
                "out_days": -1,
                "out_nanos": 86400_000_000_000 - 50,
            },
            {"in_days": 1, "in_nanos": 100, "out_days": 0, "out_nanos": 0},
            {"in_days": 1, "in_nanos": 200, "out_days": 0, "out_nanos": 100},
            {
                "in_days": 2,
                "in_nanos": 50,
                "out_days": 0,
                "out_nanos": 86400_000_000_000 - 50,
            },
            {"in_days": 2, "in_nanos": 100, "out_days": 1, "out_nanos": 0},
            {"in_days": 2, "in_nanos": 200, "out_days": 1, "out_nanos": 100},
        ]

        for i, c in enumerate(cases):
            t1 = Timestamp.from_kwargs(
                days=[c["in_days"]],
                nanos=[c["in_nanos"]],
            )
            have_days, have_nanos = t1.difference_scalar(days=1, nanos=100)
            assert have_days[0].as_py() == c["out_days"], f"case {i}"
            assert have_nanos[0].as_py() == c["out_nanos"], f"case {i}"

    def test_difference(self):
        t1 = Timestamp.from_kwargs(
            days=[50000, 60000, 70000],
            nanos=[0, 1, 2],
        )
        t2 = Timestamp.from_kwargs(
            days=[50000, 60000, 70000],
            nanos=[100, 200, 300],
        )
        have_days, have_nanos = t1.difference(t2)
        assert have_days.to_pylist() == [-1, -1, -1]
        assert have_nanos.to_pylist() == [
            86400_000_000_000 - 100,
            86400_000_000_000 - 199,
            86400_000_000_000 - 298,
        ]


def test_dataframe_roundtrip():
    t1 = Timestamp.from_kwargs(
        days=[50000, 60000, 70000],
        nanos=[0, 1, 2],
        scale="tdb",
    )

    df = t1.to_dataframe()

    t2 = Timestamp.from_dataframe(df)

    assert t1 == t2
    assert t1.scale == t2.scale


def test_dataframe_roundtrip_nested():
    t1 = Timestamp.from_kwargs(
        days=[50000, 60000, 70000],
        nanos=[0, 1, 2],
        scale="tdb",
    )
    w = Wrapper.from_kwargs(
        id=["a", "b", "c"],
        times=t1,
    )

    df = w.to_dataframe()

    w2 = Wrapper.from_flat_dataframe(df)

    assert w == w2
    assert w.times.scale == w2.times.scale


class TestUnique:
    def test_empty(self):
        t = Timestamp.empty(scale="tdb")
        have = t.unique()
        assert have.scale == "tdb"
        assert len(have) == 0

        t2 = Timestamp.empty(scale="utc")
        have = t2.unique()
        assert have.scale == "utc"
        assert len(have) == 0

    def test_one(self):
        t = Timestamp.from_kwargs(days=[1], nanos=[2], scale="tdb")
        have = t.unique()
        assert have.scale == "tdb"
        assert len(have) == 1
        assert have.days.to_pylist() == [1]
        assert have.nanos.to_pylist() == [2]

    def test_multple(self):
        t = Timestamp.from_kwargs(
            days=[1, 1, 2, 2, 1, 1], nanos=[2, 3, 4, 5, 2, 3], scale="tdb"
        )
        have = t.unique()
        assert have.scale == "tdb"
        assert len(have) == 4
        pairs = zip(have.days.to_pylist(), have.nanos.to_pylist())
        assert sorted(list(pairs)) == [(1, 2), (1, 3), (2, 4), (2, 5)]


@pytest.mark.parametrize("rescale", [True, False])
def test_Timestamp_link(rescale):
    # Test that the link method works as expected
    time = Timestamp.from_kwargs(
        days=[68000, 68000, 68010, 68010, 68020, 68020],
        nanos=[1, 2, 3, 3, 4, 4],
        scale="tdb",
    )

    other = Timestamp.from_kwargs(
        days=[68000, 68000, 68010, 68020], nanos=[1, 2, 3, 4], scale="tdb"
    )
    if rescale:
        other = other.rescale("utc")

    linkage = time.link(other)
    assert len(linkage.all_unique_values) == 4

    key = (68000, 1)
    left_table, right_table = linkage.select(key)
    assert len(left_table) == 1
    assert len(right_table) == 1
    assert left_table.days.to_pylist() == [68000]
    assert left_table.nanos.to_pylist() == [1]
    assert right_table.days.to_pylist() == [68000]
    assert right_table.nanos.to_pylist() == [1]

    key = (68000, 2)
    left_table, right_table = linkage.select(key)
    assert len(left_table) == 1
    assert len(right_table) == 1
    assert left_table.days.to_pylist() == [68000]
    assert left_table.nanos.to_pylist() == [2]
    assert right_table.days.to_pylist() == [68000]
    assert right_table.nanos.to_pylist() == [2]

    key = (68010, 3)
    left_table, right_table = linkage.select(key)
    assert len(left_table) == 2
    assert len(right_table) == 1
    assert left_table.days.to_pylist() == [68010, 68010]
    assert left_table.nanos.to_pylist() == [3, 3]
    assert right_table.days.to_pylist() == [68010]
    assert right_table.nanos.to_pylist() == [3]

    key = (68020, 4)
    left_table, right_table = linkage.select(key)
    assert len(left_table) == 2
    assert len(right_table) == 1
    assert left_table.days.to_pylist() == [68020, 68020]
    assert left_table.nanos.to_pylist() == [4, 4]
    assert right_table.days.to_pylist() == [68020]
    assert right_table.nanos.to_pylist() == [4]


def test_Timestamp_link_precision():
    # Test that the link method works as expected with user defined precisions
    time = Timestamp.from_kwargs(
        days=[1, 1, 1, 1, 1, 1, 1, 1],
        nanos=[9, 99, 999, 9_999, 99_999, 999_999, 9_999_999, 99_999_999],
        scale="tdb",
    )

    # 1 nano per nano :)
    time_ns = Timestamp.from_kwargs(
        days=[1, 1, 1, 1, 1, 1, 1, 1],
        nanos=[9, 99, 999, 9_999, 99_999, 999_999, 9_999_999, 99_999_999],
        scale="tdb",
    )
    linkage = time.link(time_ns, precision="ns")
    assert len(linkage.all_unique_values) == 8

    # 1_000 nanos per micro
    time_micros = Timestamp.from_kwargs(
        days=[1, 1, 1, 1, 1, 1, 1, 1],
        nanos=[0, 0, 0, 9_999, 99_999, 999_999, 9_999_999, 99_999_999],
        scale="tdb",
    )
    linkage = time.link(time_micros, precision="us")
    assert len(linkage.all_unique_values) == 6

    # 1_000_000 nanos per milli
    time_millis = Timestamp.from_kwargs(
        days=[1, 1, 1, 1, 1, 1, 1, 1],
        nanos=[0, 0, 0, 0, 0, 0, 9_999_999, 99_999_999],
        scale="tdb",
    )
    linkage = time.link(time_millis, precision="ms")
    assert len(linkage.all_unique_values) == 3

    # 1_000_000_000 nanos per second
    time_s = Timestamp.from_kwargs(
        days=[1, 1, 1, 1, 1, 1, 1, 1],
        nanos=[
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
        scale="tdb",
    )
    linkage = time.link(time_s, precision="s")
    assert len(linkage.all_unique_values) == 1


def test_Timestamp_max():
    # Test that the max method correctly returns
    # the maximum time
    times = Timestamp.from_kwargs(
        days=[5, 1, 3, 2, 4, 1, 2, 3, 4, 5],
        nanos=[2, 2, 2, 2, 2, 1, 1, 1, 1, 1],
    )
    times = qv.concatenate([times for _ in range(10)])

    max_time = times.max()
    assert len(max_time) == 1
    assert max_time.scale == times.scale
    assert max_time.days.to_pylist() == [5]
    assert max_time.nanos.to_pylist() == [2]


def test_Timestamp_min():
    # Test that the min method correctly returns
    # the minimum time
    times = Timestamp.from_kwargs(
        days=[5, 1, 3, 2, 4, 1, 2, 3, 4, 5],
        nanos=[2, 2, 2, 2, 2, 1, 1, 1, 1, 1],
    )
    times = qv.concatenate([times for _ in range(10)])

    min_time = times.min()
    assert len(min_time) == 1
    assert min_time.scale == times.scale
    assert min_time.days.to_pylist() == [1]
    assert min_time.nanos.to_pylist() == [1]


def test_Timestamp_rescale_roundtrip():
    # Bug fix test for cases where floating point arithmetic
    # causes nanos to be 86400e9 instead of 0
    t = Timestamp.from_kwargs(days=[59005, 40005, 40000], nanos=[0, 0, 0], scale="tdb")
    t2 = t.rescale("utc").rescale("tdb")
    assert t2.scale == "tdb"
    assert t2.days.to_pylist() == [59005, 40005, 40000]
    assert t2.nanos.to_pylist() == [0, 0, 0]

    # Previous bugged output values
    assert t2.days.to_pylist() != [59004, 40004, 39999]
    assert t2.nanos.to_pylist() != [86400 * 1e9, 86400 * 1e9, 86400 * 1e9]


def test_time_scale_fixture_matches_current_timestamp_contract():
    fixture_path = (
        Path(__file__).resolve().parents[4]
        / "migration"
        / "artifacts"
        / "time_scale_rescale_fixture_2026-05-15.json"
    )
    fixture = json.loads(fixture_path.read_text())

    for case_group in ["cases", "rescale_correctness_cases"]:
        for case in fixture[case_group]:
            if "ut1" in (case["from_scale"], case["to_scale"]):
                # UT1 values depend on the installed astropy-iers-data
                # version (measured/extrapolated UT1-UTC, updated weekly), so
                # frozen fixture rows are not stable across environments.
                # UT1 correctness is covered (with tolerance) by
                # test_Timestamp_rescale_correctness; the Rust path stays
                # fail-loud for UT1 (no Rust consumer yet).
                continue
            original = Timestamp.from_kwargs(
                days=case["input"]["days"],
                nanos=case["input"]["nanos"],
                scale=case["from_scale"],
            )
            rescaled = original.rescale(case["to_scale"])
            assert rescaled.days.to_pylist() == case["output"]["days"]
            assert rescaled.nanos.to_pylist() == case["output"]["nanos"]
            assert rescaled.scale == case["to_scale"]

    tdb_case = fixture["tdb_et_cases"]
    tdb = Timestamp.from_kwargs(
        days=tdb_case["tdb"]["days"],
        nanos=tdb_case["tdb"]["nanos"],
        scale="tdb",
    )
    # `et_seconds` freezes the former absolute-float-MJD projection. Preserve
    # that fixture as historical evidence, but compare physical ET against an
    # independent rational oracle over the canonical split epoch instead.
    legacy_from_mjd = (np.array(tdb_case["mjd_tdb"]) - 51_544.5) * 86_400.0
    npt.assert_array_equal(legacy_from_mjd, np.array(tdb_case["et_seconds"]))
    exact_from_split = np.array(
        [
            float(
                Fraction(
                    (day - 51_544) * 86_400_000_000_000 + nanos - 43_200_000_000_000,
                    1_000_000_000,
                )
            )
            for day, nanos in zip(tdb_case["tdb"]["days"], tdb_case["tdb"]["nanos"])
        ]
    )
    npt.assert_array_equal(np.array(tdb.et().to_pylist()), exact_from_split)


def test_timestamp_arithmetic_fixture_matches_legacy_contract():
    """Bit-exact reproduction of the legacy-baseline Timestamp arithmetic
    contract (bead personal-cmy.19): add_days/add_nanos/add_fractional_days,
    difference/difference_scalar, mjd/jd projection, and the from_mjd/from_jd
    quantization round-trip, over an epoch matrix including leap-second
    adjacent days and day-boundary nanos. The fixture is generated with the
    legacy interpreter via
    migration/scripts/generate_timestamp_arithmetic_fixture.py."""
    fixture_path = (
        Path(__file__).resolve().parents[4]
        / "migration"
        / "artifacts"
        / "timestamp_arithmetic_fixture_2026-07-05.json"
    )
    fixture = json.loads(fixture_path.read_text())

    add_days_arg = pa.array(fixture["add_days_arg"], pa.int64())
    add_nanos_arg = pa.array(fixture["add_nanos_arg"], pa.int64())
    add_fractional_days_arg = pa.array(fixture["add_fractional_days_arg"], pa.float64())
    scalar_arg = fixture["difference_scalar_arg"]

    def assert_payload(timestamp, expected, label):
        assert timestamp.days.to_pylist() == expected["days"], label
        assert timestamp.nanos.to_pylist() == expected["nanos"], label

    for case in fixture["cases"]:
        scale = case["scale"]
        ops = case["ops"]
        epochs = Timestamp.from_kwargs(
            days=case["input"]["days"],
            nanos=case["input"]["nanos"],
            scale=scale,
        )

        assert_payload(epochs.add_days(add_days_arg), ops["add_days"], scale)
        assert_payload(epochs.add_nanos(add_nanos_arg), ops["add_nanos"], scale)
        assert_payload(
            epochs.add_fractional_days(add_fractional_days_arg),
            ops["add_fractional_days"],
            scale,
        )

        other = Timestamp.from_kwargs(
            days=ops["difference_other"]["days"],
            nanos=ops["difference_other"]["nanos"],
            scale=scale,
        )
        diff_days, diff_nanos = epochs.difference(other)
        assert diff_days.to_pylist() == ops["difference"]["days"], scale
        assert diff_nanos.to_pylist() == ops["difference"]["nanos"], scale

        scalar_days, scalar_nanos = epochs.difference_scalar(
            scalar_arg["days"], scalar_arg["nanos"]
        )
        assert scalar_days.to_pylist() == ops["difference_scalar"]["days"], scale
        assert scalar_nanos.to_pylist() == ops["difference_scalar"]["nanos"], scale

        mjd = epochs.mjd()
        jd = epochs.jd()
        assert mjd.to_pylist() == ops["mjd"], scale
        assert jd.to_pylist() == ops["jd"], scale
        assert_payload(
            Timestamp.from_mjd(mjd, scale=scale), ops["from_mjd_roundtrip"], scale
        )
        assert_payload(
            Timestamp.from_jd(jd, scale=scale), ops["from_jd_roundtrip"], scale
        )


# Data for testing and benchmarking rescale functions
RESCALE_DAYS = [
    -57032,
    -36525,
    -2,
    -1,
    0,
    51544,
    103088,
    164178,
    68000,
    68000,
    68010,
    68020,
]
RESCALE_NANOS = [
    50_000,
    0,
    123,
    100_000_000,
    200_000_000,
    300_000_000,
    400_000_000,
    500_000_000,
    1,
    2,
    3,
    4,
]


@pytest.mark.parametrize("scale1", ["tai", "utc", "tdb", "tt", "ut1"])
@pytest.mark.parametrize("scale2", ["tai", "utc", "tdb", "tt", "ut1"])
def test_Timestamp_rescale_correctness(scale1, scale2):
    # Checks roundtrip match for time conversion from scale1 and scale2
    # and match against astropy version of conversion.
    # Note that in most cases we expect a delta on the order of tens of
    # microseconds.

    # A lot of pretty printing
    def check_delta(one, two, msg, max_nanos_allowed):
        # difference wants nanos to be positive, while we want the small
        # abs delta, so adjust
        delta_days, delta_nanos = one.difference(two)
        overflows = pc.greater_equal(delta_nanos, 43200e9)
        underflows = pc.less(delta_nanos, -43200e9)
        mask = pa.StructArray.from_arrays(
            [overflows, underflows], names=["overflows", "underflows"]
        )
        delta_nanos = pc.case_when(
            mask,
            pc.subtract(delta_nanos, int(86400 * 1e9)),
            pc.add(delta_nanos, int(86400 * 1e9)),
            delta_nanos,
        )
        delta_days = pc.case_when(
            mask,
            pc.add(delta_days, 1),
            pc.subtract(delta_days, 1),
            delta_days,
        )
        max_nanos = pc.max(pc.abs(delta_nanos)).as_py()
        if max_nanos > 0:
            warnings.warn(
                f"Max delta in us {max_nanos / 1000.0}, tolerance {max_nanos_allowed / 1000.0}, {msg}"
            )
        if max_nanos > max_nanos_allowed:
            print(
                f"No {msg}, max delta in us {max_nanos / 1000.0}, tolerance {max_nanos_allowed / 1000.0}"
            )
            print(f"First  {one.days.to_pylist()} {one.nanos.to_pylist()}")
            print(f"Second {two.days.to_pylist()} {two.nanos.to_pylist()}")
            if pc.max(pc.abs(delta_days)).as_py() > 0:
                print(f"Day diff:   {delta_days.to_pylist()}")
            print(f"Nanos diff: {delta_nanos.to_pylist()}")
            return False
        return True

    # Tolerance for comparison to astropy. TDB in astropy is using a different, more involved
    # algorithm (location dependent), so the result can be off by tens of us.
    astropy_tolerance = 0
    if "tdb" in [scale1, scale2]:
        astropy_tolerance = 32_000

    # UT1 conversions go through astropy's float UT1-UTC offset from the
    # installed astropy-iers-data tables (measured data, updated weekly, and
    # extrapolated for far-future epochs -- ERFA's "dubious year" regime).
    # Round-trip rounding at the nanosecond level is not bit-stable across
    # IERS data versions, so allow 1 ns instead of exact equality.
    round_trip_tolerance = 0
    if "ut1" in [scale1, scale2]:
        round_trip_tolerance = 1

    original = Timestamp.from_kwargs(
        days=RESCALE_DAYS,
        nanos=RESCALE_NANOS,
        scale=scale1,
    )

    rescaled = original.rescale(scale2)
    baseline = original.rescale_astropy(scale2)
    assert rescaled.scale == scale2
    round_tripped = rescaled.rescale(scale1)
    assert check_delta(
        original,
        round_tripped,
        f"round trip match from {scale1} to {scale2}",
        round_trip_tolerance,
    )
    assert check_delta(
        rescaled, baseline, f"match going from {scale1} to {scale2}", astropy_tolerance
    )


@pytest.mark.benchmark(group="timestamp_rescale_rust")
@pytest.mark.parametrize("scale1", ["tai", "utc", "tdb", "tt"])
@pytest.mark.parametrize("scale2", ["tai", "utc", "tdb", "tt"])
def test_timestamp_rescale_benchmark(benchmark, scale1, scale2):
    # UT1 remains an explicit Astropy/IERS provider boundary and is not mixed
    # into the default-runtime Rust benchmark identity.
    original = Timestamp.from_kwargs(
        days=RESCALE_DAYS,
        nanos=RESCALE_NANOS,
        scale=scale1,
    )
    rescaled = benchmark(original.rescale, scale2)
    assert rescaled.scale == scale2
