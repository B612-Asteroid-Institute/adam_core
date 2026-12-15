//! Time helpers for the standalone Rust data-model prototype.
//!
//! RM-STANDALONE-004 keeps the first Rust-owned behavior intentionally narrow:
//! `TimeArray` stores canonical epoch batches, and Rust can perform the
//! already-established TDB -> ET arithmetic without crossing Python.
//! RM-STANDALONE-004A adds ERFA-backed UTC <-> TAI conversion and ports the
//! existing project-local TAI/TT and TT/TDB policies behind the same fixture.

use super::{Epoch, SchemaError, SchemaResult, TimeArray, TimeScale, NANOS_PER_DAY};

pub const SECONDS_PER_DAY: f64 = 86_400.0;
pub const J2000_TDB_MJD: f64 = 51_544.5;
pub const TAI_TT_NANOS: i64 = 32_184_000_000;

const J2000_TDB_MJD_DAY: i64 = J2000_TDB_MJD as i64;
const J2000_TDB_NANOS: i64 = NANOS_PER_DAY / 2;
const NANOS_PER_SECOND: i64 = 1_000_000_000;
const SECONDS_PER_DAY_I64: i64 = 86_400;

const MJD_TO_JD_DAY_OFFSET: f64 = 2_400_000.0;
const MJD_TO_JD_FRACTION_OFFSET: f64 = 0.5;
const NANOS_PER_DAY_F64: f64 = NANOS_PER_DAY as f64;

pub trait TimeScaleProvider {
    fn rescale(&self, times: &TimeArray, new_scale: TimeScale) -> SchemaResult<TimeArray>;
}

enum ErfaScaleConverter {
    UtcTai,
    TaiUtc,
}

impl ErfaScaleConverter {
    fn name(&self) -> &'static str {
        match self {
            Self::UtcTai => "eraUtctai",
            Self::TaiUtc => "eraTaiutc",
        }
    }

    fn convert(&self, day: f64, fraction: f64) -> SchemaResult<(f64, f64)> {
        let result = match self {
            Self::UtcTai => erfars::timescales::Utctai(day, fraction),
            Self::TaiUtc => erfars::timescales::Taiutc(day, fraction),
        };
        result
            .map(|((new_day, new_fraction), _warning)| (new_day, new_fraction))
            .map_err(|code| {
                SchemaError::InvalidRecordBatch(format!(
                    "{} failed with ERFA status {code}",
                    self.name()
                ))
            })
    }
}

impl Epoch {
    pub fn mjd(self) -> f64 {
        self.days as f64 + self.nanos as f64 / NANOS_PER_DAY_F64
    }
}

/// Convert one split TDB epoch to ET without first projecting the absolute MJD
/// into a single float. The signed remainder keeps values just before J2000
/// from being formed by cancellation between `-1.0` and nearly `+1.0` seconds.
fn tdb_epoch_et_seconds(epoch: &Epoch) -> SchemaResult<f64> {
    let delta_nanos = epoch.nanos.checked_sub(J2000_TDB_NANOS).ok_or_else(|| {
        SchemaError::InvalidRecordBatch("TDB nanosecond delta is outside the ET range".to_string())
    })?;

    // Contemporary epochs fit in an i64 nanosecond delta. Keep that common
    // path free of i128 division while retaining the full i64-day fallback.
    if let Some(total_nanos) = epoch
        .days
        .checked_sub(J2000_TDB_MJD_DAY)
        .and_then(|days| days.checked_mul(NANOS_PER_DAY))
        .and_then(|nanos| nanos.checked_add(delta_nanos))
    {
        let whole_seconds = total_nanos / NANOS_PER_SECOND;
        let signed_remainder_nanos = total_nanos % NANOS_PER_SECOND;
        return Ok(whole_seconds as f64 + signed_remainder_nanos as f64 / NANOS_PER_SECOND as f64);
    }

    let delta_days = i128::from(epoch.days)
        .checked_sub(i128::from(J2000_TDB_MJD_DAY))
        .ok_or_else(|| {
            SchemaError::InvalidRecordBatch("TDB day delta is outside the ET range".to_string())
        })?;
    let total_nanos = delta_days
        .checked_mul(i128::from(NANOS_PER_DAY))
        .and_then(|value| value.checked_add(i128::from(delta_nanos)))
        .ok_or_else(|| {
            SchemaError::InvalidRecordBatch("TDB epoch is outside the ET range".to_string())
        })?;
    let nanos_per_second = i128::from(NANOS_PER_SECOND);
    let whole_seconds = total_nanos / nanos_per_second;
    let signed_remainder_nanos = total_nanos % nanos_per_second;
    Ok(whole_seconds as f64 + signed_remainder_nanos as f64 / NANOS_PER_SECOND as f64)
}

impl TimeArray {
    pub fn mjd_values(&self) -> Vec<f64> {
        self.epochs.iter().map(|epoch| epoch.mjd()).collect()
    }

    pub fn rescale(&self, new_scale: TimeScale) -> SchemaResult<Self> {
        if self.scale == new_scale {
            return Ok(self.clone());
        }
        reject_unsupported_rescale(self.scale, new_scale)?;

        // UTC is a SOFA quasi-JD: its fractional day is stretched on a
        // leap-second day.  Route every UTC edge through ERFA's absolute
        // two-part-JD conversion instead of reducing it to a rounded offset.
        if self.scale == TimeScale::Utc {
            let tai = self.utc_to_tai_erfa()?;
            return if new_scale == TimeScale::Tai {
                Ok(tai)
            } else {
                tai.rescale(new_scale)
            };
        }
        if new_scale == TimeScale::Utc {
            let tai = if self.scale == TimeScale::Tai {
                self.clone()
            } else {
                self.rescale(TimeScale::Tai)?
            };
            return tai.tai_to_utc_erfa();
        }

        let correction = self.rescale_correction_nanos(new_scale)?;
        self.add_nanos_with_scale(new_scale, &correction)
    }

    pub fn rescale_with_provider(
        &self,
        new_scale: TimeScale,
        provider: &dyn TimeScaleProvider,
    ) -> SchemaResult<Self> {
        if self.scale == new_scale {
            return Ok(self.clone());
        }
        if requires_time_scale_provider(self.scale, new_scale) {
            return provider.rescale(self, new_scale);
        }
        self.rescale(new_scale)
    }

    pub fn utc_to_tai_erfa(&self) -> SchemaResult<Self> {
        self.erfa_absolute_rescale(TimeScale::Utc, TimeScale::Tai, ErfaScaleConverter::UtcTai)
    }

    pub fn tai_to_utc_erfa(&self) -> SchemaResult<Self> {
        self.erfa_absolute_rescale(TimeScale::Tai, TimeScale::Utc, ErfaScaleConverter::TaiUtc)
    }

    /// Apply a SOFA/ERFA two-part-JD scale conversion without first reducing
    /// it to a rounded offset. UTC is a quasi-JD whose day fraction is
    /// stretched or compressed on leap-second days; only ERFA knows that day
    /// length. Keeping the fractional component small retains nanoseconds.
    fn erfa_absolute_rescale(
        &self,
        expected_scale: TimeScale,
        new_scale: TimeScale,
        converter: ErfaScaleConverter,
    ) -> SchemaResult<Self> {
        if self.scale != expected_scale {
            return Err(SchemaError::InvalidTimeScale(format!(
                "{} to {} conversion requires {} scale; got {}",
                expected_scale.as_str().to_uppercase(),
                new_scale.as_str().to_uppercase(),
                expected_scale.as_str(),
                self.scale.as_str(),
            )));
        }
        let epochs = self
            .epochs
            .iter()
            .map(|epoch| {
                let jd_day = epoch.days as f64 + MJD_TO_JD_DAY_OFFSET;
                let jd_fraction =
                    epoch.nanos as f64 / NANOS_PER_DAY_F64 + MJD_TO_JD_FRACTION_OFFSET;
                let (new_day, new_fraction) = converter.convert(jd_day, jd_fraction)?;
                let mjd_day = new_day - MJD_TO_JD_DAY_OFFSET;
                let integral_day = mjd_day.floor();
                let fraction = (mjd_day - integral_day) + new_fraction - MJD_TO_JD_FRACTION_OFFSET;
                Ok(Epoch::new(
                    integral_day as i64,
                    (fraction * NANOS_PER_DAY_F64).round() as i64,
                ))
            })
            .collect::<SchemaResult<Vec<_>>>()?;
        Self::new(new_scale, epochs)
    }

    pub fn tdb_et_seconds(&self) -> SchemaResult<Vec<f64>> {
        if self.scale != TimeScale::Tdb {
            return Err(SchemaError::InvalidTimeScale(format!(
                "ET conversion requires tdb scale; got {}",
                self.scale.as_str()
            )));
        }
        self.epochs.iter().map(tdb_epoch_et_seconds).collect()
    }

    fn rescale_correction_nanos(&self, new_scale: TimeScale) -> SchemaResult<Vec<i64>> {
        let zeros = vec![0; self.len()];
        match self.scale {
            TimeScale::Utc => unreachable!("UTC rescaling is handled before offset conversion"),
            TimeScale::Tt => match new_scale {
                TimeScale::Tai => Ok(constant_correction(self.len(), -TAI_TT_NANOS)),
                TimeScale::Tdb => Ok(self.tt_tdb_correction(true, &zeros)),
                _ => unsupported_rescale(self.scale, new_scale),
            },
            TimeScale::Tai => match new_scale {
                TimeScale::Tt => Ok(constant_correction(self.len(), TAI_TT_NANOS)),
                TimeScale::Tdb => {
                    let tt_tdb = self
                        .tt_tdb_correction(true, &constant_correction(self.len(), TAI_TT_NANOS));
                    Ok(add_constant(&tt_tdb, TAI_TT_NANOS))
                }
                _ => unsupported_rescale(self.scale, new_scale),
            },
            TimeScale::Tdb => match new_scale {
                TimeScale::Tt => Ok(self.tt_tdb_correction(false, &zeros)),
                TimeScale::Tai => {
                    let tdb_tt = self.tt_tdb_correction(false, &zeros);
                    Ok(add_constant(&tdb_tt, -TAI_TT_NANOS))
                }
                _ => unsupported_rescale(self.scale, new_scale),
            },
            TimeScale::Ut1 | TimeScale::Gps => unsupported_rescale(self.scale, new_scale),
        }
    }

    fn tt_tdb_correction(&self, positive: bool, correction: &[i64]) -> Vec<i64> {
        self.epochs
            .iter()
            .zip(correction.iter().copied())
            .map(|(epoch, correction)| {
                let days = (epoch.days - 51_545) as f64;
                let fractions = (epoch.nanos as f64 + correction as f64) / NANOS_PER_DAY_F64 + 0.5;
                let centuries = (days + fractions) / 36_525.0;
                let anomaly = (35_999.050 * centuries + 357.528).to_radians();
                let mut delta = (anomaly + 0.0167 * anomaly.sin()).sin() * 1_658_000.0;
                if !positive {
                    delta = -delta;
                }
                delta as i64
            })
            .collect()
    }

    fn add_nanos_with_scale(&self, scale: TimeScale, correction: &[i64]) -> SchemaResult<Self> {
        if correction.len() != self.len() {
            return Err(SchemaError::LengthMismatch {
                field: "time.correction".to_string(),
                expected: self.len(),
                actual: correction.len(),
            });
        }
        Self::new(
            scale,
            self.epochs
                .iter()
                .zip(correction.iter().copied())
                .map(|(epoch, correction)| Epoch::new(epoch.days, epoch.nanos + correction))
                .collect(),
        )
    }
}

fn reject_unsupported_rescale(scale: TimeScale, new_scale: TimeScale) -> SchemaResult<()> {
    if requires_time_scale_provider(scale, new_scale) {
        return unsupported_rescale(scale, new_scale);
    }
    Ok(())
}

fn requires_time_scale_provider(scale: TimeScale, new_scale: TimeScale) -> bool {
    matches!(scale, TimeScale::Ut1 | TimeScale::Gps)
        || matches!(new_scale, TimeScale::Ut1 | TimeScale::Gps)
}

fn unsupported_rescale<T>(scale: TimeScale, new_scale: TimeScale) -> SchemaResult<T> {
    Err(SchemaError::InvalidTimeScale(format!(
        "rescale from {} to {} is not supported",
        scale.as_str(),
        new_scale.as_str()
    )))
}

fn constant_correction(len: usize, value: i64) -> Vec<i64> {
    vec![value; len]
}

fn add_constant(values: &[i64], value: i64) -> Vec<i64> {
    values.iter().map(|item| item + value).collect()
}

// --- Timestamp op surface (bead personal-cmy.25) --------------------------------
//
// Array-level ports of the legacy Python `Timestamp` arithmetic, matching the
// pyarrow semantics bit-for-bit (gated by the frozen legacy fixture from bead
// personal-cmy.19). Carry/normalization is consolidated on `Epoch::new`
// (euclidean day carry), which subsumes the legacy one-day overflow branches.

impl TimeArray {
    /// Legacy `Timestamp.add_nanos`: element-wise add with day-boundary
    /// carry. When `check_range` is set, deltas must lie in
    /// `[-86400e9, 86400e9)` and violations raise the legacy
    /// "Nanoseconds out of range" error.
    pub fn add_nanos_checked(&self, delta: &[i64], check_range: bool) -> SchemaResult<Self> {
        if delta.len() != self.len() {
            return Err(SchemaError::LengthMismatch {
                field: "time.add_nanos".to_string(),
                expected: self.len(),
                actual: delta.len(),
            });
        }
        if check_range
            && delta
                .iter()
                .any(|&value| !(-NANOS_PER_DAY..NANOS_PER_DAY).contains(&value))
        {
            return Err(SchemaError::InvalidRecordBatch(
                "Nanoseconds out of range".to_string(),
            ));
        }
        self.add_nanos_with_scale(self.scale, delta)
    }

    /// Legacy `Timestamp.add_days`: day-only add, nanos untouched.
    pub fn add_days(&self, delta: &[i64]) -> SchemaResult<Self> {
        if delta.len() != self.len() {
            return Err(SchemaError::LengthMismatch {
                field: "time.add_days".to_string(),
                expected: self.len(),
                actual: delta.len(),
            });
        }
        Self::new(
            self.scale,
            self.epochs
                .iter()
                .zip(delta.iter().copied())
                .map(|(epoch, delta)| Epoch::new(epoch.days + delta, epoch.nanos))
                .collect(),
        )
    }

    /// Legacy `Timestamp.add_fractional_days`: `floor` day part, truncating
    /// float->int cast for the nano part (pyarrow `allow_float_truncate`),
    /// then day/nano adds.
    pub fn add_fractional_days(&self, fractional_days: &[f64]) -> SchemaResult<Self> {
        if fractional_days.len() != self.len() {
            return Err(SchemaError::LengthMismatch {
                field: "time.add_fractional_days".to_string(),
                expected: self.len(),
                actual: fractional_days.len(),
            });
        }
        let mut delta_days = Vec::with_capacity(fractional_days.len());
        let mut delta_nanos = Vec::with_capacity(fractional_days.len());
        for &value in fractional_days {
            let day_part = value.floor();
            let nano_part = value - day_part;
            delta_days.push(day_part as i64);
            delta_nanos.push((nano_part * NANOS_PER_DAY_F64).trunc() as i64);
        }
        self.add_days(&delta_days)?
            .add_nanos_checked(&delta_nanos, true)
    }

    /// Legacy `Timestamp.difference` / `difference_scalar`: element-wise
    /// `self - other`, normalized so nanos land in `[0, 86400e9)` (the
    /// euclidean normalization in `Epoch::new`).
    pub fn difference(&self, other: &Self) -> SchemaResult<(Vec<i64>, Vec<i64>)> {
        if other.len() != self.len() {
            return Err(SchemaError::LengthMismatch {
                field: "time.difference".to_string(),
                expected: self.len(),
                actual: other.len(),
            });
        }
        let mut days = Vec::with_capacity(self.len());
        let mut nanos = Vec::with_capacity(self.len());
        for (a, b) in self.epochs.iter().zip(&other.epochs) {
            let normalized = Epoch::new(a.days - b.days, a.nanos - b.nanos);
            days.push(normalized.days);
            nanos.push(normalized.nanos);
        }
        Ok((days, nanos))
    }

    /// Construct TDB epochs from SPICE ephemeris time (ET), measured in
    /// seconds past J2000 (MJD 51544.5 TDB).
    pub fn from_et(et: &[f64]) -> SchemaResult<Self> {
        let epochs = et
            .iter()
            .enumerate()
            .map(|(row, &value)| {
                if !value.is_finite() {
                    return Err(SchemaError::InvalidRecordBatch(format!(
                        "ET seconds must be finite; row {row} is {value}"
                    )));
                }

                let whole_seconds = value.floor();
                // The upper comparison is exclusive because `i64::MAX as f64`
                // rounds to 2^63, one beyond the largest representable i64.
                if whole_seconds < i64::MIN as f64 || whole_seconds >= i64::MAX as f64 {
                    return Err(SchemaError::InvalidRecordBatch(format!(
                        "ET seconds are outside the supported range at row {row}: {value}"
                    )));
                }
                let whole_seconds = whole_seconds as i64;
                let fractional_nanos = ((value - whole_seconds as f64) * NANOS_PER_SECOND as f64)
                    .round_ties_even() as i64;
                let day_offset = whole_seconds.div_euclid(SECONDS_PER_DAY_I64);
                let second_of_day = whole_seconds.rem_euclid(SECONDS_PER_DAY_I64);
                let days = J2000_TDB_MJD_DAY.checked_add(day_offset).ok_or_else(|| {
                    SchemaError::InvalidRecordBatch(format!(
                        "ET seconds are outside the supported range at row {row}: {value}"
                    ))
                })?;
                Ok(Epoch::new(
                    days,
                    J2000_TDB_NANOS + second_of_day * NANOS_PER_SECOND + fractional_nanos,
                ))
            })
            .collect::<SchemaResult<Vec<_>>>()?;
        Self::new(TimeScale::Tdb, epochs)
    }

    /// Legacy `Timestamp.from_mjd`: `floor` day split and half-even rounding
    /// of the fractional part to nanoseconds (pyarrow `round` default).
    pub fn from_mjd(scale: TimeScale, mjd: &[f64]) -> SchemaResult<Self> {
        let epochs = mjd
            .iter()
            .map(|&value| {
                let day = value.floor();
                let fraction = value - day;
                Epoch::new(
                    day as i64,
                    (fraction * NANOS_PER_DAY_F64).round_ties_even() as i64,
                )
            })
            .collect();
        Self::new(scale, epochs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn i64_array(value: &Value) -> Vec<i64> {
        value
            .as_array()
            .expect("fixture field must be an array")
            .iter()
            .map(|item| item.as_i64().expect("fixture value must be i64"))
            .collect()
    }

    fn f64_array(value: &Value) -> Vec<f64> {
        value
            .as_array()
            .expect("fixture field must be an array")
            .iter()
            .map(|item| item.as_f64().expect("fixture value must be f64"))
            .collect()
    }

    fn scale(value: &Value) -> TimeScale {
        TimeScale::parse(value.as_str().expect("fixture scale must be a string")).unwrap()
    }

    fn time_array(payload: &Value, scale: TimeScale) -> TimeArray {
        TimeArray::from_parts(
            scale,
            i64_array(payload.get("days").expect("payload must contain days")),
            i64_array(payload.get("nanos").expect("payload must contain nanos")),
        )
        .unwrap()
    }

    fn fixture() -> Value {
        serde_json::from_str(include_str!(
            "../../../../migration/artifacts/time_scale_rescale_fixture_2026-05-15.json"
        ))
        .unwrap()
    }

    struct FixtureTimeScaleProvider {
        fixture: Value,
    }

    impl TimeScaleProvider for FixtureTimeScaleProvider {
        fn rescale(&self, times: &TimeArray, new_scale: TimeScale) -> SchemaResult<TimeArray> {
            let cases = self
                .fixture
                .get("rescale_correctness_cases")
                .and_then(Value::as_array)
                .expect("fixture must contain rescale correctness cases");
            for case in cases {
                let from_scale = scale(
                    case.get("from_scale")
                        .expect("case must contain from_scale"),
                );
                let to_scale = scale(case.get("to_scale").expect("case must contain to_scale"));
                if times.scale != from_scale || new_scale != to_scale {
                    continue;
                }

                let input = time_array(
                    case.get("input").expect("case must contain input"),
                    from_scale,
                );
                if input.epochs == times.epochs {
                    return Ok(time_array(
                        case.get("output").expect("case must contain output"),
                        to_scale,
                    ));
                }
            }
            unsupported_rescale(times.scale, new_scale)
        }
    }

    fn assert_time_array_eq(actual: &TimeArray, expected: &TimeArray) {
        assert_eq!(actual.scale, expected.scale);
        assert_eq!(actual.epochs, expected.epochs);
    }

    #[test]
    fn from_et_uses_j2000_tdb_epoch_and_split_precision() {
        let times = TimeArray::from_et(&[
            0.0,
            86_400.0,
            -86_400.0,
            -43_200.000_000_001,
            43_200.000_000_001,
            782_395_269.182_404_9,
        ])
        .unwrap();
        assert_eq!(times.scale, TimeScale::Tdb);
        assert_eq!(
            times.epochs,
            vec![
                Epoch::new(51_544, 43_200_000_000_000),
                Epoch::new(51_545, 43_200_000_000_000),
                Epoch::new(51_543, 43_200_000_000_000),
                Epoch::new(51_543, 86_399_999_999_999),
                Epoch::new(51_545, 1),
                Epoch::new(60_600, 69_182_404_876),
            ]
        );
    }

    #[test]
    fn from_et_rejects_non_finite_and_out_of_range_values() {
        for value in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            i64::MAX as f64,
            i64::MIN as f64 - 2048.0,
        ] {
            let error = TimeArray::from_et(&[value]).unwrap_err();
            assert!(error.to_string().contains("ET seconds"));
        }
    }

    #[test]
    fn rescale_preserves_python_fixture() {
        let fixture = fixture();
        let cases = fixture
            .get("cases")
            .and_then(Value::as_array)
            .expect("fixture must contain rescale cases");
        for case in cases {
            let from_scale = scale(
                case.get("from_scale")
                    .expect("case must contain from_scale"),
            );
            let to_scale = scale(case.get("to_scale").expect("case must contain to_scale"));
            let input = time_array(
                case.get("input").expect("case must contain input"),
                from_scale,
            );
            let expected = time_array(
                case.get("output").expect("case must contain output"),
                to_scale,
            );
            let actual = input.rescale(to_scale).unwrap();
            assert_time_array_eq(&actual, &expected);
        }
    }

    #[test]
    fn rescale_roundtrip_preserves_midnight_regression() {
        let times =
            TimeArray::from_parts(TimeScale::Tdb, vec![59_005, 40_005, 40_000], vec![0, 0, 0])
                .unwrap();
        let round_tripped = times
            .rescale(TimeScale::Utc)
            .unwrap()
            .rescale(TimeScale::Tdb)
            .unwrap();
        assert_eq!(round_tripped.scale, TimeScale::Tdb);
        assert_eq!(round_tripped.epochs, times.epochs);
        assert_ne!(
            round_tripped.epochs,
            vec![
                Epoch {
                    days: 59_004,
                    nanos: NANOS_PER_DAY,
                },
                Epoch {
                    days: 40_004,
                    nanos: NANOS_PER_DAY,
                },
                Epoch {
                    days: 39_999,
                    nanos: NANOS_PER_DAY,
                },
            ]
        );
    }

    #[test]
    fn rescale_with_provider_preserves_python_correctness_matrix() {
        let fixture = fixture();
        let provider = FixtureTimeScaleProvider {
            fixture: fixture.clone(),
        };
        let cases = fixture
            .get("rescale_correctness_cases")
            .and_then(Value::as_array)
            .expect("fixture must contain rescale correctness cases");
        for case in cases {
            let from_scale = scale(
                case.get("from_scale")
                    .expect("case must contain from_scale"),
            );
            let to_scale = scale(case.get("to_scale").expect("case must contain to_scale"));
            let input = time_array(
                case.get("input").expect("case must contain input"),
                from_scale,
            );
            let expected = time_array(
                case.get("output").expect("case must contain output"),
                to_scale,
            );
            let actual = if requires_time_scale_provider(from_scale, to_scale) {
                input.rescale_with_provider(to_scale, &provider).unwrap()
            } else {
                input.rescale(to_scale).unwrap()
            };
            assert_time_array_eq(&actual, &expected);
        }
    }

    #[test]
    fn erfa_utc_tai_helpers_preserve_fixture_rows() {
        let fixture = fixture();
        let cases = fixture
            .get("cases")
            .and_then(Value::as_array)
            .expect("fixture must contain rescale cases");
        let utc_to_tai = cases
            .iter()
            .find(|case| case["from_scale"] == "utc" && case["to_scale"] == "tai")
            .expect("fixture must contain utc->tai case");
        let tai_to_utc = cases
            .iter()
            .find(|case| case["from_scale"] == "tai" && case["to_scale"] == "utc")
            .expect("fixture must contain tai->utc case");

        let utc = time_array(&utc_to_tai["input"], TimeScale::Utc);
        let tai = time_array(&utc_to_tai["output"], TimeScale::Tai);
        assert_time_array_eq(&utc.utc_to_tai_erfa().unwrap(), &tai);

        let tai = time_array(&tai_to_utc["input"], TimeScale::Tai);
        let utc = time_array(&tai_to_utc["output"], TimeScale::Utc);
        assert_time_array_eq(&tai.tai_to_utc_erfa().unwrap(), &utc);
    }

    #[test]
    fn erfa_absolute_utc_tai_is_exact_across_2016_leap_boundary() {
        // SOFA quasi-JD encodings of 23:59:59, 23:59:60 and midnight.
        let utc = TimeArray::from_parts(
            TimeScale::Utc,
            vec![57_753, 57_753, 57_754],
            vec![86_398_000_023_148, 86_399_000_011_574, 0],
        )
        .unwrap();
        let tai = utc.rescale(TimeScale::Tai).unwrap();
        assert_eq!(
            tai.epochs,
            vec![
                Epoch::new(57_754, 35_000_000_000),
                Epoch::new(57_754, 36_000_000_000),
                Epoch::new(57_754, 37_000_000_000),
            ]
        );
        assert_eq!(tai.rescale(TimeScale::Utc).unwrap().epochs, utc.epochs);
    }

    #[test]
    fn same_physical_epochs_are_route_invariant_across_supported_scales() {
        let utc = TimeArray::from_parts(
            TimeScale::Utc,
            vec![57_753, 57_753, 57_754, 60_000],
            vec![
                86_398_000_023_148,
                86_399_000_011_574,
                0,
                45_296_789_123_456,
            ],
        )
        .unwrap();
        let tai = utc.rescale(TimeScale::Tai).unwrap();
        let tt = tai.rescale(TimeScale::Tt).unwrap();
        let tdb = tt.rescale(TimeScale::Tdb).unwrap();

        assert_eq!(utc.rescale(TimeScale::Tdb).unwrap().epochs, tdb.epochs);
        assert_eq!(tai.rescale(TimeScale::Tdb).unwrap().epochs, tdb.epochs);
        assert_eq!(tt.rescale(TimeScale::Tdb).unwrap().epochs, tdb.epochs);
        assert_eq!(tdb.rescale(TimeScale::Utc).unwrap().epochs, utc.epochs);
    }

    #[test]
    fn rescale_rejects_ut1_and_gps_without_provider() {
        let times = TimeArray::from_parts(TimeScale::Utc, vec![60_000], vec![0]).unwrap();
        assert!(times.rescale(TimeScale::Ut1).is_err());
        assert!(times.rescale(TimeScale::Gps).is_err());

        let ut1 = TimeArray::from_parts(TimeScale::Ut1, vec![60_000], vec![0]).unwrap();
        assert!(ut1.rescale(TimeScale::Utc).is_err());
    }

    #[test]
    fn tdb_et_seconds_rejects_non_tdb_scales() {
        let times = TimeArray::from_parts(TimeScale::Utc, vec![60_000], vec![0]).unwrap();
        let error = times.tdb_et_seconds().unwrap_err();
        assert!(error.to_string().contains("requires tdb scale"));
    }

    #[test]
    fn tdb_et_seconds_handles_j2000_edges_and_epoch_range() {
        let times = TimeArray::from_parts(
            TimeScale::Tdb,
            vec![51_543, 51_544, 51_544, 51_544, 51_545],
            vec![
                NANOS_PER_DAY - 1,
                0,
                J2000_TDB_NANOS - 1,
                J2000_TDB_NANOS,
                0,
            ],
        )
        .unwrap();
        assert_eq!(
            times.tdb_et_seconds().unwrap(),
            vec![-43_200.000_000_001, -43_200.0, -1.0e-9, 0.0, 43_200.0]
        );

        let range = TimeArray::from_parts(
            TimeScale::Tdb,
            vec![i64::MIN, i64::MAX],
            vec![0, NANOS_PER_DAY - 1],
        )
        .unwrap()
        .tdb_et_seconds()
        .unwrap();
        assert!(range[0].is_finite() && range[0].is_sign_negative());
        assert!(range[1].is_finite() && range[1].is_sign_positive());
    }

    #[test]
    fn tdb_et_seconds_replaces_only_legacy_mjd_projection_values() {
        let fixture = fixture();
        let tdb_cases = fixture
            .get("tdb_et_cases")
            .expect("fixture must contain tdb_et_cases");
        let tdb = tdb_cases
            .get("tdb")
            .expect("tdb_et_cases must contain tdb payload");
        let days = i64_array(tdb.get("days").expect("tdb payload must contain days"));
        let nanos = i64_array(tdb.get("nanos").expect("tdb payload must contain nanos"));
        let legacy_mjd_projection = f64_array(
            tdb_cases
                .get("et_seconds")
                .expect("tdb_et_cases must contain et_seconds"),
        );
        let exact_split_expected = vec![
            -470_663_945.815_198,
            -43_136.816_087_164,
            64.183_927_317,
            730_600_565.974_316_1,
            189_345_663.183_925_63,
            189_345_664.183_925_63,
            189_345_665.183_925_63,
            284_040_064.183_932_07,
            284_040_065.183_932_07,
            284_040_066.183_932_07,
            394_372_865.184_105_16,
            394_372_866.184_105_16,
            394_372_867.184_105_16,
            488_980_866.184_127,
            488_980_867.184_127,
            488_980_868.184_127,
            536_500_867.183_929_8,
            536_500_868.183_929_8,
            536_500_869.183_929_8,
        ];

        let times = TimeArray::from_parts(TimeScale::Tdb, days, nanos).unwrap();
        let actual = times.tdb_et_seconds().unwrap();
        assert_eq!(actual, exact_split_expected);
        assert!(actual
            .iter()
            .zip(legacy_mjd_projection)
            .any(|(split, legacy)| split.to_bits() != legacy.to_bits()));
    }
}
