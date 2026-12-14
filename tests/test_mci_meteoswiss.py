import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from scripts.mci_meteoswiss import (
    SCOPE, acquire, advertised_sha, checked_url, normalise_daily, read_csv,
)


def inventory(start='01.01.2019 00:00', end=''):
    return pd.DataFrame([dict(station_abbr='JUN', parameter_shortname='w5p002d0',
        meas_cat_nr='1', data_since=start, data_till=end, owner='MeteoSchweiz')])


def frame(tokens=('1', '', '0')):
    return pd.DataFrame(dict(station_abbr=['JUN'] * len(tokens),
        reference_timestamp=[f'{n+1:02}.01.2019 00:00' for n in range(len(tokens))],
        w5p002d0=list(tokens)))


class TestMeteoSwissFogDay(unittest.TestCase):
    def test_daily_fog_is_preserved_without_hourly_expansion_and_missing_stays_unknown(self):
        out, _ = normalise_daily(frame(), station='JUN', years=[2019],
            source_sha256='a' * 64, inventory=inventory())
        self.assertEqual(len(out), 365)
        self.assertEqual(out.source_daily_row_present.sum(), 3)
        self.assertEqual(out.fog_day.notna().sum(), 2)
        self.assertEqual(out.fog_day.iloc[0], 1)
        self.assertTrue(pd.isna(out.fog_day.iloc[1]))
        self.assertEqual(out.fog_day.iloc[2], 0)
        self.assertEqual(out.fog_status.iloc[1], 'missing_fog_field')
        self.assertEqual(out.fog_status.iloc[3], 'missing_daily_row')
        self.assertTrue(out.temporal_scope.eq(SCOPE).all())
        self.assertEqual(out.reference_timestamp_raw.iloc[0], '01.01.2019 00:00')
        self.assertNotIn('y', out)
        self.assertEqual(str(out.day_start_utc.dt.tz), 'UTC')

    def test_leap_year_and_inventory_end_are_explicit(self):
        raw = frame(('1',))
        raw.reference_timestamp = '29.02.2020 00:00'
        out, _ = normalise_daily(raw, station='JUN', years=[2020],
            source_sha256='b' * 64, inventory=inventory(end='29.02.2020 00:00'))
        self.assertEqual(len(out), 366)
        self.assertEqual(out.within_fog_inventory_period.sum(), 60)
        self.assertEqual(out.fog_day.notna().sum(), 1)
        self.assertTrue(out.loc[~out.within_fog_inventory_period].fog_day.isna().all())

    def test_station_duplicate_nonmidnight_and_nonbinary_reports_are_rejected(self):
        cases = []
        a = frame();a.loc[0, 'station_abbr'] = 'SAE';cases.append(a)
        a = frame();a.loc[1, 'reference_timestamp'] = a.loc[0, 'reference_timestamp'];cases.append(a)
        a = frame();a.loc[0, 'reference_timestamp'] = '01.01.2019 06:00';cases.append(a)
        a = frame();a.loc[0, 'w5p002d0'] = '9';cases.append(a)
        for raw in cases:
            with self.subTest(raw=raw.to_dict()), self.assertRaises(ValueError):
                normalise_daily(raw, station='JUN', years=[2019], source_sha256='a'*64, inventory=inventory())

    def test_known_value_outside_published_period_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            normalise_daily(frame(), station='JUN', years=[2019], source_sha256='a'*64,
                inventory=inventory(start='02.01.2019 00:00'))

    def test_explicit_fog_parameter_is_required_not_cloud_cover(self):
        raw=frame().rename(columns={'w5p002d0':'nto000d0'})
        with self.assertRaisesRegex(ValueError,'explicit fog-day'):
            normalise_daily(raw, station='JUN', years=[2019], source_sha256='a'*64, inventory=inventory())

    def test_encoding_and_raw_blanks_follow_publisher(self):
        payload='station;name;fog\nSAE;Säntis;\n'.encode('cp1252')
        parsed=read_csv(payload)
        self.assertEqual(parsed.name.iloc[0], 'Säntis')
        self.assertEqual(parsed.fog.iloc[0], '')

    def test_checksum_and_source_url_guards(self):
        value='a'*64
        self.assertEqual(advertised_sha({'file:checksum':'1220'+value}), value)
        for wrong in ['1221'+value, value, '1220'+'z'*64]:
            with self.assertRaises(ValueError): advertised_sha({'file:checksum':wrong})
        self.assertEqual(checked_url('https://data.geo.admin.ch/ch.meteoschweiz.ogd-obs/jun/x.csv'),
                         'https://data.geo.admin.ch/ch.meteoschweiz.ogd-obs/jun/x.csv')
        for bad in ['http://data.geo.admin.ch/ch.meteoschweiz.ogd-obs/x',
                    'https://data.geo.admin.ch.evil.example/ch.meteoschweiz.ogd-obs/x',
                    'https://data.geo.admin.ch/ch.other/x']:
            with self.assertRaises(ValueError):checked_url(bad)

    def test_offline_snapshot_is_integrity_checked(self):
        url='https://data.geo.admin.ch/ch.meteoschweiz.ogd-obs/test.csv'
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'data.csv';payload=b'test';digest=hashlib.sha256(payload).hexdigest()
            p.write_bytes(payload);p.with_suffix('.csv.metadata.json').write_text(json.dumps(dict(url=url,sha256=digest)))
            raw, record=acquire(url,p,expected_sha=digest,offline=True)
            self.assertEqual(raw,payload);self.assertTrue(record['from_cache'])
            with self.assertRaisesRegex(ValueError,'STAC'):
                acquire(url,p,expected_sha='0'*64,offline=True)
            p.write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'provenance'):acquire(url,p,offline=True)


if __name__ == '__main__':
    unittest.main()
