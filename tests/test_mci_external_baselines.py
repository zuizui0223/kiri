"""Cloud product extraction units, spatial support, and provenance gates."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from scripts.mci_external_baselines import (
    CHELSA_BUCKET, CHELSA_PREFIX, PRODUCT_CHELSA, PRODUCT_EARTHENV, SourceRangeError,
    extract, make_catalog, parse_listing, range_preflight, raw_to_fraction,
    sample_station, validate_raster_metadata,
)


def product_fixture(scale=0.01):
    return {"shape": [2, 3], "transform": [1, 0, 100, 0, -1, 30],
            "expected_band_scale": scale, "raw_to_percent": 0.01}


def listing_fixture():
    nodes = []
    for year in (1995, 2005, 2015, 2018):
        for month in range(1, 13):
            key = f"{CHELSA_PREFIX}CHELSA_clt_{month:02d}_{year}_V.2.1.tif"
            nodes.append(f"<Contents><Key>{key}</Key><Size>24000</Size><ETag>abc</ETag><LastModified>2026-01-01</LastModified></Contents>")
    return ('<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            '<IsTruncated>false</IsTruncated>' + ''.join(nodes) + '</ListBucketResult>').encode()


class Response:
    def __init__(self, status=206, body=b'x' * 16384, size=24000, etag='abc'):
        self.status_code = status
        self.headers = {"Content-Range": f"bytes 0-16383/{size}", "ETag": f'"{etag}"'}
        self.raw = io.BytesIO(body)
        self.closed = False

    def close(self):
        self.closed = True


class TestExternalBaselines(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stations = self.root / 'stations.csv'
        self.stations.write_text('station_id,region,latitude,longitude,elevation_m\n06680099999,Alps,47.25,9.35,2500\n')

    def catalog(self):
        figshare = dict(id=1531955, version=1, files=[
            dict(name=f'MCD09_mean_{month:02d}.tif', id=month, size=24000,
                 download_url=f'https://ndownloader.figshare.com/files/{month}', computed_md5='abc')
            for month in range(1, 13)])
        chelsa = dict(name='bioclim_plus', doi='10.16904/envidat.332', license_id='CC0-1.0',
                      resources=[dict(url=f'https://envicloud.wsl.ch/#/?bucket={CHELSA_BUCKET}')])
        return make_catalog(self.stations, figshare, chelsa, listing_fixture())

    def test_units_are_fraction_not_percent_and_not_double_scaled(self):
        self.assertAlmostEqual(raw_to_fraction(4524, False, product_fixture(0.01)), 0.4524)
        self.assertAlmostEqual(raw_to_fraction(7719, False, product_fixture(1)), 0.7719)
        self.assertEqual(raw_to_fraction(0, False, product_fixture()), 0.0)
        self.assertEqual(raw_to_fraction(10000, False, product_fixture()), 1.0)
        self.assertIsNone(raw_to_fraction(65535, True, product_fixture()))
        for raw in (-1, 10001, 65535, np.nan, np.inf, 1.5):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                raw_to_fraction(raw, False, product_fixture())

    def test_native_cell_axis_order_nodata_and_extent(self):
        with MemoryFile() as memory:
            with memory.open(driver='GTiff', height=2, width=3, count=1, dtype='uint16',
                             crs='EPSG:4326', transform=from_origin(100, 30, 1, 1), nodata=65535) as ds:
                ds.write(np.array([[1000, 2000, 3000], [4000, 65535, 6000]], dtype='uint16'), 1)
                ds.scales = (0.01,)
                product = product_fixture()
                validate_raster_metadata(ds, product)
                actual = sample_station(ds, {'longitude': 102.9, 'latitude': 28.9}, product)
                self.assertEqual((actual['pixel_row'], actual['pixel_col']), (1, 2))
                self.assertAlmostEqual(actual['cloud_fraction'], 0.6)
                self.assertEqual((actual['pixel_center_longitude'], actual['pixel_center_latitude']), (102.5, 28.5))
                missing = sample_station(ds, {'longitude': 101.5, 'latitude': 28.5}, product)
                self.assertEqual(missing['value_status'], 'nodata')
                self.assertIsNone(missing['cloud_fraction'])
                outside = sample_station(ds, {'longitude': 103, 'latitude': 29}, product)
                self.assertEqual(outside['value_status'], 'outside_raster')
                bad = copy.deepcopy(product)
                bad['expected_band_scale'] = 1.0
                with self.assertRaisesRegex(ValueError, 'scaling'):
                    validate_raster_metadata(ds, bad)
                bad = copy.deepcopy(product)
                bad['transform'][2] = 100.5
                with self.assertRaisesRegex(ValueError, 'registration'):
                    validate_raster_metadata(ds, bad)

    def test_catalog_freezes_every_month_and_preserves_support_caveats(self):
        catalog = self.catalog()
        self.assertEqual(len(catalog['files']), 60)
        self.assertEqual(catalog['stations'][0]['station_id'], '06680099999')
        self.assertEqual(catalog['years'], [1995, 2005, 2015, 2018])
        earth = [f for f in catalog['files'] if f['product'] == PRODUCT_EARTHENV]
        self.assertEqual(len(earth), 12)
        self.assertTrue(all(f['year'] is None for f in earth))
        self.assertTrue(catalog['products'][PRODUCT_EARTHENV]['period_metadata_conflict'])
        self.assertEqual(catalog['products'][PRODUCT_EARTHENV]['diel_support'], 'daytime_satellite_overpasses')
        self.assertEqual(catalog['products'][PRODUCT_CHELSA]['diel_support'], 'all_hours_monthly_aggregate')
        self.assertGreater(catalog['products'][PRODUCT_CHELSA]['resolution_degrees'], 0.02)
        self.assertFalse(catalog['release_ready'])

    def test_incomplete_listing_and_unpublished_files_fail_closed(self):
        with self.assertRaisesRegex(ValueError, 'truncated'):
            parse_listing(listing_fixture().replace(b'<IsTruncated>false', b'<IsTruncated>true'))
        catalog = self.catalog()
        self.assertEqual(len({f['file_id'] for f in catalog['files']}), 60)

    def test_range_size_etag_and_partial_hash_gates(self):
        source = dict(url='https://example.invalid/published.tif', size_bytes=24000, etag='abc')
        response = Response()
        result = range_preflight(source, get=lambda *a, **k: response)
        self.assertEqual(result['header_bytes'], 16384)
        self.assertFalse(result['full_raster_locally_hashed'])
        self.assertTrue(response.closed)
        for response in (Response(status=200), Response(size=24001), Response(etag='different'), Response(body=b'x')):
            with self.subTest(status=response.status_code), self.assertRaises(ValueError):
                range_preflight(source, get=lambda *a, **k: response)
            self.assertTrue(response.closed)

    def test_changed_frozen_coordinates_stop_before_network(self):
        catalog = self.catalog()
        path = self.root / 'catalog.json'
        path.write_text(json.dumps(catalog))
        self.stations.write_text(self.stations.read_text().replace('47.25', '47.26'))
        with self.assertRaisesRegex(ValueError, 'has changed'):
            extract(path, self.root / 'out')

    def test_transient_503_then_success_reuses_url_and_records_both_attempts(self):
        source = dict(url='https://example.invalid/published.tif', size_bytes=24000, etag='abc')
        responses = [Response(status=503), Response()]
        calls, waits, ledger = [], [], []

        def get(url, **kwargs):
            calls.append(url)
            self.assertEqual(kwargs['headers']['Range'], 'bytes=0-16383')
            return responses[len(calls) - 1]

        result = range_preflight(source, get=get, sleep=waits.append, record_attempt=ledger.append)
        self.assertEqual(calls, [source['url'], source['url']])
        self.assertEqual(waits, [1.0])
        self.assertEqual([a['http_status'] for a in result['attempts']], [503, 206])
        self.assertEqual(result['attempts'], ledger)
        self.assertTrue(all(r.closed for r in responses))

    def test_401_and_403_are_single_requests_and_never_retried(self):
        source = dict(url='https://example.invalid/published.tif', size_bytes=24000, etag='abc')
        for status in (401, 403):
            calls, waits, ledger = [], [], []
            response = Response(status=status)

            def get(url, **kwargs):
                calls.append(url)
                return response

            with self.subTest(status=status), self.assertRaises(SourceRangeError) as caught:
                range_preflight(source, get=get, sleep=waits.append, record_attempt=ledger.append)
            self.assertEqual(len(calls), 1)
            self.assertEqual(waits, [])
            self.assertEqual(caught.exception.attempts, ledger)
            self.assertEqual(ledger[0]['http_status'], status)
            self.assertEqual(response.raw.tell(), 0)
            self.assertTrue(response.closed)

    def test_transient_retry_limit_is_three_and_retry_after_is_honored(self):
        source = dict(url='https://example.invalid/published.tif', size_bytes=24000, etag='abc')
        calls, waits, ledger = [], [], []

        def get(url, **kwargs):
            calls.append(url)
            response = Response(status=429)
            response.headers['Retry-After'] = '3'
            return response

        with self.assertRaises(SourceRangeError) as caught:
            range_preflight(source, get=get, sleep=waits.append, record_attempt=ledger.append)
        self.assertEqual(len(calls), 3)
        self.assertEqual(waits, [3.0, 3.0])
        self.assertEqual(len(caught.exception.attempts), 3)
        self.assertEqual(caught.exception.attempts, ledger)


if __name__ == '__main__':
    unittest.main()
