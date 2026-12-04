#!/usr/bin/env python3
"""Replay site-09 native preflight and reconcile its exact June 21 timing."""

import argparse
import os
from pathlib import Path
import resource
import shutil
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from inventory_earlier_validation_sources import canonical, sha
from inventory_unseen_validation_sites import RESOURCES, ROOT, digest, load, require, rooted, write
from preflight_fresh_validation_sources import ReplayResponse, checked_artifacts, evidence_hashes


REPORT = ROOT/'Docs/Reviews/ValidationSite09Stage2V37'
PROTOCOL = REPORT/'preflight_replay_protocol.json'
JUNE21 = 'S2A_MSIL1C_20180621T083651_N0206_R064_T36UXA_20180621T105649'
TIMING_ISSUE = 'ValueError: Product, tile, catalogue identity, generation or acquisition day differs'


def archived_opener(directory, requests):
    rows = iter(requests)

    def opener(request, timeout):
        receipt = next(rows, None)
        require(receipt is not None and receipt['url'] == request.full_url
                and receipt['method'] == request.get_method() and receipt.get('verified') is True,
                'Preflight replay request differs')
        actual_headers = {name.lower(): value for name, value in request.header_items()}
        require(actual_headers == {name.lower(): value for name, value in receipt['request_headers'].items()},
                'Archived request headers differ from native preflight')
        if receipt['artifact'] is None:
            raw = b''
        else:
            path = (directory/receipt['artifact']).resolve()
            require(path.is_relative_to(directory/'raw') and path.stat().st_size == receipt['bytes']
                    and digest(path) == receipt['sha256'], 'Archived provider response differs')
            raw = path.read_bytes()
        return ReplayResponse(raw, receipt)

    return opener, rows


def recover_june21(report, directory, output, feature, site, requests):
    from bbox_sentinel_preflight import PROVIDER, _plot_coverage
    from preflight_2019_validation_sources import native_timestamp
    from preflight_earlier_validation_metadata import asset_manifest, parse_listing, single
    from preflight_fresh_validation_sources import parse_metadata
    from preflight_remaining_validation_metadata import READY

    require(report['scene_id'] == JUNE21 and report['issues'] == [TIMING_ISSUE],
            'Recovery is only defined for the exact June 21 timing result')
    product = (directory/'raw/product.xml').read_bytes()
    tile = (directory/'raw/tile.xml').read_bytes()
    metadata = parse_metadata(product, tile, report, feature, [site])
    generation_text = single(ET.fromstring(product), 'GENERATION_TIME')
    generation = native_timestamp(generation_text)
    start_text = metadata['identity']['PRODUCT_START_TIME']
    start = native_timestamp(start_text)
    sensed = native_timestamp(metadata['tile_sensing_time'])
    catalogue = native_timestamp(feature['properties']['datetime'])
    require(start_text == '2018-06-21T08:36:51.024Z'
            and metadata['tile_sensing_time'] == '2018-06-21T08:36:46.458Z'
            and sensed == catalogue and (start-sensed).total_seconds() == 4.566
            and start.strftime('%Y%m%dT%H%M%S') == JUNE21.split('_')[2]
            and generation == native_timestamp(feature['properties']['s2:generation_time'])
            and generation.strftime('%Y%m%dT%H%M%S') == JUNE21.split('_')[-1]
            and start.date() == sensed.date() and start < generation
            and f'_S{sensed:%Y%m%dT%H%M%S}_N02.06' in metadata['datastrip_id']
            and not metadata['issues'], 'Archived June 21 timestamps or provenance changed')
    metadata['identity']['GENERATION_TIME'] = generation_text
    metadata['plot_coverage'] = _plot_coverage(report['plots'], feature['geometry'], metadata['crs'],
                                               metadata['grid_10m']['bounds'])
    require(all(all(row.values()) for row in metadata['plot_coverage'].values()), 'June 21 footprint differs')
    metadata['timing_reconciliation'] = {
        'original_report_sha256': digest(directory/'preflight.json'),
        'parser': 'V24 native parser for 36UXA R064 with exact STAC tile-time agreement',
        'catalogue_datetime': feature['properties']['datetime'],
        'tile_precedes_product_start_seconds': 4.566,
    }
    listed = parse_listing((directory/'raw/listing.xml').read_bytes(), report['tile_prefix'],
                           PROVIDER['listing_max_keys'])
    assets, issues = asset_manifest(report, metadata, listed, requests[1]['pin'])
    require(len(assets) == 58 and not issues, 'June 21 recovered native manifest differs')
    recovered = {**report, 'metadata': metadata, 'assets': assets, 'issues': [], 'status': READY,
                 'measured_payload_bytes': sum(asset['size'] for asset in assets)}
    output.mkdir(parents=True)
    shutil.copytree(directory/'raw', output/'raw')
    for name in ('requests.json', 'catalogue_item.json'):
        shutil.copyfile(directory/name, output/name)
    write(output/'preflight.json', recovered)
    write(output/'metadata.json', {'schema_version': 1, 'command': 'preflight', 'satellite_pixel_reads': 0,
          'source_kind': 'verified_archived_native_metadata', 'source_receipt_sha256': digest(directory/'metadata.json'),
          'artifact_sha256': evidence_hashes(output)})
    return recovered


def worker(args, output):
    from bbox_sentinel_preflight import preflight_scene
    from bbox_sentinel_transfer import checked_scene
    from download import checked_report, find_scene

    protocol = load(PROTOCOL)
    require(protocol['schema_version'] == 37 and protocol['resources'] == RESOURCES, 'Unexpected preflight replay scope')
    for role, pin in protocol['input_sha256'].items():
        require(digest(rooted(pin['path'])) == pin['sha256'], 'Pinned preflight recovery input differs: '+role)
    fixed = load(REPORT/'preflight_protocol.json')
    site = fixed['site']
    plan, plan_sha = checked_report(REPORT/'catalogue_import', 'plan', 'plan.json')
    proofs, total_bytes = [], 0
    for scene in fixed['roster']:
        day = scene['date']
        directory = (REPORT/'preflight'/day).resolve()
        meta = load(directory/'metadata.json')
        checked_artifacts(directory, meta['artifact_sha256'])
        require(meta['artifact_sha256'] == evidence_hashes(directory), 'Archives of preflight artifacts changed')
        strict, strict_sha = checked_report(directory, 'preflight', 'preflight.json')
        feature, plots = find_scene(plan, scene['item_id'])
        require(strict['raw_item_sha256'] == scene['item_sha256'] == sha(canonical(feature)),
                'Strict metadata result changed scene')
        receipts = load(directory/'requests.json')['provider']
        require(len(receipts) == 4, 'Expected the exact four native metadata receipts')
        opener, remaining = archived_opener(directory, receipts)
        with TemporaryDirectory(dir=output) as stage:
            stage = Path(stage)
            replay = preflight_scene(feature, plots, stage, opener=opener)
            replay['plan_sha256'] = plan_sha
            write(stage/'preflight.json', replay)
            require(next(remaining, None) is None and replay == strict
                    and evidence_hashes(stage) == meta['artifact_sha256'], 'Strict preflight replay differs')
        if scene['scene_id'] == JUNE21:
            effective = recover_june21(strict, directory, output/'recovered'/day, feature, site, receipts)
            approved_path = (args.output.resolve()/'recovered'/day).relative_to(ROOT)
            effective_sha = digest(output/'recovered'/day/'preflight.json')
        else:
            effective, approved_path, effective_sha = strict, directory.relative_to(ROOT), strict_sha
        checked_scene(effective)
        grid = effective['metadata']['grid_10m']
        west, south, east, north = grid['bounds']
        require(grid['xdim'] == -grid['ydim'] == 10
                and all(west <= a < c <= east and south <= b < d <= north
                        for a, b, c, d in (site['grid']['bounds'], site['qa_context_bounds']))
                and all((point-origin) % 10 == 0 for point, origin in
                        zip(site['grid']['bounds'][:2], grid['bounds'][:2])),
                'Exact grid alignment or full source margin differs')
        size = effective['measured_payload_bytes']
        total_bytes += size
        proofs.append({**scene, 'file_count': len(effective['assets']), 'listed_bytes': size,
                       'strict_preflight_status': strict['status'], 'strict_preflight_sha256': strict_sha,
                       'approved_preflight_path': str(approved_path), 'preflight_sha256': effective_sha,
                       'asset_manifest_sha256': sha(canonical({'scene_id': scene['scene_id'],
                                                              'assets': effective['assets']})),
                       'metadata_response_bytes': sum(row.get('bytes', 0) for row in receipts)})
    disk_free = shutil.disk_usage(ROOT/'Datasets/Sentinel-2').free
    reserve = 2*2**30
    budget = 2*total_bytes+128*2**20+reserve
    require(disk_free >= budget, 'Insufficient disk space for conservative acquisition staging')
    write(output/'acquisition_plan.json', {'schema_version': 37, 'site': site, 'control': fixed['control'],
          'positive_pair': fixed['positive_pair'], 'control_observations': fixed['control_observations'],
          'roster': proofs, 'listed_bytes': total_bytes, 'listed_files': sum(row['file_count'] for row in proofs),
          'disk_free_bytes': disk_free, 'disk_reserve_bytes': reserve, 'conservative_disk_budget_bytes': budget,
          'strict_metadata_requests_replayed': len(proofs)*4, 'network_requests': 0, 'satellite_pixel_reads': 0})
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write(output/'metadata.json', {'schema_version': 37, 'execution_status': 'completed',
          'protocol_sha256': digest(PROTOCOL), 'artifact_sha256': evidence_hashes(output),
          'worker_high_water_rss_mib': round(peak/(2**20 if sys.platform == 'darwin' else 1024), 2)})


def main():
    from validate_sample import THREAD_VARIABLES, run_guarded

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker-output', type=Path, help=argparse.SUPPRESS)
    parser.set_defaults(max_rss_mib=512, min_available_gib=1.5, max_seconds=300)
    args = parser.parse_args()
    for name in THREAD_VARIABLES:
        os.environ[name] = '1'
    if args.worker_output:
        os.nice(10)
        worker(args, args.worker_output)
    else:
        run_guarded(args, script_path=__file__, operation='site09-preflight-replay',
                    gdal_cache_mib=0, warp_memory_mib=0)


if __name__ == '__main__':
    main()
