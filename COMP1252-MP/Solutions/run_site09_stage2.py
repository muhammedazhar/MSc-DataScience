#!/usr/bin/env python3
"""Run and replay the frozen site-09 lineage, crop QA and feature checks."""

import argparse
import os
from pathlib import Path
import resource
import sys

from inventory_earlier_validation_sources import RESOURCES, ROOT, digest, require, rooted, write
from preflight_fresh_validation_sources import checked_artifacts, evidence_hashes, load
from screen_repaired_validation import unchanged_assets


REPORT = ROOT/'Docs/Reviews/ValidationSite09Stage2V37'
PROTOCOL = REPORT/'protocol.json'
IMPLEMENTATION = 'Solutions/run_site09_stage2.py'
LIMITS = {'observation_count': 3, 'source_jp2_windows': 33, 'cloud_classifier_calls': 3,
          'feature_jp2_windows': 28}
PHASES = {
    'prepare': ('lineage', 'lineage.json'),
    'screen': ('screen', 'screen.json'),
    'verify-screen': ('screen_verification', 'verification.json'),
    'features': ('features', 'audit.json'),
    'verify-features': ('feature_verification', 'verification.json'),
}


def fixed_inputs():
    protocol = load(PROTOCOL)
    require(protocol['schema_version'] == 37 and protocol['fixed_site_id'] == 'site-09'
            and protocol['resources'] == RESOURCES and protocol['limits'] == LIMITS
            and protocol['visual_review_and_labels'] is False, 'V37 processing scope differs')
    require(IMPLEMENTATION in protocol['implementation_sha256'], 'Pin the V37 worker before use')
    for name, expected in (protocol['frozen_implementation_sha256'] | protocol['implementation_sha256']).items():
        require(digest(rooted(name)) == expected, 'Pinned V37 code differs: '+name)
    paths = {}
    for role, pin in protocol['source_files'].items():
        path = rooted(pin['path'])
        require(digest(path) == pin['sha256'], 'Pinned V37 source differs: '+role)
        paths[role] = path
    return protocol, paths


def require_phase(mode, checksum):
    folder, filename = PHASES[mode]
    directory = REPORT/folder
    metadata = load(directory/'metadata.json')
    require(metadata['schema_version'] == 37 and metadata['protocol_sha256'] == checksum
            and metadata['mode'] == mode and metadata['execution_status'] == 'completed'
            and filename in metadata['artifact_sha256']
            and metadata['artifact_sha256'] == evidence_hashes(directory), 'Completed V37 phase differs: '+mode)
    checked_artifacts(directory, metadata['artifact_sha256'])
    return load(directory/filename)


def run_phase(mode, output, bound, release, checksum):
    if mode == 'prepare':
        write(output/'lineage.json', release)
        return {}
    require(require_phase('prepare', checksum) == release, 'Published inputs differ from the frozen V37 lineage')

    from screen_site09_stage2 import _frozen_masks, load_archived_observations, screen, verify

    if mode == 'screen':
        return screen(output, bound)
    screen_path = REPORT/PHASES['screen'][0]
    require_phase('screen', checksum)
    if mode == 'verify-screen':
        return verify(output, screen_path, bound)

    from check_site09_stage2_features import audit_features, replay_features

    proof = require_phase('verify-screen', checksum)
    require(proof['verified_screen_metadata_sha256'] == digest(screen_path/'metadata.json'),
            'QA replay does not bind the current screen archive')
    report, observations = load_archived_observations(screen_path, bound)
    bound['masks'] = _frozen_masks(bound)
    if mode == 'features':
        return audit_features(output, bound, report, proof, observations)
    require_phase('features', checksum)
    return replay_features(output, REPORT/PHASES['features'][0], bound, report, proof, observations)


def worker(mode, output):
    from bind_site09_publications import read_publications
    from plan_site09_stage2 import prepare_geometry
    from run_site03_quality import prior_assets

    checksum = digest(PROTOCOL)
    protocol, paths = fixed_inputs()
    plan = load(paths['acquisition_plan'])
    site = load(paths['preflight_protocol'])['site']
    preflight = paths['verified_preflight_metadata']
    preflight_hashes = load(preflight)['artifact_sha256']
    require(preflight_hashes == evidence_hashes(preflight.parent), 'Verified native preflight archive differs')
    checked_artifacts(preflight.parent, preflight_hashes)
    old_assets = prior_assets(paths)
    scenes, receipts, publication_sha = read_publications(REPORT/'publication', plan, site)
    require(all(publication_sha[day] == protocol['source_files']['publication_'+day]['sha256']
                for day in scenes), 'Publication reports differ from the V37 protocol')
    require(not receipts.keys() & old_assets.keys(), 'V37 inputs overlap earlier protected source assets')
    geometry = prepare_geometry(protocol, paths, scenes)
    bound = {**geometry, 'scenes': scenes, 'source_asset_receipts': receipts, 'protocol_sha256': checksum}
    release = {key: bound[key] for key in ('site', 'pair', 'geometry', 'control', 'source_asset_receipts', 'protocol_sha256')}
    require(release['site'] == site and release['control'] == plan['control'], 'Published geometry differs from preflight')
    release['publication_metadata_sha256_by_date'] = publication_sha
    details = run_phase(mode, output, bound, release, checksum)
    counts = {'source_jp2_window_reads': details.get('source_jp2_window_reads', 0),
              'cloud_model_executions': details.get('cloud_model_executions', 0),
              'feature_band_window_requests': details.get('feature_band_window_requests', 0)}
    allowed = {
        'screen': {'source_jp2_window_reads': LIMITS['source_jp2_windows'],
                   'cloud_model_executions': LIMITS['cloud_classifier_calls']},
        'features': {'feature_band_window_requests': LIMITS['feature_jp2_windows']},
    }.get(mode, {})
    require(all(0 <= count <= allowed.get(name, 0) for name, count in counts.items()),
            'V37 processing exceeded its phase read or model limit')
    unchanged_assets(receipts)
    unchanged_assets(old_assets)
    require(digest(PROTOCOL) == checksum and 'torch' not in sys.modules, 'Protocol changed or forest runtime imported')
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write(output/'metadata.json', {
        'schema_version': 37, 'mode': mode, 'execution_status': details.get('execution_status', 'completed'),
        'protocol_sha256': checksum, 'artifact_sha256': evidence_hashes(output),
        'labels_approved': 0, 'forest_model_executions': 0, 'visually_reviewed': False,
        'published_source_file_stat_count': len(receipts), 'prior_source_file_stat_count': len(old_assets),
        'worker_high_water_rss_mib': round(peak/(2**20 if sys.platform == 'darwin' else 1024), 2), **counts,
    })


def main():
    from validate_sample import THREAD_VARIABLES, run_guarded

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=PHASES, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker-output', type=Path, help=argparse.SUPPRESS)
    parser.set_defaults(max_rss_mib=RESOURCES['worker_rss_mib'],
                        min_available_gib=RESOURCES['available_memory_reserve_gib'],
                        max_seconds=RESOURCES['max_seconds_per_worker'])
    args = parser.parse_args()
    for name in THREAD_VARIABLES:
        os.environ[name] = '1'
    if args.worker_output is not None:
        os.nice(RESOURCES['nice_increment'])
        worker(args.mode, args.worker_output)
    else:
        run_guarded(args, script_path=__file__, operation='site09-'+args.mode, gdal_cache_mib=32, warp_memory_mib=16)


if __name__ == '__main__':
    main()
