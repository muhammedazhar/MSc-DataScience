"""Bind site-09 Stage 2 SAFE files to the fixed acquisition and download receipts."""

from pathlib import Path
import re

from acquire_earlier_validation_sources import check_tree, safe_path
from bbox_sentinel_transfer import checked_scene, validate_metadata
from complete_validation_qa_inputs import verify_asset
from download import checked_report
from inventory_earlier_validation_sources import ROOT, canonical, digest, require, sha
from plan_site09_stage2 import CONTROL_DATE, POST_DATE, PRE_DATE, SCENE_ROLES, SITE_ID
from preflight_fresh_validation_sources import checked_artifacts, load


REPORT = Path('Docs/Reviews/ValidationSite09Stage2V37')
SENTINEL = Path('Datasets/Sentinel-2')
FILE_COUNT = 58
PAYLOAD_BYTES = {CONTROL_DATE: 634655760, PRE_DATE: 560325255, POST_DATE: 560021050}
PREFLIGHT_FILES = {'preflight.json', 'catalogue_item.json', 'requests.json',
                   'raw/listing.xml', 'raw/product.xml', 'raw/tile.xml'}


def _checked_evidence(directory, command, files):
    metadata_path = safe_path(directory, 'metadata.json')
    metadata = load(metadata_path)
    require(metadata['command'] == command and metadata['schema_version'] == 1
            and metadata['satellite_pixel_reads'] == 0 and metadata['artifact_sha256'].keys() == files
            and {str(path.relative_to(directory)) for path in directory.rglob('*') if path.is_file()}
            == files | {'metadata.json'}, 'Incomplete or unexpected '+command+' evidence: '+str(directory))
    for name in files:
        safe_path(directory, name)
    checked_artifacts(directory, metadata['artifact_sha256'])
    return metadata


def _checked_preflight(fixed, site):
    day = fixed['date']
    original = REPORT/'preflight'/day
    approved = REPORT/'verified_preflight'/'recovered'/day if day == POST_DATE else original
    require(fixed['approved_preflight_path'] == str(approved) and fixed['role'] == SCENE_ROLES[day]
            and fixed['file_count'] == FILE_COUNT and fixed['listed_bytes'] == PAYLOAD_BYTES[day],
            'The approved Stage 2 preflight path, role or byte budget differs: '+day)
    directory = safe_path(ROOT, approved)
    meta = _checked_evidence(directory, 'preflight', PREFLIGHT_FILES)
    source, source_sha = checked_report(directory, 'preflight', 'preflight.json')
    product = checked_scene(source)
    require(product['tile'] == site['tile'] == '36UXA' and product['baseline'] == 'N0206'
            and product['orbit'] == 'R064' and source['scene_id'] == fixed['scene_id']
            and source['acquisition_date'] == day and source['item_id'] == fixed['item_id']
            and source['raw_item_sha256'] == fixed['item_sha256']
            and source_sha == fixed['preflight_sha256'], 'Pinned Stage 2 native preflight identity differs: '+day)
    if day == POST_DATE:
        strict = safe_path(ROOT, original)
        require(meta['source_kind'] == 'verified_archived_native_metadata'
                and digest(strict/'metadata.json') == meta['source_receipt_sha256']
                and digest(strict/'preflight.json') == fixed['strict_preflight_sha256']
                == source['metadata']['timing_reconciliation']['original_report_sha256'],
                'Recovered June 21 native preflight is detached from its strict archive')
    else:
        require(source_sha == fixed['strict_preflight_sha256'], 'Strict Stage 2 preflight differs: '+day)
    return source, source_sha, product


def _checked_local_assets(local, folder, source, report):
    check_tree(local, source)
    asset_receipts = report['source_receipts']
    require(asset_receipts.keys() == {asset['target_relpath'] for asset in source['assets']},
            'Published Stage 2 file roster differs: '+source['acquisition_date'])
    result = {}
    for asset in source['assets']:
        relative = asset['target_relpath']
        receipt = asset_receipts[relative]
        path = safe_path(local, relative)
        name = str(folder/relative)
        require(path.is_file(), 'Published file is missing: '+name)
        stat = path.stat()
        require(stat.st_size == receipt['bytes'] == asset['size']
                and receipt['md5'] == asset['etag'][1:-1] and receipt['etag'] == asset['etag']
                and receipt['source_url'] == asset['url'] and re.fullmatch('[0-9a-f]{64}', receipt['sha256']),
                'Published file receipt differs: '+name)
        # The transfer verified all payloads. QA rehashes metadata and masks,
        # and uses sizes and modification times for imagery to avoid a full reread.
        if asset['role'] != 'jp2':
            verify_asset(path, asset, receipt['sha256'])
        result[name] = {**receipt, 'stat': [stat.st_size, stat.st_mtime_ns]}
    return result


def read_publications(directory, plan, site):
    """Return native scene records, bound asset receipts and report hashes by date."""
    dates = tuple(SCENE_ROLES)
    require(plan['schema_version'] == 37 and plan['site'] == site and site['site_id'] == SITE_ID
            and tuple(row['date'] for row in plan['roster']) == dates
            and plan['positive_pair'] == [PRE_DATE, POST_DATE] and plan['control_observations'] == list(dates)
            and plan['listed_bytes'] == sum(PAYLOAD_BYTES.values())
            and plan['listed_files'] == len(dates)*FILE_COUNT,
            'Fixed Stage 2 acquisition plan differs')
    directory = Path(directory).absolute()
    require(directory == directory.resolve() and directory.is_dir(), 'Use a real publication directory')
    records, receipts, publication_sha = {}, {}, {}
    for fixed in plan['roster']:
        day = fixed['date']
        source, source_sha, product = _checked_preflight(fixed, site)
        run = safe_path(directory, day)
        meta = _checked_evidence(run, 'download', {'download.json'})
        report, report_sha = checked_report(run, 'download', 'download.json')
        manifest = sha(canonical({'scene_id': source['scene_id'], 'assets': source['assets']}))
        require(report['transaction_state'] in ('complete', 'existing_verified')
                and report_sha == meta['artifact_sha256']['download.json'] and report['preflight_sha256'] == source_sha
                and report['manifest_sha256'] == manifest == fixed['asset_manifest_sha256']
                and report['scene_id'] == source['scene_id'] and report['acquisition_date'] == day
                and report['payload_bytes'] == source['measured_payload_bytes'] == fixed['listed_bytes']
                and report['asset_count'] == len(source['assets']) == FILE_COUNT,
                'Published scene does not match the Stage 2 manifest: '+day)
        folder = SENTINEL/source['scene_id']
        local = safe_path(ROOT, folder)
        require(local.is_dir() and Path(report['product_path']) == local, 'Published SAFE path differs: '+day)
        assets = _checked_local_assets(local, folder, source, report)
        actual = validate_metadata(local, source, product, None)
        require(actual == report['final_metadata'] and actual['crs'] == site['grid']['crs']
                and not receipts.keys() & assets.keys(), 'Published SAFE metadata or inventory differs: '+day)
        records[day] = actual
        receipts.update(assets)
        publication_sha[day] = digest(run/'metadata.json')
    require(len(receipts) == plan['listed_files'], 'Expected all 174 provider-bound files')
    return records, receipts, publication_sha
