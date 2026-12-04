"""Screen and replay the fixed site-09 crop with the frozen pixel QA policy."""

import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from plan_site03_qa import site03_masks
from prepare_validation_manual import observation_metrics
from screen_earlier_validation import prevalidate_cache
from screen_fresh_validation_sources import review_candidates
from screen_repaired_validation import (
    POLICY, ROOT, anchor_contexts, count_band_requests, digest, read, relative,
    require, unchanged_assets, write,
)
from screen_site03_quality import BANDS_PER_OBSERVATION, MAX_ARCHIVE_BYTES, archived_observation


DATES = ('2018-05-22', '2018-06-01', '2018-06-21')
ROLES = ('earlier_control_observation', 'before_observation', 'after_observation')
CACHE_ROOT = ROOT/'Datasets/ValidationPilot/v37/cache'
MAX_CLOUD_CALLS = len(DATES)
MAX_SOURCE_WINDOWS = len(DATES)*BANDS_PER_OBSERVATION


def bound_inputs(inputs):
    """Bind each exact publication's source identity to a distinct cache key."""
    import assess_pixel_quality as quality

    pair, site, control, geometry = (inputs[key] for key in ('pair', 'site', 'control', 'geometry'))
    scenes, assets = inputs['scenes'], inputs['source_asset_receipts']
    expected_control = {'row': 2, 'col': 46, 'width': 12, 'height': 12, 'pixels': 144,
                        'context_radius_pixels': 2, 'context_pixels': 256}
    require(site['site_id'] == pair['site_id'] == 'site-09' and set(scenes) == set(DATES)
            and (pair['control_date'], pair['pre_date'], pair['post_date']) == DATES
            and pair['grid'] == site['grid'] and pair['group_id'] == site['group_id']
            and pair['anchor_event_ids'] == [site['event_id']]
            and all(control[key] == value for key, value in expected_control.items()),
            'The exact frozen site-09 pair and 12 by 12 alternate control are required')
    require(all(scenes[day][key] == pair[f'{side}_{key}']
                for side, day in zip(('control', 'pre', 'post'), DATES) for key in ('path', 'scene_id')),
            'The three QA observations must match the exact published scenes')
    require(len(assets) == len(DATES)*58, 'Expected complete receipts for the three site-09 scenes')

    bindings = {}
    for day, role in zip(DATES, ROLES):
        scene = scenes[day]
        rasters = set(scene['cloud_band_paths'].values()) | set(scene['feature_band_paths'].values())
        quality_paths = scene['quality_paths']
        masks = [quality_paths['cloud']] + [path for kind in ('nodata', 'satura', 'defect', 'tecqua')
                                           for path in quality_paths[kind]]
        scene_path = scene['path']
        published = {path for path in assets if path.startswith(scene_path+'/')}
        xmls = {path for path in published if path == scene_path+'/MTD_MSIL1C.xml'
                or (path.startswith(scene_path+'/GRANULE/') and path.endswith('/MTD_TL.xml'))}
        qa_paths = rasters | set(masks) | xmls
        require(len(published) == 58 and len(rasters) == BANDS_PER_OBSERVATION and len(xmls) == 2
                and qa_paths <= published and scene['acquisition_date'] == day,
                'Unexpected publication inventory, QA asset paths or acquisition date: '+day)
        source = quality.object_hash({
            'metadata_uid': scene['metadata_uid'],
            'raster_stats': {path: assets[path]['stat'] for path in rasters},
            'quality_hashes': {path: assets[path]['sha256'] for path in masks},
        })
        key = quality.object_hash({'source': source, 'grid': pair['grid'], 'config_id': POLICY})
        bindings[day] = {
            'scene_path': scene['path'], 'scene_id': scene['scene_id'], 'role': role,
            'metadata_uid': scene['metadata_uid'], 'source_id': source, 'cache_key': key,
            'cache_path': relative(CACHE_ROOT/POLICY/(key+'.npz')), 'grid': pair['grid'],
            'qa_source_stats': {path: assets[path]['stat'] for path in qa_paths},
        }
    require(len({binding['cache_key'] for binding in bindings.values()}) == len(DATES),
            'The three observation dates must bind to distinct caches')
    return {
        'schema_version': 37, 'protocol_sha256': inputs['protocol_sha256'], 'qa_policy_id': POLICY,
        'pair': pair, 'site': site, 'temporal_geometry': geometry, 'control_opportunity': control,
        'source_asset_receipts': assets, 'labels_approved': 0, 'validation_eligible': False,
        'new_imagery_reviewed': 0, 'forest_model_executions': 0, 'all_27_channels_checked': False,
    }, bindings


def _frozen_masks(inputs):
    masks = site03_masks(inputs['pair'], inputs['events'], inputs['control'])
    proof = inputs['geometry']
    require(set(masks) == set(proof['pixels']) == set(proof['mask_sha256'])
            and all(proof['pixels'][key] == int(mask.sum())
                and proof['mask_sha256'][key] == hashlib.sha256(mask.tobytes()).hexdigest()
                for key, mask in masks.items()), 'Rebuilt QA geometry differs from the frozen lineage')
    return masks


def _evaluate(output, inputs, masks, observations, observation_errors):
    import assess_pixel_quality as quality
    import numpy as np
    from pixelqa_masks import region_metrics

    pair, events = inputs['pair'], inputs['events']
    by_path = {inputs['scenes'][day]['path']: observation for day, observation in observations.items()}

    class CachedReader:
        config_id = POLICY

        def observation(self, path, grid):
            require(grid == pair['grid'] and path in by_path, 'QA endpoint observation unavailable')
            return by_path[path]

    errors = list(observation_errors)
    result = quality.assess_pair(pair, CachedReader(), events, output, preview=False)
    contexts = None
    if result['quality_status'] == 'processing_error':
        errors.append({'scope': 'pair_assessment', 'reasons': result['quality_reasons']})
    else:
        try:
            contexts = anchor_contexts(pair, pair['anchor_event_ids'][0], events,
                                       observations[DATES[1]], observations[DATES[2]])
        except Exception as error:
            errors.append({'scope': 'anchor_contexts', 'reason': f'{type(error).__name__}: {error}'})

    full = np.ones((64, 64), dtype=bool)
    crop_qa, control_qa = {}, {}
    for day in DATES:
        if day not in observations:
            crop_qa[day] = control_qa[day] = {'qa_status': 'observation_unavailable'}
            continue
        try:
            observation = observations[day]
            incomplete = observation['metadata']['context_incomplete']
            crop_qa[day] = {'crop': region_metrics(observation, full),
                            'product_cloud_pixels': int(observation['product_cloud'].sum()),
                            'off_crop_context_incomplete': incomplete}
            metrics = observation_metrics(observation, masks['control'], masks['control_context'])
            control_qa[day] = {**metrics, 'off_crop_context_incomplete': incomplete,
                               'qa_status': 'clear' if metrics['context_clear'] and not incomplete else 'flagged'}
        except Exception as error:
            errors.append({'scope': 'observation_context', 'date': day, 'reason': f'{type(error).__name__}: {error}'})
            crop_qa.setdefault(day, {'qa_status': 'processing_error'})
            control_qa[day] = {'qa_status': 'processing_error'}

    eligible = review_candidates([pair], [result], [contexts], errors)
    clear_count = sum(entry['qa_status'] == 'clear' for entry in control_qa.values())
    control_status = ('blocked_by_processing_errors' if errors else
                      'clear_on_all_three_dates' if clear_count == len(DATES) else 'qa_flags_present')
    target_status = ('blocked_by_processing_errors' if errors else
                     'candidates_ready_for_separate_review' if eligible else 'no_candidates_passed_qa')
    return {
        'results': [result], 'anchor_contexts': [contexts], 'processing_errors': errors,
        'crop_qa_by_date': crop_qa, 'review_candidate_status': target_status, 'review_candidate_pair_ids': eligible,
        'control_qa_by_date': control_qa, 'control_qa_status': control_status,
        'control_clear_observation_count': clear_count, 'control_class_status': 'unknown',
        'stage3_candidate_pair_ids': eligible if control_status == 'clear_on_all_three_dates' else [],
    }


def _capture(output, reader, day, binding):
    scene_path, grid, key = binding['scene_path'], binding['grid'], binding['cache_key']
    scene = reader.metadata(scene_path)
    require(scene['cache_source_id'] == binding['source_id'] and scene['scene_id'] == binding['scene_id']
            and scene['source_file_stats'] == binding['qa_source_stats'],
            'Live source differs from the verified publication: '+day)
    cache_path = ROOT/binding['cache_path']
    require(cache_path == reader.cache_root/(key+'.npz'), 'Unexpected cache allocation path')
    if cache_path.exists():
        prevalidate_cache(cache_path, binding['source_id'], grid)
    captured = reader.observation(scene_path, grid)
    size = cache_path.stat().st_size
    require(size <= MAX_ARCHIVE_BYTES, 'QA cache exceeds the bounded evidence size')
    snapshot = output/'cache_evidence'/(key+'.npz')
    receipt = {'path': binding['cache_path'], 'bytes': size, 'sha256': digest(cache_path),
               'cache_key': key, 'snapshot': snapshot.relative_to(output).as_posix()}
    shutil.copyfile(cache_path, snapshot)
    observation = archived_observation(output, receipt, captured['metadata'], binding)
    return observation, {'status': 'processed', 'observation': captured['metadata'], 'cache_receipt': receipt}


def screen(output, inputs):
    """Read the three bounded source windows and save all frozen QA outcomes."""
    import assess_pixel_quality as quality
    import rasterio

    common, bindings = bound_inputs(inputs)
    masks = _frozen_masks(inputs)
    identity = quality.model_identity()
    require(quality.policy_id(identity) == POLICY, 'Frozen pixel QA policy or runtime changed')
    assets = inputs['source_asset_receipts']
    unchanged_assets(assets)
    reader = quality.ObservationReader(CACHE_ROOT, identity)
    model = reader.detector.get_cloud_probability_maps
    calls = 0

    def counted_cloud_model(*args, **kwargs):
        nonlocal calls
        require(calls < MAX_CLOUD_CALLS, 'Site-09 cloud execution budget exceeded')
        calls += 1
        return model(*args, **kwargs)

    reader.detector.get_cloud_probability_maps = counted_cloud_model
    observations, records, errors = {}, {}, []
    (output/'cache_evidence').mkdir()
    with rasterio.Env(GDAL_CACHEMAX=32*2**20, GDAL_NUM_THREADS='1'), count_band_requests(quality) as counts:
        for day, binding in bindings.items():
            record = {key: binding[key] for key in ('role', 'scene_id', 'scene_path')}
            records[day] = record
            try:
                observations[day], captured = _capture(output, reader, day, binding)
                record.update(captured)
            except Exception as error:
                reason = f'{type(error).__name__}: {error}'
                errors.append({'scope': 'observation', 'date': day, 'reason': reason})
                record.update(status='processing_error', reason=reason)
        outcomes = _evaluate(output, inputs, masks, observations, errors)
    unchanged_assets(assets)

    requests = counts['requests']
    require(reader.hits+reader.misses <= len(DATES) and requests <= MAX_SOURCE_WINDOWS,
            'Site-09 QA source window budget exceeded')
    failed = bool(outcomes['processing_errors'])
    if not failed:
        require(len(observations) == reader.hits+reader.misses == len(DATES)
                and reader.misses == calls and requests == calls*BANDS_PER_OBSERVATION,
                'Completed observations differ from the source-read accounting')
        mask_path = output/outcomes['results'][0]['qa_mask_file']
        require(mask_path.stat().st_size <= MAX_ARCHIVE_BYTES, 'QA mask exceeds the bounded evidence size')
    summary = {
        'execution_status': 'incomplete_processing_errors' if failed else 'completed',
        'source_jp2_window_reads': requests, 'cloud_model_executions': calls,
        **{key: outcomes[key] for key in ('review_candidate_status', 'review_candidate_pair_ids',
                                         'stage3_candidate_pair_ids', 'control_qa_status',
                                         'control_clear_observation_count')},
        'status_counts': {outcomes['results'][0]['quality_status']: 1},
    }
    write(output/'screen.json', {**common, **outcomes, **summary, 'observations': records,
                                'distinct_observations': len(observations), 'cache_hits': reader.hits,
                                'fused_band_window_requests': requests})
    return summary


def load_archived_observations(source, inputs):
    """Read all exact bounded NPZs from a completed and caller-pinned screen archive."""
    common, bindings = bound_inputs(inputs)
    result = read(source/'screen.json')
    require(result['execution_status'] == 'completed' and not result['processing_errors']
            and all(result[key] == value for key, value in common.items())
            and set(result['observations']) == set(DATES) and result['distinct_observations'] == len(DATES),
            'Completed site-09 archive differs from frozen observations or lineage')
    calls, hits = result['cloud_model_executions'], result['cache_hits']
    require(0 <= calls <= MAX_CLOUD_CALLS and calls+hits == len(DATES)
            and result['source_jp2_window_reads'] == result['fused_band_window_requests'] == calls*BANDS_PER_OBSERVATION,
            'Archived source and cloud call accounting differs')
    observations = {}
    for day, binding in bindings.items():
        record = result['observations'][day]
        require(record['status'] == 'processed' and all(record[key] == binding[key]
                for key in ('role', 'scene_id', 'scene_path')), 'Archived observation differs: '+day)
        observations[day] = archived_observation(source, record['cache_receipt'], record['observation'], binding)
    return result, observations


def verify(output, source, inputs):
    """Replay numeric outcomes and the six-plane QA mask from the archived NPZs."""
    import assess_pixel_quality as quality
    import numpy as np
    import rasterio

    require(quality.policy_id(quality.model_identity()) == POLICY, 'Frozen pixel QA policy or runtime changed')
    result, observations = load_archived_observations(source, inputs)
    masks = _frozen_masks(inputs)
    with TemporaryDirectory(dir=output) as temporary:
        replay = Path(temporary)
        outcomes = _evaluate(replay, inputs, masks, observations, [])
        require(not outcomes['processing_errors'] and all(result[key] == value for key, value in outcomes.items()),
                'Replayed positive or control numeric QA outcomes differ')
        name = outcomes['results'][0]['qa_mask_file']
        saved_path = (source/name).resolve()
        require(saved_path.is_relative_to(source.resolve()) and saved_path.stat().st_size <= MAX_ARCHIVE_BYTES,
                'Archived QA mask path or size differs')
        with rasterio.open(saved_path) as saved, rasterio.open(replay/name) as expected:
            require(saved.profile == expected.profile and saved.descriptions == expected.descriptions
                    and np.array_equal(saved.read(), expected.read()), 'QA mask differs from the archived observations')
    proof = {
        'schema_version': 37, 'execution_status': 'completed', 'protocol_sha256': inputs['protocol_sha256'],
        'checks': {'exact_lineage': True, 'cumulative_targets': True, 'safe_archived_cache_bindings': True,
                   'numeric_qa_outcomes': True, 'qa_masks': True, 'anchor_contexts': True,
                   'three_date_control_context': True, 'candidate_gate': True},
        'pairs_replayed': 1, 'cache_bindings_replayed': len(observations),
        'verified_screen_metadata_sha256': digest(source/'metadata.json'),
        **{key: outcomes[key] for key in ('review_candidate_pair_ids', 'control_qa_status', 'stage3_candidate_pair_ids')},
        'cloud_model_executions': 0, 'source_jp2_window_reads': 0,
    }
    write(output/'verification.json', proof)
    return proof
