"""Check and replay exact site-09 feature stacks without opening predictions."""

from preflight_fresh_validation_sources import load
from run_site03_input_check import read_tensor
from screen_repaired_validation import count_band_requests, digest, require, unchanged_assets, write


DATES = ('2018-05-22', '2018-06-01', '2018-06-21')
BAND_WINDOWS_PER_PAIR = 14
TENSORS = {
    'control_baseline': 'control-baseline-features.npz',
    'target_endpoints': 'target-endpoint-features.npz',
}
SCOPES = {
    'control_baseline': {'control': ('control', 'control_context')},
    'target_endpoints': {
        'target': ('anchor_target', 'anchor_context'),
        'eroded_interior': ('anchor_interior', 'interior_context'),
        'control': ('control', 'control_context'),
    },
}


def _eligible_pairs(bound, screen, screen_replay, observations):
    """Bind feature reads to the completed replay and independently qualified roles."""
    pair, control = bound['pair'], bound['control']
    require((pair['control_date'], pair['pre_date'], pair['post_date']) == DATES
            and (control['row'], control['col'], control['width'], control['height'],
                 control['pixels'], control['context_radius_pixels'], control['context_pixels']) == (2, 46, 12, 12, 144, 2, 256),
            'Site-09 feature dates or control geometry changed')
    candidates = screen['review_candidate_pair_ids']
    require(screen['execution_status'] == screen_replay['execution_status'] == 'completed'
            and screen['protocol_sha256'] == screen_replay['protocol_sha256'] == bound['protocol_sha256']
            and screen['pair'] == pair and screen['control_opportunity'] == control
            and screen['processing_errors'] == []
            and screen_replay['checks'] and all(value is True for value in screen_replay['checks'].values())
            and candidates in ([], [pair['pair_id']])
            and candidates == screen_replay['review_candidate_pair_ids']
            and screen['control_qa_status'] == screen_replay['control_qa_status']
            and set(screen['control_qa_by_date']) == set(observations) == set(DATES),
            'Feature extraction requires verified site-09 quality evidence')
    for side, day in zip(('control', 'pre', 'post'), DATES):
        metadata = observations[day]['metadata']
        require(metadata['grid'] == pair['grid'] and metadata['scene_id'] == pair[side+'_scene_id'],
                'Feature observation source or geometry differs: '+day)

    control_clear = [screen['control_qa_by_date'][day]['qa_status'] == 'clear' for day in DATES]
    require((screen['control_qa_status'] == 'clear_on_all_three_dates') == all(control_clear),
            'Control QA summary disagrees with the three full-context outcomes')
    pairs, omissions = {}, {}
    if all(control_clear[:2]):
        pairs['control_baseline'] = {
            'pair_id': 'site-09-control-baseline-2018-05-22-2018-06-01',
            **{key: pair[key] for key in ('group_id', 'grid', 'split')},
            **{'pre_'+key: pair['control_'+key] for key in ('date', 'path', 'scene_id')},
            **{'post_'+key: pair['pre_'+key] for key in ('date', 'path', 'scene_id')},
        }
    else:
        omissions['control_baseline'] = 'fixed_control_context_qa_gate'
    if candidates:
        pairs['target_endpoints'] = pair
    else:
        omissions['target_endpoints'] = 'positive_target_qa_gate'
    return pairs, omissions


def _feature_report(bound, pairs, omissions, observations, tensors, archive, control_qa_status):
    import numpy as np
    from audit_validation_context import architecture_contract
    from curated_pilot_exports import CHANNELS
    from prepare_july_visual_review import array_hash
    from validation_context_worker import _context_result
    from verify_validation_context import feature_integrity
    from screen_repaired_validation import ROOT

    masks, geometry = bound['masks'], bound['geometry']
    architecture = architecture_contract(ROOT/'Solutions/train_pilot_baseline.py')
    require(architecture['context_radius_pixels'] == bound['control']['context_radius_pixels'],
            'Frozen model receptive field differs from site-09 context')
    outcomes = {}
    for role, (features, valid) in tensors.items():
        pair = pairs[role]
        pre, post = (observations[pair[side+'_date']] for side in ('pre', 'post'))
        feature_integrity(features, valid, {'pre': pre, 'post': post})
        contexts = {}
        for name, (roi_key, context_key) in SCOPES[role].items():
            roi = masks[roi_key]
            context, metrics = _context_result(roi, pre, post, features, valid)
            require(np.array_equal(context, masks[context_key])
                    and all(array_hash(mask) == geometry['mask_sha256'][key]
                            and int(mask.sum()) == geometry['pixels'][key]
                            for key, mask in ((roi_key, roi), (context_key, context))),
                    'Feature regions differ from frozen site-09 masks: '+name)
            metrics['nonfinite_by_channel'] = dict(zip(
                CHANNELS, (~np.isfinite(features[:, context])).sum(axis=1).tolist()))
            contexts[name] = metrics
        outcomes[role] = {
            'pre_date': pair['pre_date'], 'post_date': pair['post_date'],
            'pre_scene_id': pair['pre_scene_id'], 'post_scene_id': pair['post_scene_id'],
            'feature_values_sha256': array_hash(features), 'feature_valid_sha256': array_hash(valid),
            'finite_crop_pixels': int(valid.sum()), 'contexts': contexts, 'channels_checked': len(CHANNELS),
        }
    common_pixels = 0
    if len(tensors) == len(TENSORS):
        baseline, baseline_valid = tensors['control_baseline']
        endpoints, endpoints_valid = tensors['target_endpoints']
        common = baseline_valid & endpoints_valid
        require(np.array_equal(baseline[9:18, common], endpoints[:9, common]),
                'Shared 1 June observation differs between the two feature tensors')
        common_pixels = int(common.sum())

    target_contexts = outcomes.get('target_endpoints', {}).get('contexts', {})
    target_complete = bool(target_contexts and all(target_contexts[name]['context_clear']
                                                   for name in ('target', 'eroded_interior')))
    controls_complete = (control_qa_status == 'clear_on_all_three_dates'
                         and len(outcomes) == len(TENSORS)
                         and all(result['contexts']['control']['context_clear'] for result in outcomes.values()))
    return {
        'schema_version': 37, 'protocol_sha256': bound['protocol_sha256'],
        'execution_status': 'completed', 'pair_id': bound['pair']['pair_id'],
        'grid': bound['pair']['grid'], 'control': bound['control'], 'architecture': architecture, 'channels': list(CHANNELS),
        'pairs': outcomes, 'omitted_pairs': omissions, 'tensor_archive': archive,
        'feature_band_window_requests': BAND_WINDOWS_PER_PAIR*len(outcomes),
        'shared_observation_valid_pixels_compared': common_pixels,
        'all_27_channels_checked': len(outcomes) == len(TENSORS),
        'target_inputs_complete': target_complete, 'control_inputs_complete': controls_complete,
        'control_class_status': 'unknown', 'labels_approved': 0, 'validation_eligible': False,
        'stage3_inputs_ready': target_complete and controls_complete,
    }


def audit_features(output, bound, screen, screen_replay, observations):
    """Read at most two 27-channel stacks and retain explicit quality-gated omissions."""
    import numpy as np
    import assess_pixel_quality as quality
    from prepare_validation_review import read_validation_features
    from screen_site09_stage2 import bound_inputs

    pairs, omissions = _eligible_pairs(bound, screen, screen_replay, observations)
    receipts = bound['source_asset_receipts']
    require(len(receipts) == 174, 'Expected exactly the three verified 58-file site-09 sources')
    _, bindings = bound_inputs(bound)
    tensors, archive = {}, {}
    with count_band_requests(quality) as count:
        for role, pair in pairs.items():
            previous = count['requests']
            expected = (bindings[pair['pre_date']]['qa_source_stats']
                        | bindings[pair['post_date']]['qa_source_stats'])
            summary = {'checks': screen_replay['checks'], 'processing_errors': [], 'source_file_stats': expected}
            features, valid, measured = read_validation_features(pair, summary)
            require(count['requests']-previous == BAND_WINDOWS_PER_PAIR and measured == expected,
                    'Feature source inventory or bounded band-window count differs: '+role)
            path = output/TENSORS[role]
            np.savez_compressed(path, features=features, feature_valid=valid)
            saved, saved_valid = read_tensor(path)
            require(np.array_equal(saved, features, equal_nan=True) and np.array_equal(saved_valid, valid),
                    'Feature evidence archive differs: '+role)
            tensors[role] = saved, saved_valid
            archive[role] = {'file': path.name, 'sha256': digest(path), 'bytes': path.stat().st_size}
    unchanged_assets(receipts)
    result = _feature_report(bound, pairs, omissions, observations, tensors, archive, screen['control_qa_status'])
    require(count['requests'] == result['feature_band_window_requests'], 'Feature band-window totals differ')
    write(output/'audit.json', result)
    return result


def replay_features(output, source, bound, screen, screen_replay, observations):
    """Reproduce numerical outcomes from archived tensors without source band reads."""
    pairs, omissions = _eligible_pairs(bound, screen, screen_replay, observations)
    source = source.resolve()
    audit_path = source/'audit.json'
    previous = load(audit_path)
    archive = previous['tensor_archive']
    require(set(archive) == set(pairs), 'Archived tensors do not match QA-qualified roles')
    tensors = {}
    for role, receipt in archive.items():
        path = (source/TENSORS[role]).resolve()
        require(path.is_relative_to(source) and receipt['file'] == TENSORS[role]
                and path.stat().st_size == receipt['bytes'] <= 2*2**20 and digest(path) == receipt['sha256'],
                'The bounded feature evidence changed: '+role)
        tensors[role] = read_tensor(path)
        require(digest(path) == receipt['sha256'], 'Feature evidence changed while loading: '+role)
    result = _feature_report(bound, pairs, omissions, observations, tensors, archive, screen['control_qa_status'])
    require(result == previous, 'Replayed feature metrics or omitted roles differ')
    unchanged_assets(bound['source_asset_receipts'])
    proof = {
        'schema_version': 37, 'protocol_sha256': bound['protocol_sha256'],
        'execution_status': 'completed', 'audit_sha256': digest(audit_path), 'tensors_replayed': len(tensors),
        'quality_gated_omissions_verified': True, 'feature_metrics_replayed': True,
        'feature_band_window_requests': 0, 'stage3_inputs_ready': result['stage3_inputs_ready'],
        'all_27_channels_checked': result['all_27_channels_checked'], 'labels_approved': 0,
    }
    write(output/'verification.json', proof)
    return proof
