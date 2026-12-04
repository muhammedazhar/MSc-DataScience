"""Rebuild the frozen site-09 annotation and control geometry before pixel QA."""

from datetime import date
import hashlib
from pathlib import Path

from plan_site03_qa import site03_masks
from screen_repaired_validation import contains, object_hash, read, require


SITE_ID = 'site-09'
CONTROL_DATE, PRE_DATE, POST_DATE = '2018-05-22', '2018-06-01', '2018-06-21'
SCENE_ROLES = {
    CONTROL_DATE: 'earlier_control_observation',
    PRE_DATE: 'before_observation',
    POST_DATE: 'after_observation',
}
SOURCE_ROLES = {
    'v36_optical_protocol', 'v35_roster', 'v28_plan', 'catalogue', 'splits',
    'training_manifest', 'original_source_exclusions', 'pairs',
}
POST_EVENTS = ('event-1434a16a795aaeab7156', 'event-1ee8b8a224bc94cafa9c')


def _checked_site(paths, selected_scenes):
    from audit_annotations import PROJECTED_CRS
    from plan_unseen_validation_sites import QA_PAD

    optical = read(paths['v36_optical_protocol'])
    roster = read(paths['v35_roster'])
    v28 = read(paths['v28_plan'])
    site, control = optical['site'], optical['control']
    original = [row for row in v28['event_dispositions'] if row['event_id'] == site['event_id']]
    require(optical['schema_version'] == roster['schema_version'] == 35 and v28['schema_version'] == 28
            and site['site_id'] == SITE_ID and site in roster['sites'] and len(original) == 1
            and all(site[key] == value for key, value in original[0].items())
            and site['split'] == 'validation' and site['tile'] == '36UXA'
            and site['event_id'] == POST_EVENTS[1] and site['annotation_date'] == POST_DATE
            and not site['annotation_flags'] and not site['blockers']
            and all(site['group_id'] not in groups for groups in v28['excluded_groups'].values()),
            'Frozen V28, V35 and V36 site-09 lineage differs')
    grid = site['grid']
    padded = [value + offset for value, offset in zip(grid['bounds'], (-QA_PAD, -QA_PAD, QA_PAD, QA_PAD))]
    require(grid['crs'] == PROJECTED_CRS and site['qa_context_bounds'] == padded
            and contains(grid['bounds'], control['context_bounds']), 'The exact crop and 1200 m QA margin are required')

    pair = optical['sentinel_pair']
    expected_control, = pair['stable_only_earlier_scene_options']
    require((pair['pre_date'], pair['post_date'], expected_control['date']) == (PRE_DATE, POST_DATE, CONTROL_DATE)
            and pair['relative_orbit'] == 64 and pair['processing_baseline'] == '02.06'
            and set(selected_scenes) == set(SCENE_ROLES), 'The three predeclared site-09 dates are required')
    expected_sources = {CONTROL_DATE: expected_control['scene_id'],
                        PRE_DATE: pair['pre_scene_id'], POST_DATE: pair['post_scene_id']}
    for day, scene_id in expected_sources.items():
        actual = selected_scenes[day]
        safe = Path(actual['path'])
        native = actual.get('grid_10m') or {}
        require(actual.get('tile') == site['tile'] and actual.get('acquisition_date') == day
                and actual.get('scene_id') == scene_id and '_N0206_R064_T36UXA_' in scene_id
                and not safe.is_absolute() and '..' not in safe.parts and safe.name == scene_id+'.SAFE'
                and actual.get('crs') == PROJECTED_CRS and actual.get('processing_level') == 'L1C'
                and actual.get('processing_baseline') == '02.06' and actual.get('nonzero_offset') is False
                and actual.get('quantification_value') == 10000.0
                and all(actual.get(key) is True for key in ('metadata_usable', 'cloud_model_usable',
                                                           'shadow_geometry_usable')) and not actual.get('issues')
                and native.get('bounds') == site['native_grid_bounds']
                and (native.get('width'), native.get('height'), native.get('xdim'), native.get('ydim'))
                == (10980, 10980, 10, -10) and contains(native['bounds'], padded),
                'Published scene does not match the frozen site-09 QA source: '+day)
    return site, control


def _catalogue_geometry(site, control, catalogue, exclusions_path, before_scene):
    from pyproj import Transformer
    from shapely.geometry import box, shape
    from shapely.ops import transform
    from shapely.strtree import STRtree
    from audit_annotations import PROJECTED_CRS, crop_grid
    from prepare_validation_review import records

    project = Transformer.from_crs('EPSG:4326', PROJECTED_CRS, always_xy=True).transform
    features = sorted(catalogue['features'], key=lambda feature: feature['id'])
    positions = {feature['id']: index for index, feature in enumerate(features)}
    require(len(features) == len(positions) == 3911 and site['event_id'] in positions,
            'The complete frozen event catalogue is required')
    projected = [transform(project, shape(feature['geometry'])) for feature in features]
    anchor_index = positions[site['event_id']]
    anchor = projected[anchor_index]
    properties = features[anchor_index]['properties']
    grid = site['grid']
    core = box(*grid['bounds'])
    rebuilt_grid, crop_blockers = crop_grid({'projected_geometry': anchor}, before_scene, 64)
    require(rebuilt_grid == grid and not crop_blockers and list(anchor.bounds) == site['event_bounds']
            and properties['tile'] == site['tile'] and properties['observation_date'] == POST_DATE
            and properties['temporal_source_ids'] == site['temporal_source_ids'] and site['temporal_source_ids']
            and properties['flags'] == site['annotation_flags']
            and properties['group_footprint_bounds'] == site['frozen_group_footprint_bounds']
            and box(*properties['group_footprint_bounds']).covers(core), 'Frozen site-09 anchor or crop differs')

    exclusions = [transform(project, shape(row['geometry'])) for row in records(exclusions_path)
                  if row.get('geometry') is not None]
    require(exclusions and not any(core.intersects(geometry) for geometry in exclusions),
            'Frozen unresolved-source footprints are missing or overlap the selected crop')
    hits = sorted(STRtree(projected).query(core, predicate='intersects'))
    events = {features[index]['id']: {'geometry': projected[index], 'properties': features[index]['properties']}
              for index in hits}
    start, end = site['comparison_start_inclusive'], site['comparison_end_inclusive']
    require(list(events) == site['context_event_ids'] and start <= CONTROL_DATE < PRE_DATE < POST_DATE <= end,
            'The archived site-09 context or dates differ')
    for event_id, event in events.items():
        row = event['properties']
        require(row['event_id'] == event_id and row['group_id'] == site['group_id'] and row['split'] == 'validation'
                and 'conflicting_observation_dates' not in row['flags']
                and (row['temporal_source_ids'] or not start < row['observation_date'] <= end),
                'Crop context contains another group or unverified temporal label: '+event_id)

    row, col, width, height = (control[key] for key in ('row', 'col', 'width', 'height'))
    west, _, _, north = grid['bounds']
    roi = [west + 10*col, north - 10*(row+height), west + 10*(col+width), north - 10*row]
    halo = [value + delta for value, delta in zip(roi, (-20, -20, 20, 20))]
    require((row, col, width, height) == (2, 46, 12, 12) and control['crs'] == grid['crs']
            and roi == control['bounds'] and halo == control['context_bounds']
            and (control['pixels'], control['context_pixels'], control['context_radius_pixels'],
                 control['context_width'], control['context_height'], control['catalogue_exclusion_margin_metres'])
            == (144, 256, 2, 16, 16, 20)
            and control['control_class_status'] == 'unreviewed' and control['pixel_qa_status'] == 'unassessed'
            and control['independent_site'] is False and control['evaluation_approved'] is False,
            'Published alternate square or its full context differs from V36')
    control_context = box(*halo)
    require(all(control_context.distance(geometry) > 20 for geometry in projected + exclusions),
            'Frozen alternate control does not clear the catalogue and unresolved-source footprints')
    return events, len(exclusions)


def prepare_geometry(protocol, paths, selected_scenes):
    """Bind the published dates to the exact validation pair and geometric control."""
    from audit_annotations import PROJECTED_CRS
    from prepare_validation_review import records, validate_validation_pair

    require(protocol['schema_version'] == 37 and protocol['fixed_site_id'] == SITE_ID and SOURCE_ROLES <= paths.keys(),
            'V37 site geometry inputs differ')
    site, control = _checked_site(paths, selected_scenes)
    catalogue, splits = read(paths['catalogue']), read(paths['splits'])
    require(splits['crs'] == PROJECTED_CRS and splits['patch_size_pixels'] == 64 and splits['resolution_m'] == 10,
            'Frozen split grid differs')
    events, exclusion_count = _catalogue_geometry(
        site, control, catalogue, paths['original_source_exclusions'], selected_scenes[PRE_DATE])
    dated = {event_id: event['properties']['observation_date'] for event_id, event in events.items()
             if event['properties']['temporal_source_ids']}
    pre_ids = [event_id for event_id, day in dated.items() if day <= PRE_DATE]
    post_ids = [event_id for event_id, day in dated.items() if day <= POST_DATE]
    require(pre_ids == site['prior_temporal_context_event_ids'] == [] and tuple(post_ids) == POST_EVENTS
            and all(dated[event_id] == POST_DATE for event_id in post_ids),
            'The two same-day temporal annotations or earlier cumulative geometry differ')
    lineage = {'site_id': SITE_ID, 'group_id': site['group_id'], 'anchor_event_ids': [site['event_id']],
               'grid': site['grid'], 'context_event_ids': list(events),
               'label_event_ids_by_pre_date': pre_ids, 'label_event_ids_by_post_date': post_ids}
    for side, day in (('control', CONTROL_DATE), ('pre', PRE_DATE), ('post', POST_DATE)):
        scene = selected_scenes[day]
        lineage.update({side+'_date': day, side+'_scene_id': scene['scene_id'], side+'_path': scene['path']})
    pair = {**lineage, 'pair_id': 'derived-site09-'+object_hash(lineage)[:20], 'split': 'validation',
            'tile': site['tile'], 'annotation_date': site['annotation_date'],
            'interval_days': (date.fromisoformat(POST_DATE)-date.fromisoformat(PRE_DATE)).days,
            'qa_context_bounds': site['qa_context_bounds'], 'temporal_source_ids': site['temporal_source_ids'],
            'status': 'candidate_for_pixel_review', 'blocking_reasons': [], 'conflicting_label_event_ids': [],
            'training_approved': False, 'evaluation_approved': False}
    require(all(row['group_id'] != pair['group_id'] and row['pair_id'] != pair['pair_id']
                for row in records(paths['pairs'])), 'Site group or pair is represented in the original candidates')
    validate_validation_pair(pair, site['event_id'], catalogue, splits, list(records(paths['training_manifest'])))

    masks = site03_masks(pair, events, control)
    pixels = {name: int(mask.sum()) for name, mask in masks.items()}
    hashes = {name: hashlib.sha256(mask.tobytes()).hexdigest() for name, mask in masks.items()}
    require(pixels['anchor'] == site['anchor_pixels'] == 120
            and pixels['anchor_target'] == site['positive_target_pixels'] == 120
            and pixels['anchor_interior'] == site['positive_interior_pixels'] == 49
            and hashes['anchor_interior'] == site['positive_interior_sha256'],
            'Frozen site-09 anchor support or eroded interior differs')
    geometry = {'pair_id': pair['pair_id'], 'grid': site['grid'], 'qa_context_bounds': site['qa_context_bounds'],
                'context_event_ids': list(events), 'temporal_events_by_annotation_image_date': dated,
                'pre_event_ids': pre_ids, 'post_event_ids': post_ids, 'pixels': pixels, 'mask_sha256': hashes,
                'unresolved_source_footprints_checked': exclusion_count,
                'unresolved_source_footprints_intersecting_crop': 0,
                'reference_rule': 'Cumulative temporal footprints on or before each image date, with pre removed from post',
                'control_reference_rule': 'Separate V36 square outside buffered catalogue and unresolved source footprints',
                'control_class_status': 'unreviewed', 'class_labels_approved': 0}
    return {'site': site, 'pair': pair, 'geometry': geometry, 'control': control, 'events': events}
