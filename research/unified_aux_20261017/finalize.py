"""Verify the completed campaign and write its immutable-output inventory."""

import csv
import json
import math
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

from research.unified_aux_20261017.api_client import OUTPUT, ROOT, atomic_json
from research.unified_aux_20261017.campaign import MAIN
from research.unified_aux_20261016.score_alpha0p25_tree_llm import sha256_file


def main() -> None:
    expected = {
        'ablation_seed_results.csv': 1740, 'ablation_aggregates.csv': 580,
        'paired_contrasts.csv': 144, 'validation_selected_hyperparameters.csv': 16,
        'llm_probability_comparison.csv': 84, 'training_costs.csv': 363,
        'profiling_resources.csv': 24, 'offline_controls.csv': 5034,
        'beta_validation.csv': 96, 'beta_validation_selected_test.csv': 12,
    }
    artifacts = {}
    for name, count in expected.items():
        path = OUTPUT / name
        with path.open(encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == count, (name, len(rows), count)
        artifacts[str(path)] = dict(rows=count, sha256=sha256_file(path))
        if name == 'profiling_resources.csv':
            for row in rows:
                assert row['status'] == 'complete' and int(row['inference_samples']) >= 2
                assert int(row['peak_reserved_bytes']) >= int(row['peak_allocated_bytes']) > 0
                assert math.isfinite(float(row['median_after_warmup_ms'])) and float(row['median_after_warmup_ms']) > 0
                assert len(json.loads(row['inference_forward_ms'])) == int(row['inference_samples'])
                assert all(n > 0 for n in json.loads(row['trainable_parameters']))
    jobs = json.loads((OUTPUT / 'jobs.json').read_text(encoding='utf-8'))
    states = [json.loads((OUTPUT / 'status' / (job['id']+'.json')).read_text(encoding='utf-8')) for job in jobs]
    assert Counter(r['status'] for r in states) == {'complete': 435, 'infeasible': 3}
    assert sum(bool(job.get('reuse')) for job in jobs) == 72
    for job, state in zip(jobs, states):
        if state['status'] == 'infeasible':
            assert job['dataset'] == 'twitch' and job['family'] == 'K' and job['k'] == 32
            assert state['not_oom'] and state['failure_type'] == 'label_free_occupancy_gate'
    profile_audits = sorted((OUTPUT / 'profiling').glob('*.audit.json'))
    assert len(profile_audits) == 24
    for path in profile_audits:
        audit = json.loads(path.read_text(encoding='utf-8'))
        assert sha256_file(Path(audit['source_logits'])) == audit['logits_sha256']
        assert audit['split_sha256'] and audit['job']['seed'] in (400, 401, 402)
    main_manifest = MAIN / 'main_results_manifest.json'
    previous_state = json.loads((OUTPUT / 'resume_state.json').read_text(encoding='utf-8'))
    assert sha256_file(main_manifest) == previous_state['main_manifest_sha256']
    for source, digest in json.loads(main_manifest.read_text(encoding='utf-8'))['artifacts'].items():
        assert sha256_file(Path(source)) == digest
    for name, record in previous_state['offline_scoring'].items():
        assert sha256_file(OUTPUT / name) == record['sha256']
    audit = json.loads((OUTPUT / 'audit.json').read_text(encoding='utf-8'))
    assert audit['checked_logit_hashes'] == 435 and audit['checked_structural_assets'] == 31
    assert not audit['unresolved_asset_failures'] and audit['exact_chat_model_ids_verified']
    report = ROOT / 'research/unified_aux_20261017/ablation_results.md'
    assert '待完成' not in report.read_text(encoding='utf-8')
    analysis = json.loads((OUTPUT / 'analysis_manifest.json').read_text(encoding='utf-8'))
    assert analysis['report_sha256'] == sha256_file(report) and analysis['selection_uses_test'] is False
    for path in [report, OUTPUT/'audit.json', OUTPUT/'analysis_manifest.json', OUTPUT/'api_usage_summary.json', OUTPUT/'jobs.json']:
        artifacts[str(path)] = dict(sha256=sha256_file(path))
    for path in sorted((OUTPUT/'figures').glob('*')):
        if path.is_file(): artifacts[str(path)] = dict(sha256=sha256_file(path))
    now = datetime.now().astimezone().isoformat()
    atomic_json(OUTPUT/'final_manifest.json', dict(
        completed_at=now, status='complete_with_documented_infeasible',
        total_seed_jobs=438, successful_results=435, reused_results=72,
        successful_new_training=363, preprocessing_infeasible=3,
        resource_remeasurements=24, complete_three_seed_groups=145,
        main_results_unchanged=True, main_manifest_sha256=sha256_file(main_manifest),
        selection_uses_test=False, artifacts=artifacts))
    history = OUTPUT/'history/resume_state.before_completion.json'
    if not history.exists(): shutil.copy2(OUTPUT/'resume_state.json', history)
    previous_state.update(updated_at=now, status='complete_with_documented_infeasible',
        active_training=False, remaining=[], processes_at_checkpoint={},
        successful_results=435, successful_new_training=363, infeasible_jobs=3,
        completed_resource_measurements=24, final_manifest=str(OUTPUT/'final_manifest.json'))
    atomic_json(OUTPUT/'resume_state.json', previous_state)
    print(json.dumps(dict(verified_csv_files=len(expected), successful_results=435,
        infeasible=3, resource_measurements=24, main_results_unchanged=True)))


if __name__ == '__main__':
    main()
