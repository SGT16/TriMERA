from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import torch
from .activations import ACTIVATIONS, canonical_activation_name
from .data import dataset_manifest, load_bundle
from .reporting import write_json
from .training import NumericalError, configure_runtime, train_one
ROOT = Path(__file__).resolve().parents[1]

def configuration(argv=None):
    protocol = json.loads((ROOT / 'configs/protocol.json').read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=protocol['datasets'])
    parser.add_argument('--model', required=True, choices=protocol['models'])
    parser.add_argument('--activation', default='TriMERA', choices=(*ACTIVATIONS, 'SiLU'))
    parser.add_argument('--seed', required=True, type=int, choices=protocol['seeds'])
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--output-dir', default='outputs')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--download', action='store_true', help='Allow upstream dataset downloads; data are not bundled.')
    parser.add_argument('--pause-file', default='', help='Checkpoint and exit 75 at an epoch boundary when this file exists.')
    parser.add_argument('--reference-manifest', default='', help='Compare dataset fields against a saved reference manifest if the fingerprint differs.')
    parser.add_argument('--dry-run', action='store_true', help='Print configuration without loading data, writing files, or training.')
    args = parser.parse_args(argv)
    args.activation = canonical_activation_name(args.activation)
    args.seed_order = protocol['seeds']
    args.seeds = [args.seed]
    fixed = dict(epochs=100, patience=0, min_epochs=0, protocol='full_train', k_folds=5, activation_scope='full_backbone', activation_sharing='site', no_pretrained=True, batch_size=64 if args.dataset == 'imagenet100' else 128, med_batch_size=128, imagenet_batch_size=64, num_workers=4, prefetch_factor=4, optimizer='adamw', learning_rate=0.001, weight_decay=0.0001, momentum=0.9, fused_optimizer=True, scheduler='cosine', min_learning_rate=1e-06, min_delta=0.0, med_size=64, imagenet_size=160, image_size=0, augmentation='standard', normalization='dataset', small_input_stem='auto', class_weight='none' if args.dataset == 'imagenet100' else 'auto', no_amp=False, best_state_device='cpu', performance_mode=False, tf32=True, cudnn_benchmark=True, channels_last=False, gradient_log=True, rerun_done=False)
    for name, value in fixed.items():
        setattr(args, name, value)
    return (args, protocol)

def source_identity():
    files = sorted((ROOT / 'trimera_benchmark').glob('*.py')) + [ROOT / 'configs/protocol.json']
    hashes = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return (digest, hashes)

def manifest_differences(reference, actual, prefix=''):
    if isinstance(reference, dict) and isinstance(actual, dict):
        differences = []
        for key in sorted(reference.keys() | actual.keys()):
            name = f'{prefix}.{key}' if prefix else key
            if key not in reference:
                differences.append(f'{name}: only in current manifest')
            elif key not in actual:
                differences.append(f'{name}: only in reference manifest')
            else:
                differences.extend(manifest_differences(reference[key], actual[key], name))
        return differences
    if reference == actual:
        return []
    def display(value):
        text = json.dumps(value, ensure_ascii=True, sort_keys=True)
        return text if len(text) <= 240 else text[:237] + '...'
    return [f'{prefix}: reference={display(reference)} current={display(actual)}']

def main(argv=None):
    args, protocol = configuration(argv)
    if args.dry_run:
        print(json.dumps(vars(args), indent=2))
        return
    if args.device == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError('CUDA was requested but is unavailable.')
    if not args.download:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['HF_DATASETS_OFFLINE'] = '1'
    bundle = load_bundle(args.dataset, args.data_dir, args.med_size, download=args.download)
    manifest = dataset_manifest(bundle)
    expected = protocol['datasets'][args.dataset]
    if manifest['dataset_fingerprint_sha256'] != expected['dataset_fingerprint_sha256']:
        message = 'Dataset fingerprint differs from the recorded protocol. Expected: ' + expected['dataset_fingerprint_sha256'] + '; current: ' + manifest['dataset_fingerprint_sha256'] + '.'
        if args.reference_manifest:
            reference = json.loads(Path(args.reference_manifest).read_text(encoding='utf-8'))
            if reference.get('dataset_fingerprint_sha256') != expected['dataset_fingerprint_sha256']:
                raise ValueError('The supplied reference manifest does not match the protocol fingerprint.')
            differences = manifest_differences(reference, manifest)
            message += '\nManifest field differences:\n' + '\n'.join(differences or ['No field differences found.'])
        else:
            message += ' Pass --reference-manifest with the recorded manifest to inspect field differences.'
        raise RuntimeError(message)
    if len(bundle.train_val) != expected['train_count'] or len(bundle.test) != expected['test_count']:
        raise RuntimeError('Dataset split counts differ from the recorded protocol.')
    args.code_sha256, source_hashes = source_identity()
    config = vars(args).copy()
    identity_config = {key: value for key, value in config.items() if key not in {'output_dir', 'data_dir', 'pause_file', 'dry_run', 'download', 'reference_manifest'}}
    args.experiment_id = hashlib.sha256(json.dumps(identity_config, sort_keys=True).encode()).hexdigest()[:16]
    args.git_commit = 'release-source-hash-recorded'
    args.runtime_metadata = dict(python_version=platform.python_version(), torch_version=torch.__version__, torchvision_version=importlib.metadata.version('torchvision'), cuda_runtime_version=torch.version.cuda, gpu_model=torch.cuda.get_device_name(0) if args.device == 'cuda' else 'none')
    args.output_dir = str(Path(args.output_dir) / ('exp_' + args.experiment_id))
    write_json(Path(args.output_dir) / 'experiment_identity.json', dict(experiment_id=args.experiment_id, code_sha256=args.code_sha256, source_hashes=source_hashes, config=identity_config, runtime=args.runtime_metadata, note='Reproduction with the filtered release engine; not the original result-generating source identity.'))
    write_json(Path(args.output_dir) / 'dataset_manifest.json', manifest)
    configure_runtime(args)
    train_one(args, bundle, args.model, args.activation, args.seed, 1, args.seed_order.index(args.seed) + 1, None, None, torch.device(args.device))
if __name__ == '__main__':
    try:
        main()
    except NumericalError as exc:
        print(f'Numerical failure: {exc}', file=sys.stderr)
        raise SystemExit(65)
