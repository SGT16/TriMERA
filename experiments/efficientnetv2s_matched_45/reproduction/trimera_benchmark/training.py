from __future__ import annotations
import csv
import gc
import math
import os
import platform
import random
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from .activations import canonical_activation_name, adaptive_activation_parameter_rows
from .data import HOLDOUT_SEED, MEDMNIST_2D_DATASETS, TransformDataset, TransformSubset, build_transforms
from .metrics import classification_metrics
from .models import build_model, count_parameters
from .numerics import NumericalError, require_finite, save_model_snapshot, validate_model_state
from .reporting import append_csv, atomic_torch_save, write_json
ENGINE_VERSION = 'trimera_paper_refactor_v1'
RESUME_LIMITATION = 'Model, optimizer, scheduler, AMP scaler, Python/NumPy/CPU/CUDA RNG and DataLoader generator states are restored at completed epoch boundaries. Persistent worker augmentation RNG and in-flight prefetch states are not serialized; multi-worker resumed runs are not claimed bitwise identical.'

def seed_everything(seed: int, performance_mode: bool=False, cudnn_benchmark: bool=False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = not performance_mode
    torch.backends.cudnn.benchmark = cudnn_benchmark

def configure_runtime(args) -> None:
    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.tf32)
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    torch.backends.cudnn.deterministic = not bool(args.performance_mode)
    torch.set_float32_matmul_precision('high' if args.tf32 else 'highest')

def move_batch(x: torch.Tensor, y: torch.Tensor, device: torch.device, channels_last: bool):
    if channels_last and x.ndim == 4:
        x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
    else:
        x = x.to(device, non_blocking=True)
    return (x, y.to(device, non_blocking=True))

def seed_loader_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2 ** 32
    random.seed(worker_seed)
    np.random.seed(worker_seed)

def loader(dataset, args, shuffle: bool, batch_size: int | None=None, data_seed: int=0) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(data_seed))
    kwargs = dict(batch_size=batch_size or args.batch_size, shuffle=shuffle, num_workers=args.num_workers, pin_memory=torch.cuda.is_available(), generator=generator, worker_init_fn=seed_loader_worker)
    if args.num_workers > 0:
        kwargs.update(prefetch_factor=args.prefetch_factor, persistent_workers=True)
    return DataLoader(dataset, **kwargs)

def resolve_class_weight_mode(requested: str, dataset_name: str) -> str:
    if requested == 'auto':
        return 'balanced' if dataset_name in MEDMNIST_2D_DATASETS else 'none'
    return requested

def amp_context(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)

def evaluate_basic(model: nn.Module, data_loader: DataLoader, criterion, device: torch.device, amp: bool, channels_last: bool=False):
    model.eval()
    total_loss = 0.0
    labels = []
    predictions = []
    with torch.inference_mode():
        for x, y in data_loader:
            x, y = move_batch(x, y, device, channels_last)
            with amp_context(device, amp):
                logits = model(x)
                loss = criterion(logits, y)
            total_loss += loss.detach().item() * y.size(0)
            labels.append(y.cpu().numpy())
            predictions.append(logits.argmax(1).cpu().numpy())
    true = np.concatenate(labels)
    pred = np.concatenate(predictions)
    return (total_loss / len(data_loader.dataset), f1_score(true, pred, average='macro', zero_division=0), accuracy_score(true, pred))

def _predict_once(model: nn.Module, data_loader: DataLoader, criterion, device: torch.device, amp: bool, channels_last: bool=False):
    model.eval()
    losses = 0.0
    ys = []
    probs = []
    logits_rows = []
    if device.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode():
        for batch_index, (x, y) in enumerate(data_loader):
            x, y = move_batch(x, y, device, channels_last)
            require_finite(x, f'evaluation inputs, batch {batch_index}')
            with amp_context(device, amp):
                logits = model(x)
                loss = criterion(logits, y)
            logits_float = logits.float()
            require_finite(logits_float, f'evaluation logits, batch {batch_index}, amp={amp}')
            require_finite(loss, f'evaluation loss, batch {batch_index}, amp={amp}')
            probabilities = torch.softmax(logits_float, dim=1)
            require_finite(probabilities, f'evaluation probabilities, batch {batch_index}, amp={amp}')
            losses += loss.detach().item() * y.size(0)
            ys.append(y.cpu().numpy())
            logits_rows.append(logits_float.cpu().numpy())
            probs.append(probabilities.cpu().numpy())
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak_mb = torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == 'cuda' else 0.0
    return (np.concatenate(ys), np.concatenate(probs), np.concatenate(logits_rows), losses / len(data_loader.dataset), elapsed, peak_mb)

def predict(model: nn.Module, data_loader: DataLoader, criterion, device: torch.device, amp: bool, channels_last: bool=False, *, diagnostics: dict | None=None, diagnostic_path: Path | None=None):
    info = diagnostics if diagnostics is not None else {}
    info.update({'evaluation_precision_policy': 'amp_then_full_fp32_on_nonfinite_v1', 'evaluation_attempts': 0, 'evaluation_failed_attempt_time_sec': 0.0, 'evaluation_tf32': bool(torch.backends.cuda.matmul.allow_tf32) if device.type == 'cuda' else False, 'evaluation_cudnn_tf32': bool(torch.backends.cudnn.allow_tf32) if device.type == 'cuda' else False, 'errors': []})
    try:
        validate_model_state(model)
        for use_amp in [True, False] if amp else [False]:
            info['evaluation_attempts'] += 1
            info['evaluation_precision_used'] = 'amp_float16' if use_amp else 'float32'
            started = time.perf_counter()
            try:
                result = _predict_once(model, data_loader, criterion, device, use_amp, channels_last)
            except NumericalError as exc:
                info['evaluation_failed_attempt_time_sec'] += time.perf_counter() - started
                info['errors'].append(str(exc))
                if not use_amp:
                    raise
                print(f'NUMERICAL FALLBACK | {exc} | restarting complete evaluation in float32; weights unchanged', flush=True)
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                continue
            info['status'] = 'finite_evaluation_complete'
            return result
    except NumericalError as exc:
        info['status'] = 'numerical_failure'
        info['failure'] = str(exc)
        raise
    finally:
        if diagnostic_path is not None:
            write_json(diagnostic_path, info)

def balanced_weights(labels: np.ndarray, n_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    weights = len(labels) / np.maximum(n_classes * counts, 1.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)

def build_optimizer(model: nn.Module, args):
    decay, no_decay = ([], [])
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if parameter.ndim <= 1 or name.endswith('bias') else decay).append(parameter)
    groups = [{'params': decay, 'weight_decay': args.weight_decay}, {'params': no_decay, 'weight_decay': 0.0}]
    if args.optimizer == 'sgd':
        return torch.optim.SGD(groups, lr=args.learning_rate, momentum=args.momentum, nesterov=True)
    use_fused = bool(args.fused_optimizer and next(model.parameters()).is_cuda)
    if args.optimizer == 'adam':
        return torch.optim.Adam(groups, lr=args.learning_rate, fused=use_fused)
    return torch.optim.AdamW(groups, lr=args.learning_rate, fused=use_fused)

def resolve_image_size(args, dataset_name: str, native_size: int) -> int:
    if args.image_size > 0:
        return int(args.image_size)
    if dataset_name == 'imagenet100':
        return int(args.imagenet_size)
    if dataset_name in MEDMNIST_2D_DATASETS:
        return int(args.med_size)
    return int(native_size)

def resolve_batch_size(args, dataset_name: str) -> int:
    if dataset_name == 'imagenet100':
        return int(args.imagenet_batch_size)
    if dataset_name in MEDMNIST_2D_DATASETS:
        return int(args.med_batch_size)
    return int(args.batch_size)

def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple((cpu_tree(item) for item in value))
    return value

def rng_snapshot(train_loader, val_loader=None) -> dict:
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch_cpu': torch.get_rng_state(), 'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, 'train_loader': train_loader.generator.get_state(), 'val_loader': val_loader.generator.get_state() if val_loader is not None else None}

def restore_rng(state: dict, train_loader, val_loader=None) -> None:
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['torch_cuda'])
    train_loader.generator.set_state(state['train_loader'])
    if val_loader is not None and state['val_loader'] is not None:
        val_loader.generator.set_state(state['val_loader'])

def gradient_parameter_rows(model: nn.Module, epoch: int, amp_scale: float) -> list[dict]:
    rows = []
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        if gradient is None:
            continue
        gradient = gradient.detach()
        finite = bool(torch.isfinite(gradient).all().item())
        rows.append({'epoch': epoch, 'batch_index': 0, 'parameter': name, 'layer': name.rsplit('.', 1)[0], 'numel': parameter.numel(), 'gradient_l2': float(torch.linalg.vector_norm(gradient.double()).item()) if finite else None, 'gradient_abs_max': float(gradient.abs().max().item()) if finite else None, 'parameter_l2': float(torch.linalg.vector_norm(parameter.detach().double()).item()), 'gradient_finite': finite, 'amp_scale_before': amp_scale, 'gradient_scaling': 'unscaled', 'sampling': 'first_training_minibatch_per_epoch'})
    return rows

def checkpoint_payload(model, optimizer, scheduler, scaler, train_loader, val_loader, *, history, best_f1, best_epoch, best_state, esb, gradient_history, metadata, peak_training_mb, resume_events):
    return {'format_version': 1, 'engine_version': ENGINE_VERSION, 'purpose': 'epoch_resume', 'metadata': metadata, 'completed_epoch': int(history[-1]['epoch']) if history else 0, 'model': cpu_tree(model.state_dict()), 'optimizer': cpu_tree(optimizer.state_dict()), 'scheduler': scheduler.state_dict() if scheduler is not None else None, 'scaler': scaler.state_dict(), 'rng': rng_snapshot(train_loader, val_loader), 'history': history, 'best_f1': best_f1, 'best_epoch': best_epoch, 'best_state': cpu_tree(best_state), 'esb': esb, 'gradient_history': gradient_history, 'peak_training_mb': peak_training_mb, 'resume_events': resume_events, 'resume_limitation': RESUME_LIMITATION}

def release_accelerator_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

def clip_panel_gradients(model: nn.Module) -> float:
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads or any(g.is_sparse for g in grads):
        raise NumericalError('Missing or sparse gradients')
    norms = [torch.linalg.vector_norm(g.detach(), ord=2, dtype=torch.float64) for g in grads]
    norm = float(torch.linalg.vector_norm(torch.stack(norms), ord=2).item())
    if not math.isfinite(norm):
        raise NumericalError('Non-finite unscaled gradient norm')
    factor = min(1.0, 1.0 / (norm + 1e-6))
    with torch.no_grad():
        if factor < torch.finfo(torch.float32).tiny:
            for grad in grads:
                grad.copy_((grad.to(torch.float64) * factor).to(grad.dtype))
        elif factor < 1.0:
            for grad in grads:
                grad.mul_(factor)
    return norm

def train_one(args, bundle, model_name: str, activation: str, seed: int, fold_no: int, repeat_no: int, train_idx: np.ndarray | None, val_idx: np.ndarray | None, device: torch.device):
    release_accelerator_memory(device)
    effective_scope = 'all_layers' if model_name == 'PaperCNN' else args.activation_scope
    activation_name = canonical_activation_name(activation)
    activation_variant = activation_name
    study_seed_order = args.seed_order or args.seeds
    repeat_total = len(study_seed_order)
    if args.protocol in {'fixed', 'full_train'}:
        terminal_unit = f'Run {repeat_no}/{repeat_total} | seed={seed} | Fold 1/1'
    else:
        terminal_unit = f'Run {repeat_no}/{repeat_total} | seed={seed} | Fold {fold_no}/{args.k_folds}'
    unit_dir = args.protocol if args.protocol in {'fixed', 'full_train'} else f'fold_{fold_no}'
    dataset_fingerprint = bundle.metadata.get('dataset_fingerprint_sha256', 'unversioned')
    run_dir = Path(args.output_dir) / bundle.name / f'data_{dataset_fingerprint[:16]}' / model_name / effective_scope / activation_variant / f'seed_{seed}' / unit_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    done_path = run_dir / 'done.json'
    in_progress_path = run_dir / 'in_progress.json'
    checkpoint_path = run_dir / 'epoch_resume.pt'
    if done_path.exists() and (not args.rerun_done):
        in_progress_path.unlink(missing_ok=True)
        print(f'SKIP | {bundle.name} | {terminal_unit} | {model_name}-{activation_variant}-{effective_scope} | completed')
        return
    if done_path.exists():
        raise RuntimeError('Completed runs are immutable; use a distinct job directory instead of --rerun_done')
    if (run_dir / 'numerical_failure.json').exists():
        raise NumericalError(f'Previous numerical failure remains unresolved: {run_dir}; automatic retraining refused')
    if not checkpoint_path.exists() and any(((run_dir / name).exists() for name in ('history.json', 'evaluation_recovery.pt', 'final_weights.pt'))):
        raise RuntimeError(f'Incomplete evidence exists without an epoch checkpoint at {run_dir}; refusing silent restart')
    progress = {'status': 'restoring_checkpoint' if checkpoint_path.exists() else 'running_from_epoch_1', 'dataset': bundle.name, 'model': model_name, 'activation': activation_name, 'activation_variant': activation_variant, 'seed': seed, 'fold': fold_no, 'protocol': args.protocol, 'epochs_total': args.epochs, 'epochs_completed': 0, 'pid': os.getpid(), 'engine_version': ENGINE_VERSION, 'started_at': datetime.now().isoformat(timespec='seconds')}
    write_json(in_progress_path, progress)
    image_size = resolve_image_size(args, bundle.name, bundle.native_size)
    batch_size = resolve_batch_size(args, bundle.name)
    train_tf, eval_tf = build_transforms(bundle.name, image_size, bundle.in_channels, args.augmentation, args.normalization)
    if args.protocol == 'fixed':
        train_ds = TransformDataset(bundle.train, train_tf)
        val_ds = TransformDataset(bundle.val, eval_tf)
        training_labels = bundle.labels_train
        effective_seed = seed
    elif args.protocol == 'full_train':
        train_ds = TransformDataset(bundle.train_val, train_tf)
        val_ds = None
        training_labels = bundle.labels_train_val
        effective_seed = seed
    else:
        if train_idx is None or val_idx is None:
            raise ValueError('kfold protocol requires train and validation indices')
        train_ds = TransformSubset(bundle.train_val, train_idx, train_tf)
        val_ds = TransformSubset(bundle.train_val, val_idx, eval_tf)
        training_labels = bundle.labels_train_val[train_idx]
        effective_seed = seed + fold_no * 1009
    test_ds = TransformDataset(bundle.test, eval_tf) if args.protocol == 'full_train' else None
    validation_count = len(val_ds) if val_ds is not None else 0
    test_count_display = len(test_ds) if test_ds is not None else 'sealed'
    print(f'Counts | {bundle.name} | {terminal_unit} | train={len(train_ds)} | validation={validation_count} | test={test_count_display}')
    print(f'Augmentation | profile={args.augmentation} | before={len(train_ds)} | after={len(train_ds)} | online_count_unchanged=true')
    print(f'Normalization | profile={args.normalization} | image_size={image_size} | batch_size={batch_size}')
    model_seed = effective_seed
    data_seed = effective_seed
    train_loader = loader(train_ds, args, True, batch_size, data_seed=data_seed)
    val_loader = loader(val_ds, args, False, batch_size, data_seed=data_seed + 1) if val_ds is not None else None
    seed_everything(effective_seed, args.performance_mode, args.cudnn_benchmark)
    small_input_stem = args.small_input_stem == 'always' or (args.small_input_stem == 'auto' and image_size <= 64)
    model = build_model(model_name, bundle.in_channels, len(bundle.class_names), activation, activation_scope=args.activation_scope, activation_sharing=args.activation_sharing, pretrained=not args.no_pretrained, small_input_stem=small_input_stem).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    class_weight_mode = resolve_class_weight_mode(args.class_weight, bundle.name)
    weights = balanced_weights(training_labels, len(bundle.class_names), device) if class_weight_mode == 'balanced' else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_learning_rate) if args.scheduler == 'cosine' else None
    amp = device.type == 'cuda' and (not args.no_amp)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    uses_validation = val_loader is not None
    best_f1, best_epoch, best_state, esb, history = (-math.inf if uses_validation else None, 0, None, 0, [])
    gradient_history = []
    resume_events = []
    previous_peak_mb = 0.0
    checkpoint_metadata = {'experiment_id': getattr(args, 'experiment_id', 'unversioned'), 'code_sha256': getattr(args, 'code_sha256', 'unversioned'), 'dataset_fingerprint_sha256': dataset_fingerprint, 'dataset': bundle.name, 'model': model_name, 'activation_variant': activation_variant, 'seed': seed, 'fold': fold_no, 'protocol': args.protocol, 'epochs': args.epochs}
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if saved.get('metadata') != checkpoint_metadata or saved.get('engine_version') != ENGINE_VERSION:
            raise RuntimeError('Checkpoint scientific identity does not match the requested run')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        if scheduler is not None:
            scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler'])
        history = saved['history']
        best_f1, best_epoch, best_state, esb = (saved['best_f1'], saved['best_epoch'], saved['best_state'], saved['esb'])
        gradient_history = saved.get('gradient_history', [])
        previous_peak_mb = float(saved.get('peak_training_mb', 0.0))
        resume_events = saved.get('resume_events', []) + [{'at': datetime.now().isoformat(timespec='seconds'), 'after_epoch': saved['completed_epoch'], 'num_workers': args.num_workers, 'bitwise_equivalence_claimed': False, 'limitation': RESUME_LIMITATION}]
        restore_rng(saved['rng'], train_loader, val_loader)
        del saved
        write_json(run_dir / 'history.json', history)
        if args.gradient_log:
            write_json(run_dir / 'gradient_norms.json', gradient_history)
        print(f'RESUME | {bundle.name} | {terminal_unit} | {model_name}-{activation_variant} | completed_epoch={len(history)} | {RESUME_LIMITATION}', flush=True)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(history) + 1, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        running = 0.0
        amp_skipped_steps = 0
        for batch_index, (x, y) in enumerate(train_loader):
            x, y = move_batch(x, y, device, args.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device, amp):
                logits = model(x)
                loss = criterion(logits, y)
            if not torch.isfinite(loss).item():
                failure = {'phase': 'training', 'epoch': epoch, 'batch_index': batch_index, 'amp_scale': scaler.get_scale(), 'reason': 'non-finite training loss'}
                write_json(run_dir / 'numerical_failure.json', failure)
                save_model_snapshot(run_dir / 'numerical_failure.pt', model, failure)
                raise NumericalError(f'Non-finite training loss at epoch {epoch}; diagnostic weights preserved')
            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            if amp:
                raise NumericalError('This panel requires FP32 training with AMP disabled')
            scaler.unscale_(optimizer)
            if args.gradient_log and batch_index == 0:
                gradient_history.extend(gradient_parameter_rows(model, epoch, scale_before))
            clip_panel_gradients(model)
            scaler.step(optimizer)
            scaler.update()
            amp_skipped_steps += int(scaler.get_scale() < scale_before)
            running += loss.detach().item() * y.size(0)
        try:
            validate_model_state(model)
        except NumericalError as exc:
            failure = {'phase': 'epoch_end', 'epoch': epoch, 'reason': str(exc)}
            write_json(run_dir / 'numerical_failure.json', failure)
            save_model_snapshot(run_dir / 'numerical_failure.pt', model, failure)
            raise
        if uses_validation:
            val_loss, val_f1, val_acc = evaluate_basic(model, val_loader, criterion, device, amp, args.channels_last)
        else:
            val_loss, val_f1, val_acc = (None, None, None)
        improved = bool(uses_validation and val_f1 > best_f1 + args.min_delta)
        if improved:
            best_f1, best_epoch, esb = (val_f1, epoch, 0)
            if args.best_state_device == 'cpu':
                best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            else:
                best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        elif uses_validation:
            esb += 1
        else:
            best_epoch = epoch
        parameter_snapshot = {}
        epoch_time = time.perf_counter() - epoch_started
        record = {'epoch': epoch, 'train_loss': running / len(train_ds), 'val_f1': val_f1, 'acc': val_acc, 'loss': val_loss, 'time_sec': epoch_time, 'esb': esb, 'best': best_f1, 'learning_rate': optimizer.param_groups[0]['lr'], 'amp_scale_end': scaler.get_scale(), 'amp_skipped_steps': amp_skipped_steps, **parameter_snapshot}
        history.append(record)
        if scheduler is not None:
            scheduler.step()
        checkpoint_started = time.perf_counter()
        current_peak_mb = max(previous_peak_mb, torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == 'cuda' else 0.0)
        atomic_torch_save(checkpoint_path, checkpoint_payload(model, optimizer, scheduler, scaler, train_loader, val_loader, history=history, best_f1=best_f1, best_epoch=best_epoch, best_state=best_state, esb=esb, gradient_history=gradient_history, metadata=checkpoint_metadata, peak_training_mb=current_peak_mb, resume_events=resume_events))
        checkpoint_time = time.perf_counter() - checkpoint_started
        write_json(run_dir / 'history.json', history)
        if args.gradient_log:
            write_json(run_dir / 'gradient_norms.json', gradient_history)
        progress.update(status='training', epochs_completed=epoch, epoch=epoch, updated_at=datetime.now().isoformat(timespec='seconds'), last_epoch_sec=epoch_time, checkpoint_write_sec=checkpoint_time, resume_count=len(resume_events), remaining_epochs=args.epochs - epoch, remaining_training_sec=(args.epochs - epoch) * float(np.mean([r['time_sec'] for r in history[-5:]])))
        write_json(in_progress_path, progress)
        if uses_validation:
            print(f'{epoch:03d}/{args.epochs:03d} | {bundle.name} | {terminal_unit} | {model_name}-{activation_variant}-{effective_scope} | val_f1={val_f1:.4f} | acc={val_acc:.4f} | loss={val_loss:.4f} | time={epoch_time:.1f}s | esb={esb} | best={best_f1:.4f}', flush=True)
        else:
            print(f"{epoch:03d}/{args.epochs:03d} | {bundle.name} | {terminal_unit} | {model_name}-{activation_variant}-{effective_scope} | val_f1=NA | acc=NA | loss={record['train_loss']:.4f} | time={epoch_time:.1f}s | esb=0 | best=NA", flush=True)
        if args.pause_file and Path(args.pause_file).exists():
            progress.update(status='paused', pause_reason='explicit_pause_file_after_epoch_checkpoint')
            write_json(in_progress_path, progress)
            print(f'PAUSED | epoch={epoch} | checkpoint={checkpoint_path}', flush=True)
            raise SystemExit(75)
        if uses_validation and args.patience > 0 and (epoch >= args.min_epochs) and (esb >= args.patience):
            break
    train_time = float(sum((float(item['time_sec']) for item in history)))
    peak_training_mb = max(previous_peak_mb, torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == 'cuda' else 0.0)
    if uses_validation:
        if best_state is None:
            raise RuntimeError('No best model was selected in this run.')
        model.load_state_dict(best_state)
        del best_state
    recovery_metadata = {'dataset': bundle.name, 'dataset_fingerprint_sha256': dataset_fingerprint, 'model': model_name, 'activation': activation_name, 'activation_variant': activation_variant, 'activation_scope': effective_scope, 'seed': seed, 'fold': fold_no, 'protocol': args.protocol, 'epochs_run': len(history), 'best_epoch': best_epoch, 'experiment_id': getattr(args, 'experiment_id', 'unversioned'), 'code_sha256': getattr(args, 'code_sha256', 'unversioned'), 'configuration': vars(args), 'history': history, 'engine_version': ENGINE_VERSION, 'resume_events': resume_events, 'resume_limitation': RESUME_LIMITATION}
    atomic_torch_save(run_dir / 'final_weights.pt', {'format_version': 1, 'purpose': 'final_evaluation_and_mechanistic_analysis', 'metadata': recovery_metadata, 'state_dict': cpu_tree(model.state_dict())})
    progress.update(status='evaluating', epochs_completed=len(history))
    write_json(in_progress_path, progress)
    del optimizer, scaler, train_loader
    if scheduler is not None:
        del scheduler
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    evaluate_official_test = args.protocol == 'full_train'
    evaluation_split = 'test' if evaluate_official_test else 'validation'
    if evaluate_official_test:
        if test_ds is None:
            raise RuntimeError('Confirmatory full_train requires the official test dataset')
        evaluation_ds = test_ds
        evaluation_loader = loader(evaluation_ds, args, False, batch_size, data_seed=data_seed + 2)
    else:
        if val_loader is None or val_ds is None:
            raise RuntimeError('A sealed selection run requires a validation split')
        evaluation_ds = val_ds
        evaluation_loader = val_loader
    evaluation_diagnostics = {}
    y_true, probs, logits, evaluation_loss, inference_time, peak_mb = predict(model, evaluation_loader, criterion, device, amp, args.channels_last, diagnostics=evaluation_diagnostics, diagnostic_path=run_dir / 'evaluation_numerics.json')
    if val_loader is not None:
        del val_loader
    metrics, per_class, cm = classification_metrics(y_true, probs, bundle.class_names, logits=logits)
    total_params, trainable_params = count_parameters(model)
    epoch_times = [float(item['time_sec']) for item in history]
    mean_epoch_time = float(np.mean(epoch_times))
    sd_epoch_time = float(np.std(epoch_times, ddof=1)) if len(epoch_times) > 1 else 0.0
    np.savez_compressed(run_dir / f'{evaluation_split}_predictions.npz', y_true=y_true, probabilities=probs, logits=logits)
    with (run_dir / f'{evaluation_split}_per_class_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(per_class[0]))
        w.writeheader()
        w.writerows(per_class)
    adaptive_rows = adaptive_activation_parameter_rows(model)
    if adaptive_rows:
        adaptive_fields = sorted(set().union(*(item.keys() for item in adaptive_rows)))
        with (run_dir / 'adaptive_activation_parameters.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=adaptive_fields)
            w.writeheader()
            w.writerows(adaptive_rows)
    if gradient_history:
        with (run_dir / 'gradient_norms.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(gradient_history[0]))
            w.writeheader()
            w.writerows(gradient_history)
    row = {'timestamp': datetime.now().isoformat(timespec='seconds'), 'dataset': bundle.name, 'source': bundle.source, 'model': model_name, 'activation_scope': effective_scope, 'activation': activation_name, 'activation_variant': activation_variant, 'experiment_id': getattr(args, 'experiment_id', 'unversioned'), 'engine_version': ENGINE_VERSION, 'study_stage': 'post_confirmatory_major_revision', 'activation_sharing': args.activation_sharing, 'gradient_logging': 'first_minibatch_per_epoch_unscaled' if args.gradient_log else 'disabled', 'amp_skipped_steps_total': sum((item.get('amp_skipped_steps', 0) for item in history)), 'resume_count': len(resume_events), 'resume_limitation': RESUME_LIMITATION, 'code_sha256': getattr(args, 'code_sha256', 'unversioned'), 'git_commit': getattr(args, 'git_commit', 'unavailable'), 'protocol': args.protocol, 'split_seed': HOLDOUT_SEED if args.protocol == 'fixed' else seed if args.protocol == 'kfold' else '', 'training_seed': effective_seed, 'model_seed': model_seed, 'data_seed': data_seed, 'repeat': repeat_no, 'seed': seed, 'fold': fold_no, 'pretrained': model_name != 'PaperCNN' and (not args.no_pretrained), 'weight_initialization': 'he_random' if model_name == 'PaperCNN' else 'imagenet' if not args.no_pretrained else 'random', 'epochs_run': len(history), 'best_epoch': best_epoch, 'best_validation_f1': best_f1 if uses_validation else '', 'selection_policy': 'best_validation_macro_f1' if uses_validation else 'fixed_budget_final_epoch', 'evaluation_split': evaluation_split, f'{evaluation_split}_loss': evaluation_loss, 'nll_source': 'stable_logits_float64', **{key: value for key, value in evaluation_diagnostics.items() if key.startswith('evaluation_')}, **{f'{evaluation_split}_{k}': v for k, v in metrics.items()}, 'mean_epoch_time_sec': mean_epoch_time, 'sd_epoch_time_sec': sd_epoch_time, 'train_time_sec': train_time, 'inference_time_sec': inference_time, 'inference_ms_per_image': inference_time * 1000 / len(evaluation_ds), 'throughput_images_sec': len(evaluation_ds) / inference_time, 'peak_training_gpu_memory_mb': peak_training_mb, 'peak_inference_gpu_memory_mb': peak_mb, 'total_parameters': total_params, 'trainable_parameters': trainable_params, 'augmentation': args.augmentation, 'normalization': args.normalization, 'class_weight_requested': args.class_weight, 'class_weight': class_weight_mode, 'loss_name': 'cross_entropy', 'evaluation_loss_weighting': class_weight_mode, f'{evaluation_split}_loss_weighting': class_weight_mode, 'stem_type': getattr(model, 'stem_type', 'model_default'), 'activation_site_policy': getattr(model, 'activation_site_policy', 'model_default'), 'train_count_before_aug': len(train_ds), 'train_count_after_aug': len(train_ds), 'optimizer': args.optimizer, 'scheduler': args.scheduler, 'learning_rate_initial': args.learning_rate, 'learning_rate_final': history[-1]['learning_rate'], 'weight_decay': args.weight_decay, 'fused_optimizer': args.fused_optimizer, 'best_state_device': args.best_state_device, 'performance_mode': args.performance_mode, 'tf32': args.tf32, 'cudnn_benchmark': args.cudnn_benchmark, 'channels_last': args.channels_last, 'validation_count': validation_count, 'test_count': len(test_ds) if test_ds is not None else 'sealed', 'image_size': image_size, 'batch_size': batch_size, 'dataset_fingerprint_sha256': dataset_fingerprint, 'python_version': getattr(args, 'runtime_metadata', {}).get('python_version', platform.python_version()), 'torch_version': getattr(args, 'runtime_metadata', {}).get('torch_version', torch.__version__), 'torchvision_version': getattr(args, 'runtime_metadata', {}).get('torchvision_version', 'unavailable'), 'cuda_version': getattr(args, 'runtime_metadata', {}).get('cuda_runtime_version', torch.version.cuda), 'cudnn_version': getattr(args, 'runtime_metadata', {}).get('cudnn_version', torch.backends.cudnn.version()), 'gpu_model': getattr(args, 'runtime_metadata', {}).get('gpu_model', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'), 'prelu_parameterization': 'scalar_shared' if canonical_activation_name(activation_name).lower().replace('-', '') == 'prelu' else '', 'status': 'revision_done' if evaluate_official_test else 'selection_done_test_sealed'}
    append_csv(Path(args.output_dir) / 'results.csv', row)
    write_json(done_path, row)
    in_progress_path.unlink(missing_ok=True)
    label = 'TEST' if evaluate_official_test else 'VALIDATION'
    print(f"{label} | {bundle.name} | {terminal_unit} | {model_name}-{activation_variant}-{effective_scope} | {evaluation_split}_f1={metrics['f1_macro']:.4f} | acc={metrics['accuracy']:.4f} | error={metrics['error_rate_percent']:.2f}% | auc={metrics['roc_auc_macro_ovr']:.4f} | ece={metrics['ece_15']:.4f}")
    del model, criterion, evaluation_loader
    release_accelerator_memory(device)
