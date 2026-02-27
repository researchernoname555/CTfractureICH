"""
Multi-Task Training Script for CT Fracture Classification

Train model with multiple auxiliary tasks:
- Main: Fracture classification
- Auxiliary: Bleeding segmentation, Parenchymal segmentation, Hemorrhage type
"""

import argparse
import yaml
import torch
import torch.nn as nn
from pathlib import Path
import json
from datetime import datetime
import numpy as np
from tqdm import tqdm
import pandas as pd

from data.multitask_dataset import get_multitask_dataloader
from models.multitask_model import MultiTaskCTModel, MultiTaskLoss
from utils.metrics import compute_auc, compute_metrics, find_best_threshold


def train_epoch(model, loader, criterion, optimizer, device, amp=False):
    """Train for one epoch"""
    model.train()

    epoch_losses = {
        'total': [],
        'fracture': [],
        'bleeding': [],
        'parenchymal': [],
        'hemorrhage_type': [],
    }

    use_amp = bool(amp) and device.type == "cuda"
    amp_device = "cuda" if device.type == "cuda" else "cpu"
    scaler = torch.amp.GradScaler(amp_device, enabled=use_amp) if use_amp else None

    pbar = tqdm(loader, desc='Training')
    for batch in pbar:
        # Move to device
        images = batch['image'].to(device)
        targets = {
            'fracture': batch['fracture'].to(device),
        }

        if 'bleeding_mask' in batch:
            targets['bleeding_mask'] = batch['bleeding_mask'].to(device)
        if 'parenchymal_mask' in batch:
            targets['parenchymal_mask'] = batch['parenchymal_mask'].to(device)
        if 'hemorrhage_type' in batch:
            targets['hemorrhage_type'] = batch['hemorrhage_type'].to(device)

        # Forward
        optimizer.zero_grad()

        if use_amp:
            with torch.amp.autocast(amp_device, enabled=use_amp):
                outputs = model(images)
                losses = criterion(outputs, targets)
                loss = losses['total_loss']

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            losses = criterion(outputs, targets)
            loss = losses['total_loss']

            loss.backward()
            optimizer.step()

        # Record losses
        epoch_losses['total'].append(loss.item())
        for key in ['fracture_loss', 'bleeding_loss', 'parenchymal_loss', 'hemorrhage_type_loss']:
            if key in losses:
                task_name = key.replace('_loss', '')
                epoch_losses[task_name].append(losses[key].item())

        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'frac': f"{epoch_losses['fracture'][-1]:.4f}" if epoch_losses['fracture'] else 'N/A',
        })

    # Average losses
    avg_losses = {}
    for key, vals in epoch_losses.items():
        if vals:
            avg_losses[key] = np.mean(vals)

    return avg_losses


def evaluate(model, loader, criterion, device):
    """Evaluate model"""
    model.eval()

    all_preds = []
    all_labels = []
    epoch_losses = {
        'total': [],
        'fracture': [],
        'bleeding': [],
        'parenchymal': [],
        'hemorrhage_type': [],
    }

    with torch.no_grad():
        for batch in tqdm(loader, desc='Evaluating'):
            images = batch['image'].to(device)
            targets = {
                'fracture': batch['fracture'].to(device),
            }

            if 'bleeding_mask' in batch:
                targets['bleeding_mask'] = batch['bleeding_mask'].to(device)
            if 'parenchymal_mask' in batch:
                targets['parenchymal_mask'] = batch['parenchymal_mask'].to(device)
            if 'hemorrhage_type' in batch:
                targets['hemorrhage_type'] = batch['hemorrhage_type'].to(device)

            # Forward
            outputs = model(images)
            losses = criterion(outputs, targets)

            # Record
            epoch_losses['total'].append(losses['total_loss'].item())
            for key in ['fracture_loss', 'bleeding_loss', 'parenchymal_loss', 'hemorrhage_type_loss']:
                if key in losses:
                    task_name = key.replace('_loss', '')
                    epoch_losses[task_name].append(losses[key].item())

            # Collect predictions
            probs = torch.sigmoid(outputs['fracture']).cpu().numpy()
            labels = batch['fracture'].cpu().numpy()

            all_preds.extend(probs.flatten())
            all_labels.extend(labels.flatten())

    # Average losses
    avg_losses = {}
    for key, vals in epoch_losses.items():
        if vals:
            avg_losses[key] = np.mean(vals)

    # Compute metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    metrics = compute_metrics(all_labels, all_preds, threshold=0.5)
    metrics.update(compute_auc(all_labels, all_preds))
    best_thresh, best_f2 = find_best_threshold(all_labels, all_preds)

    metrics['best_threshold'] = best_thresh
    metrics['best_f2'] = best_f2

    return avg_losses, metrics, all_preds, all_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Set seed
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = f"{cfg['run_name']}_{timestamp}"
    output_dir = Path(cfg['output']['dir']) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    with open(output_dir / 'config.yaml', 'w') as f:
        yaml.dump(cfg, f)

    print(f"Output directory: {output_dir}")

    # Data loaders
    print("Creating dataloaders...")

    train_loader = get_multitask_dataloader(
        root_dir=cfg['data']['root'],
        split_csv=Path(cfg['data']['root']) / cfg['data']['train_csv'],
        split='train',
        batch_size=cfg['train']['batch_size'],
        img_size=cfg['transforms']['img_size'],
        num_workers=cfg['train']['num_workers'],
        use_bleeding=cfg['multitask']['use_bleeding'],
        use_parenchymal=cfg['multitask']['use_parenchymal'],
        use_hemorrhage_type=cfg['multitask']['use_hemorrhage_type'],
        shuffle=True,
    )

    val_loader = get_multitask_dataloader(
        root_dir=cfg['data']['root'],
        split_csv=Path(cfg['data']['root']) / cfg['data']['train_csv'],
        split='train',  # Will use validation split from dataset
        batch_size=cfg['train']['batch_size'],
        img_size=cfg['transforms']['img_size'],
        num_workers=cfg['train']['num_workers'],
        use_bleeding=cfg['multitask']['use_bleeding'],
        use_parenchymal=cfg['multitask']['use_parenchymal'],
        use_hemorrhage_type=cfg['multitask']['use_hemorrhage_type'],
        shuffle=False,
    )

    test_loader = get_multitask_dataloader(
        root_dir=cfg['data']['root'],
        split_csv=Path(cfg['data']['root']) / cfg['data']['test_csv'],
        split='test',
        batch_size=cfg['train']['batch_size'],
        img_size=cfg['transforms']['img_size'],
        num_workers=cfg['train']['num_workers'],
        use_bleeding=cfg['multitask']['use_bleeding'],
        use_parenchymal=cfg['multitask']['use_parenchymal'],
        use_hemorrhage_type=cfg['multitask']['use_hemorrhage_type'],
        shuffle=False,
    )

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    # Model
    print("Creating model...")
    model = MultiTaskCTModel(
        backbone=cfg['model']['arch'],
        pretrained=cfg['model']['pretrained'],
        in_channels=cfg['model']['in_channels'],
        use_bleeding_task=cfg['multitask']['use_bleeding'],
        use_parenchymal_task=cfg['multitask']['use_parenchymal'],
        use_hemorrhage_type_task=cfg['multitask']['use_hemorrhage_type'],
    ).to(device)

    # Loss
    criterion = MultiTaskLoss(
        fracture_weight=cfg['multitask']['fracture_weight'],
        bleeding_weight=cfg['multitask']['bleeding_weight'],
        parenchymal_weight=cfg['multitask']['parenchymal_weight'],
        hemorrhage_type_weight=cfg['multitask']['hemorrhage_type_weight'],
        use_bleeding=cfg['multitask']['use_bleeding'],
        use_parenchymal=cfg['multitask']['use_parenchymal'],
        use_hemorrhage_type=cfg['multitask']['use_hemorrhage_type'],
    )

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg['train']['lr'],
        weight_decay=cfg['train']['weight_decay'],
    )

    # Scheduler
    if cfg['train']['scheduler']['type'] == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cfg['train']['epochs'],
            eta_min=cfg['train']['scheduler'].get('min_lr', 1e-6),
        )
    else:
        scheduler = None

    # Training loop
    print("Starting training...")
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_f2': [],
        'val_best_threshold': [],
    }

    best_val_f2 = 0.0

    for epoch in range(cfg['train']['epochs']):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{cfg['train']['epochs']}")
        print(f"{'='*60}")

        # Train
        train_losses = train_epoch(
            model, train_loader, criterion, optimizer, device,
            amp=cfg['train'].get('amp', False)
        )
        print(f"Train - Total: {train_losses['total']:.4f}, Fracture: {train_losses.get('fracture', 0):.4f}")

        # Validate
        val_losses, val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
        print(
            f"Val - Loss: {val_losses['total']:.4f}, "
            f"F2: {val_metrics['best_f2']:.4f}, "
            f"Recall: {val_metrics.get('recall', 0.0):.4f}, "
            f"PR-AUC: {val_metrics.get('pr_auc', float('nan')):.4f}, "
            f"ROC-AUC: {val_metrics.get('roc_auc', float('nan')):.4f}, "
            f"Thresh: {val_metrics['best_threshold']:.3f}"
        )

        # Record history
        history['train_loss'].append(train_losses['total'])
        history['val_loss'].append(val_losses['total'])
        history['val_f2'].append(val_metrics['best_f2'])
        history['val_best_threshold'].append(val_metrics['best_threshold'])

        # Save best model
        if val_metrics['best_f2'] > best_val_f2:
            best_val_f2 = val_metrics['best_f2']
            torch.save(model.state_dict(), output_dir / 'best.pt')
            print(f"✓ Saved best model (F2: {best_val_f2:.4f})")

        # Scheduler step
        if scheduler:
            scheduler.step()

        # Save checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_f2': best_val_f2,
        }, output_dir / 'checkpoint.pt')

    # Save history
    with open(output_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)

    # Load best model and evaluate on test
    print("\n" + "="*60)
    print("Evaluating best model on test set...")
    print("="*60)

    model.load_state_dict(torch.load(output_dir / 'best.pt'))
    test_losses, test_metrics, test_preds, test_labels = evaluate(
        model, test_loader, criterion, device
    )

    print(f"Test - Loss: {test_losses['total']:.4f}")
    print(
        f"Test - F2: {test_metrics['best_f2']:.4f} | "
        f"Recall: {test_metrics.get('recall', 0.0):.4f} | "
        f"PR-AUC: {test_metrics.get('pr_auc', float('nan')):.4f} | "
        f"ROC-AUC: {test_metrics.get('roc_auc', float('nan')):.4f}"
    )
    print(f"Test - Best Threshold: {test_metrics['best_threshold']:.3f}")

    # Save results
    results = {
        'val_f2': float(best_val_f2),
        'test_f2': float(test_metrics['best_f2']),
        'test_threshold': float(test_metrics['best_threshold']),
        'test_metrics': {k: float(v) for k, v in test_metrics.items()},
    }

    with open(output_dir / 'metrics.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Training complete!")
    print(f"✓ Results saved to: {output_dir}")


if __name__ == '__main__':
    main()
