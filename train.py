"""CASPER Model Training Script"""

import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import wandb
import time
import logging
import numpy as np
from tqdm import tqdm
import gc
import os
import platform
import psutil
import signal
import sys

from model import WRFUNet, create_adaptive_model
from data_loader import create_data_loaders

# Set up multiprocessing for Windows
if platform.system() == 'Windows':
    import multiprocessing
    multiprocessing.set_start_method('spawn', force=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


class Trainer:
    def __init__(self, model, config, device, data_loaders):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.data_loaders = data_loaders
        self.epoch = 0
        self.best_val_loss = float('inf')
        self.global_step = 0
        
        # Get dataset reference for stats
        self.dataset = data_loaders.get('dataset', None)
        
        # Gradient accumulation settings
        self.gradient_accumulation_steps = config['training'].get('gradient_accumulation_steps', 1)
        
        # Setup optimization
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        # Setup scheduler
        self.scheduler = self._setup_scheduler()
        
        # Mixed precision training
        self.use_amp = config['training']['optimization']['mixed_precision']
        if self.use_amp and device.type == 'cuda':
            self.scaler = torch.cuda.amp.GradScaler()
            logger.info("Mixed precision training enabled")
        
        # Setup paths
        self.checkpoint_dir = Path(config['training']['checkpoint']['path'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Performance monitoring
        self.data_load_times = []
        self.gpu_compute_times = []
        self.batch_times = []
        
        # Register cleanup handler
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle interrupt signals gracefully"""
        logger.info("\nReceived interrupt signal. Cleaning up...")
        self.cleanup()
        sys.exit(0)
    
    def _setup_scheduler(self):
        config = self.config['training']['scheduler']
        if config['type'] == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config['training']['num_epochs'],
                eta_min=config['min_lr']
            )
        return None
    
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        total_mse = 0
        total_gradient = 0
        total_multiscale = 0
        total_patch = 0
        total_mbc = 0
        num_batches = len(train_loader)
        
        # Reset timing
        self.data_load_times = []
        self.gpu_compute_times = []
        self.batch_times = []
        
        # Clear gradients at the start
        self.optimizer.zero_grad(set_to_none=True)
        
        # Create progress bar
        pbar = tqdm(train_loader, desc=f'Epoch {self.epoch+1}')
        
        # Start timing
        batch_start = time.time()
        data_load_start = time.time()
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            # Log batch loading
            if batch_idx < 5 or batch_idx % 100 == 0:
                logger.debug(f"Processing batch {batch_idx}, shape: {inputs.shape}")
            
            # Measure data loading time
            data_load_time = time.time() - data_load_start
            self.data_load_times.append(data_load_time)
            
            # GPU compute start
            gpu_start = time.time()
            
            # Move to device
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            
            # Forward pass with mixed precision
            if self.use_amp:
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    outputs = self.model(inputs)
                    loss_dict = self.model.compute_loss(outputs, targets)
                    loss = loss_dict['total']
                    # Scale loss for gradient accumulation
                    loss = loss / self.gradient_accumulation_steps
            else:
                outputs = self.model(inputs)
                loss_dict = self.model.compute_loss(outputs, targets)
                loss = loss_dict['total']
                # Scale loss for gradient accumulation
                loss = loss / self.gradient_accumulation_steps
            
            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
                
                # Update weights only after accumulating gradients
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
            else:
                loss.backward()
                
                # Update weights only after accumulating gradients
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
            
            # Ensure GPU operations complete for accurate timing
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            # Measure GPU compute time
            gpu_compute_time = time.time() - gpu_start
            self.gpu_compute_times.append(gpu_compute_time)
            
            # Measure total batch time
            batch_time = time.time() - batch_start
            self.batch_times.append(batch_time)
            
            # Track metrics
            total_loss += loss_dict['total'].item()
            total_mse += loss_dict['mse'].item()
            total_gradient += loss_dict.get('gradient', torch.tensor(0.0)).item()
            total_multiscale += loss_dict.get('multiscale', torch.tensor(0.0)).item()
            total_patch += loss_dict.get('patch', torch.tensor(0.0)).item()
            total_mbc += loss_dict.get('mbc', torch.tensor(0.0)).item()
            
            # Update progress bar with detailed stats
            if batch_idx % 5 == 0: 
                # Calculate performance metrics
                recent_batches = min(20, len(self.data_load_times))
                if recent_batches > 0:
                    avg_data_time = np.mean(self.data_load_times[-recent_batches:])
                    avg_gpu_time = np.mean(self.gpu_compute_times[-recent_batches:])
                    avg_batch_time = np.mean(self.batch_times[-recent_batches:])
                    
                    # Calculate percentages
                    data_pct = (avg_data_time / avg_batch_time) * 100 if avg_batch_time > 0 else 0
                    gpu_pct = (avg_gpu_time / avg_batch_time) * 100 if avg_batch_time > 0 else 0
                    
                    # Samples per second 
                    effective_batch = self.config['training']['batch_size']
                    if self.gradient_accumulation_steps > 1 and (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                        effective_batch *= self.gradient_accumulation_steps
                    samples_per_sec = effective_batch / avg_batch_time if avg_batch_time > 0 else 0
                    
                    pbar_dict = {
                        'loss': f'{loss_dict["total"].item():.4f}',
                        'mse': f'{loss_dict["mse"].item():.4f}',
                    }
                    
                    # Add other loss components
                    if 'gradient' in loss_dict and loss_dict['gradient'].item() > 0:
                        pbar_dict['grad'] = f'{loss_dict["gradient"].item():.4f}'
                    if 'multiscale' in loss_dict and loss_dict['multiscale'].item() > 0:
                        pbar_dict['ms'] = f'{loss_dict["multiscale"].item():.4f}'
                    
                    # Performance metrics
                    pbar_dict['data%'] = f'{data_pct:.0f}'
                    pbar_dict['gpu%'] = f'{gpu_pct:.0f}'
                    pbar_dict['sps'] = f'{samples_per_sec:.0f}'
                    
                    # Add buffer stats if available
                    if self.dataset and hasattr(self.dataset, 'get_stats'):
                        try:
                            stats = self.dataset.get_stats()
                            pbar_dict['buf'] = f'{stats["buffer_size"]}/{stats["buffer_capacity"]}'
                            pbar_dict['hit%'] = f'{stats["hit_rate"]*100:.0f}'
                        except Exception as e:
                            logger.debug(f"Could not get buffer stats: {e}")
                    
                    # GPU memory usage
                    if torch.cuda.is_available():
                        gpu_mem_gb = torch.cuda.memory_allocated() / 1e9
                        pbar_dict['gpu_gb'] = f'{gpu_mem_gb:.1f}'
                    
                    pbar.set_postfix(pbar_dict)
            
            # Log to wandb periodically
            if self.config['logging']['use_wandb'] and batch_idx % self.config['logging']['log_frequency'] == 0:
                log_dict = {
                    'train/loss': loss_dict['total'].item(),
                    'train/mse': loss_dict['mse'].item(),
                    'train/lr': self.optimizer.param_groups[0]['lr'],
                    'global_step': self.global_step
                }
                
                # Add other loss components if active
                for key in ['gradient', 'multiscale', 'patch', 'mbc']:
                    if key in loss_dict and loss_dict[key].item() > 0:
                        log_dict[f'train/{key}'] = loss_dict[key].item()
                
                # Add performance metrics
                if len(self.batch_times) > 0:
                    log_dict['perf/data_load_ms'] = np.mean(self.data_load_times[-20:]) * 1000
                    log_dict['perf/gpu_compute_ms'] = np.mean(self.gpu_compute_times[-20:]) * 1000
                    log_dict['perf/batch_time_ms'] = np.mean(self.batch_times[-20:]) * 1000
                
                # Add buffer stats
                if self.dataset and hasattr(self.dataset, 'get_stats'):
                    try:
                        stats = self.dataset.get_stats()
                        log_dict['buffer/hit_rate'] = stats['hit_rate']
                        log_dict['buffer/size'] = stats['buffer_size']
                        log_dict['buffer/queue'] = stats.get('queue_size', 0)
                    except:
                        pass
                
                if wandb.run is not None:
                    wandb.log(log_dict)
            
            self.global_step += 1
            
            # Memory management
            if batch_idx % 50 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Start timing next batch
            batch_start = time.time()
            data_load_start = time.time()
        
        # Handle any remaining gradients at the end of epoch
        if (num_batches % self.gradient_accumulation_steps) != 0:
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        
        # Return epoch metrics
        return {
            'loss': total_loss / num_batches,
            'mse': total_mse / num_batches,
            'gradient': total_gradient / num_batches,
            'multiscale': total_multiscale / num_batches,
            'patch': total_patch / num_batches,
            'mbc': total_mbc / num_batches
        }
    
    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0
        total_mse = 0
        total_gradient = 0
        total_multiscale = 0
        total_patch = 0
        total_mbc = 0
        num_batches = len(val_loader)
        
        with torch.no_grad():
            for inputs, targets in tqdm(val_loader, desc='Validation'):
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                
                if self.use_amp:
                    with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                        outputs = self.model(inputs)
                        loss_dict = self.model.compute_loss(outputs, targets)
                else:
                    outputs = self.model(inputs)
                    loss_dict = self.model.compute_loss(outputs, targets)
                
                total_loss += loss_dict['total'].item()
                total_mse += loss_dict['mse'].item()
                total_gradient += loss_dict.get('gradient', torch.tensor(0.0)).item()
                total_multiscale += loss_dict.get('multiscale', torch.tensor(0.0)).item()
                total_patch += loss_dict.get('patch', torch.tensor(0.0)).item()
                total_mbc += loss_dict.get('mbc', torch.tensor(0.0)).item()
        
        metrics = {
            'loss': total_loss / num_batches,
            'mse': total_mse / num_batches,
            'gradient': total_gradient / num_batches,
            'multiscale': total_multiscale / num_batches,
            'patch': total_patch / num_batches,
            'mbc': total_mbc / num_batches,
            'rmse': np.sqrt(total_mse / num_batches)
        }
        
        return metrics
    
    def print_performance_summary(self):
        """Print detailed performance analysis"""
        if not self.data_load_times or not self.gpu_compute_times:
            return
        
        # Calculate statistics
        avg_data_time = np.mean(self.data_load_times) * 1000
        avg_gpu_time = np.mean(self.gpu_compute_times) * 1000
        avg_batch_time = np.mean(self.batch_times) * 1000 if self.batch_times else (avg_data_time + avg_gpu_time)
        
        data_pct = (avg_data_time / avg_batch_time) * 100 if avg_batch_time > 0 else 0
        gpu_pct = (avg_gpu_time / avg_batch_time) * 100 if avg_batch_time > 0 else 0
        other_pct = 100 - data_pct - gpu_pct
        
        samples_per_sec = (self.config['training']['batch_size'] * 1000) / avg_batch_time if avg_batch_time > 0 else 0
        
        logger.info("\n" + "="*60)
        logger.info("PERFORMANCE ANALYSIS")
        logger.info("="*60)
        logger.info(f"Average times per batch:")
        logger.info(f"  Data loading:  {avg_data_time:6.1f} ms ({data_pct:4.1f}%)")
        logger.info(f"  GPU compute:   {avg_gpu_time:6.1f} ms ({gpu_pct:4.1f}%)")
        logger.info(f"  Other:         {avg_batch_time - avg_data_time - avg_gpu_time:6.1f} ms ({other_pct:4.1f}%)")
        logger.info(f"  Total:         {avg_batch_time:6.1f} ms")
        logger.info(f"\nThroughput: {samples_per_sec:.0f} samples/second")
        
        # Memory usage
        if torch.cuda.is_available():
            gpu_mem_alloc = torch.cuda.memory_allocated() / 1e9
            gpu_mem_reserved = torch.cuda.memory_reserved() / 1e9
            logger.info(f"\nGPU Memory:")
            logger.info(f"  Allocated: {gpu_mem_alloc:.2f} GB")
            logger.info(f"  Reserved:  {gpu_mem_reserved:.2f} GB")
        
        process = psutil.Process()
        ram_usage = process.memory_info().rss / 1e9
        logger.info(f"\nRAM Usage: {ram_usage:.2f} GB")
        
        # Buffer statistics
        if self.dataset and hasattr(self.dataset, 'get_stats'):
            try:
                stats = self.dataset.get_stats()
                logger.info(f"\nBuffer Statistics:")
                logger.info(f"  Buffer size: {stats.get('buffer_size', 0)}/{stats.get('buffer_capacity', 0)} samples")
                logger.info(f"  Hit rate: {stats.get('hit_rate', 0)*100:.1f}%")
                logger.info(f"  Total hits: {stats.get('hits', 0)}")
                logger.info(f"  Total misses: {stats.get('misses', 0)}")
                if 'queue_size' in stats:
                    logger.info(f"  Loading queue: {stats['queue_size']} samples")
            except Exception as e:
                logger.debug(f"Could not get buffer stats: {e}")
        
        # Performance assessment
        logger.info("\n" + "-"*60)
        if data_pct > 60:
            logger.info("âš ï¸  BOTTLENECK: Data Loading")
            logger.info("   Suggestions:")
            logger.info("   - Increase buffer size if RAM allows")
            logger.info("   - Check disk I/O performance")
            logger.info("   - Consider using faster storage (SSD/NVMe)")
        elif gpu_pct > 80:
            logger.info("âœ“ OPTIMAL: GPU is well-utilized")
            logger.info("   The training pipeline is running efficiently!")
        elif other_pct > 30:
            logger.info("âš ï¸  BOTTLENECK: CPU/System overhead")
            logger.info("   Suggestions:")
            logger.info("   - Reduce number of DataLoader workers")
            logger.info("   - Check for CPU throttling")
        else:
            logger.info("âœ“ BALANCED: Good utilization across components")
        
        logger.info("="*60 + "\n")
    
    def save_checkpoint(self, metrics, is_best=False):
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'metrics': metrics,
            'config': self.config,
            'global_step': self.global_step
        }
        
        # Save regular checkpoint
        if (self.epoch + 1) % self.config['training']['checkpoint']['save_every'] == 0:
            path = self.checkpoint_dir / f'checkpoint_epoch_{self.epoch+1}.pt'
            torch.save(checkpoint, path)
            logger.info(f'Saved checkpoint: {path}')
        
        # Save best model
        if is_best and self.config['training']['checkpoint']['save_best']:
            path = self.checkpoint_dir / 'best_model.pt'
            torch.save(checkpoint, path)
            logger.info(f'New best model saved (loss: {self.best_val_loss:.6f})')
        
        # Always save latest checkpoint for easy resumption
        latest_path = self.checkpoint_dir / 'latest_checkpoint.pt'
        torch.save(checkpoint, latest_path)
    
    def train(self, num_epochs):
        train_loader = self.data_loaders['training']
        val_loader = self.data_loaders['validation']
        
        patience_counter = 0
        patience = self.config['training']['validation']['patience']
        min_delta = self.config['training']['validation']['min_delta']
        
        # Calculate actual epochs to run
        start_epoch = self.epoch
        end_epoch = start_epoch + num_epochs
        
        logger.info("\n" + "="*60)
        logger.info("STARTING TRAINING")
        logger.info("="*60)
        logger.info(f"Model: {sum(p.numel() for p in self.model.parameters())/1e6:.1f}M parameters")
        logger.info(f"Training samples: {len(train_loader.dataset)}")
        logger.info(f"Validation samples: {len(val_loader.dataset)}")
        logger.info(f"Batch size: {self.config['training']['batch_size']}")
        logger.info(f"Starting from epoch: {start_epoch + 1}")
        logger.info(f"Training until epoch: {end_epoch}")
        
        # Gradient accumulation
        if self.gradient_accumulation_steps > 1:
            effective_batch = self.config['training']['batch_size'] * self.gradient_accumulation_steps
            logger.info(f"Gradient accumulation: {self.gradient_accumulation_steps} steps")
            logger.info(f"Effective batch size: {effective_batch}")
        
        # Static features configuration
        use_static = self.config['model'].get('use_static_features', True)
        logger.info(f"Static features: {'ENABLED (206 channels)' if use_static else 'DISABLED (196 channels)'}")
        
        # Handle DataLoader workers info
        num_workers = getattr(train_loader, 'num_workers', 0)
        if num_workers == 0:
            logger.info(f"DataLoader workers: 0 (using internal dataset threading)")
        else:
            logger.info(f"DataLoader workers: {num_workers}")
        
        logger.info(f"Mixed precision: {self.use_amp}")
        logger.info(f"Device: {self.device}")
        
        # Print buffer info
        if self.dataset and hasattr(self.dataset, 'get_stats'):
            try:
                stats = self.dataset.get_stats()
                logger.info(f"Buffer capacity: {stats.get('buffer_capacity', 0)} samples")
            except:
                pass
        
        logger.info("="*60 + "\n")
        
        # Training loop
        for epoch in range(start_epoch, end_epoch):
            self.epoch = epoch
            epoch_start = time.time()
            
            logger.info(f"Starting Epoch {epoch+1}/{end_epoch}")
            
            # Training phase
            train_metrics = self.train_epoch(train_loader)
            
            # Print performance analysis after each epoch
            self.print_performance_summary()
            
            # Validation phase
            logger.info("Running validation...")
            val_metrics = self.validate(val_loader)
            
            # Check for improvement
            is_best = False
            if val_metrics['loss'] < self.best_val_loss - min_delta:
                self.best_val_loss = val_metrics['loss']
                patience_counter = 0
                is_best = True
            else:
                patience_counter += 1
            
            # Learning rate scheduling
            if self.scheduler:
                self.scheduler.step()
            
            # Calculate epoch time
            epoch_time = time.time() - epoch_start
            minutes = epoch_time / 60
            
            # Logging
            logger.info(f'\nEpoch {epoch+1}/{end_epoch} Summary ({minutes:.1f} minutes):')
            logger.info(f'  Training:')
            logger.info(f'    Loss: {train_metrics["loss"]:.6f}')
            logger.info(f'    MSE:  {train_metrics["mse"]:.6f}')
            if train_metrics.get("gradient", 0) > 0:
                logger.info(f'    Gradient: {train_metrics["gradient"]:.6f}')
            if train_metrics.get("multiscale", 0) > 0:
                logger.info(f'    Multi-scale: {train_metrics["multiscale"]:.6f}')
            if train_metrics.get("patch", 0) > 0:
                logger.info(f'    Patch: {train_metrics["patch"]:.6f}')
            if train_metrics.get("mbc", 0) > 0:
                logger.info(f'    MBC:  {train_metrics["mbc"]:.6f}')
            logger.info(f'  Validation:')
            logger.info(f'    Loss: {val_metrics["loss"]:.6f}')
            logger.info(f'    MSE:  {val_metrics["mse"]:.6f}')
            logger.info(f'    RMSE: {val_metrics["rmse"]:.6f}')
            if val_metrics.get("gradient", 0) > 0:
                logger.info(f'    Gradient: {val_metrics["gradient"]:.6f}')
            if val_metrics.get("multiscale", 0) > 0:
                logger.info(f'    Multi-scale: {val_metrics["multiscale"]:.6f}')
            logger.info(f'  Learning Rate: {self.optimizer.param_groups[0]["lr"]:.2e}')
            logger.info(f'  Best Val Loss: {self.best_val_loss:.6f}')
            
            if patience_counter > 0:
                logger.info(f'  Patience: {patience_counter}/{patience}')
            
            # Log to wandb
            if self.config['logging']['use_wandb'] and wandb.run is not None:
                log_dict = {
                    'epoch': epoch + 1,
                    'train/epoch_loss': train_metrics['loss'],
                    'train/epoch_mse': train_metrics['mse'],
                    'val/loss': val_metrics['loss'],
                    'val/mse': val_metrics['mse'],
                    'val/rmse': val_metrics['rmse'],
                    'learning_rate': self.optimizer.param_groups[0]['lr'],
                    'epoch_time_minutes': minutes
                }
                
                # Add other components
                for key in ['gradient', 'multiscale', 'patch', 'mbc']:
                    if train_metrics.get(key, 0) > 0:
                        log_dict[f'train/epoch_{key}'] = train_metrics[key]
                    if val_metrics.get(key, 0) > 0:
                        log_dict[f'val/{key}'] = val_metrics[key]
                
                wandb.log(log_dict)

            # Persist per-epoch history for loss curves / overfitting figure (always, regardless of wandb)
            hist_path = self.checkpoint_dir / 'history.csv'
            write_header = not hist_path.exists()
            with open(hist_path, 'a') as hf:
                if write_header:
                    hf.write('epoch,train_loss,val_loss,train_mse,val_mse,val_rmse,lr,minutes\n')
                hf.write(f'{epoch+1},{train_metrics["loss"]:.6f},{val_metrics["loss"]:.6f},'
                         f'{train_metrics["mse"]:.6f},{val_metrics["mse"]:.6f},{val_metrics["rmse"]:.6f},'
                         f'{self.optimizer.param_groups[0]["lr"]:.3e},{minutes:.2f}\n')

            # Save checkpoint
            self.save_checkpoint(val_metrics, is_best)
            
            # Early stopping check
            if patience_counter >= patience:
                logger.info(f'\n{"="*60}')
                logger.info(f'Early stopping triggered after {epoch+1} epochs')
                logger.info(f'Best validation loss: {self.best_val_loss:.6f}')
                logger.info(f'{"="*60}')
                break
            
            # Memory cleanup after each epoch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info("-"*60 + "\n")
        
        logger.info("\nTraining completed!")
        return self.best_val_loss
    
    def cleanup(self):
        """Clean up resources"""
        if self.dataset and hasattr(self.dataset, 'cleanup'):
            logger.info("Cleaning up dataset resources...")
            try:
                self.dataset.cleanup()
            except Exception as e:
                logger.error(f"Error during cleanup: {e}")

def main():
    parser = argparse.ArgumentParser(description='Train WRF Model')
    parser.add_argument('--config', required=True, help='Configuration file')
    parser.add_argument('--device', default='cuda', help='Device to use')
    parser.add_argument('--checkpoint', help='Resume from checkpoint')
    parser.add_argument('--debug', action='store_true', help='Debug mode')
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    if torch.cuda.is_available() and args.device == 'cuda':
        device = torch.device('cuda')
        torch.cuda.set_device(0)
        logger.info(f'Using GPU: {torch.cuda.get_device_name(0)}')
        
        # Get GPU properties
        props = torch.cuda.get_device_properties(0)
        logger.info(f'GPU Memory: {props.total_memory / 1e9:.1f} GB')
        logger.info(f'GPU Compute Capability: {props.major}.{props.minor}')
        
        # Set memory fraction to avoid OOM
        torch.cuda.set_per_process_memory_fraction(0.95)
    else:
        device = torch.device('cpu')
        logger.info('Using CPU')
    
    # System info
    logger.info(f'System RAM: {psutil.virtual_memory().total / 1e9:.1f} GB')
    logger.info(f'Available RAM: {psutil.virtual_memory().available / 1e9:.1f} GB')
    logger.info(f'CPU Cores: {psutil.cpu_count()}')
    
    # Model configuration info
    use_static = config['model'].get('use_static_features', True)
    logger.info(f'\nModel configuration:')
    logger.info(f'  Static features: {"ENABLED" if use_static else "DISABLED"}')
    
    # Optional seed (training.seed). The published models set none; the train/validation split is always fixed at 42.
    seed = config['training'].get('seed')
    if seed is not None:
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        logger.info(f'Seed set to {seed}')

    # Set debug mode and logging level
    if args.debug:
        torch.autograd.set_detect_anomaly(True)
        logging.getLogger().setLevel(logging.DEBUG)
        logger.info('Debug mode enabled')
    else:
        # Set logging level from config
        log_level = config.get('logging', {}).get('log_level', 'INFO')
        logging.getLogger().setLevel(getattr(logging, log_level))
    
    # Initialize wandb
    if config['logging']['use_wandb']:
        wandb.init(
            project=config['logging']['project_name'],
            config=config,
            resume='allow'
        )
        logger.info('Weights & Biases logging enabled')
    
    # Create data loaders with smart buffering
    logger.info('\nCreating data loaders with smart buffering...')
    data_loaders = create_data_loaders(config)
    
    # Create model with adaptive channel detection
    logger.info('Creating model with adaptive channel detection...')
    
    # Find a sample file to detect actual channels
    sample_path = None
    try:
        processed_path = Path(config['data']['paths']['processed'])
        for split in ['training_preprocessed', 'test_typical_preprocessed', 'test_extreme_preprocessed']:
            split_path = processed_path / split
            if split_path.exists():
                sample_files = list(split_path.glob('sample_*.npz'))
                if sample_files:
                    sample_path = sample_files[0]
                    logger.info(f"Using {sample_path} to detect actual data dimensions")
                    break
    except Exception as e:
        logger.warning(f"Could not find sample file for channel detection: {e}")
    
    # Import the adaptive model creation function
    from model import create_adaptive_model
    model = create_adaptive_model(config, sample_path)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'Total parameters: {total_params/1e6:.2f}M')
    logger.info(f'Trainable parameters: {trainable_params/1e6:.2f}M')
    
    # Create trainer
    trainer = Trainer(model, config, device, data_loaders)
    
    # Load checkpoint if provided
    start_epoch = 0
    if args.checkpoint:
        logger.info(f'Loading checkpoint: {args.checkpoint}')
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only = False)
        model.load_state_dict(checkpoint['model_state_dict'])
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict'] is not None:
            trainer.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        trainer.epoch = checkpoint['epoch'] + 1
        trainer.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        trainer.global_step = checkpoint.get('global_step', 0)
        start_epoch = checkpoint['epoch'] + 1
        logger.info(f'Resumed from epoch {checkpoint["epoch"]+1}')
    
    # Start training
    remaining_epochs = config['training']['num_epochs'] - start_epoch
    if remaining_epochs > 0:
        logger.info(f'\nStarting training for {remaining_epochs} epochs...\n')
        try:
            best_loss = trainer.train(remaining_epochs)
            logger.info(f'\nFinal best validation loss: {best_loss:.6f}')
        except KeyboardInterrupt:
            logger.info('\nTraining interrupted by user')
        except Exception as e:
            logger.error(f'Training failed with error: {e}')
            raise
        finally:
            # Always cleanup
            trainer.cleanup()
    else:
        logger.info('No epochs remaining to train')
    
    # Final cleanup
    if wandb.run is not None:
        wandb.finish()
    
    logger.info('\nAll done!')


if __name__ == '__main__':
    main()