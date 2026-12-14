"""Optimized Data Loading for WRF Model with Smart RAM Buffering"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from pathlib import Path
import json
import logging
import platform
import os
import threading
import queue
import time
import random
from collections import OrderedDict, deque
import psutil
from tqdm import tqdm

logger = logging.getLogger(__name__)


class OptimizedWRFDataset(Dataset):
    """
    Optimized dataset with caching and prefetching.

    """
    
    def __init__(self, data_path, config, split='training'):
        self.config = config
        self.split = split
        self.data_path = Path(data_path) / f"{split}_preprocessed"
        
        if not self.data_path.exists():
            raise ValueError(f"Data path not found: {self.data_path}")
        
        # Get list of data files
        self.data_files = sorted(list(self.data_path.glob('sample_*.npz')))
        if not self.data_files:
            raise ValueError(f"No data files found in {self.data_path}")
        
        logger.info(f"Found {len(self.data_files)} samples for {split} split")
        
        # Load variable info
        self._load_variable_info()
        
        # Calculate memory requirements per sample
        self.sample_file_size_mb = 230  # Each sample is ~230MB
        if self.data_files:
            actual_size_mb = self.data_files[0].stat().st_size / (1024**2)
            if actual_size_mb > 0:
                self.sample_file_size_mb = actual_size_mb
        
        # Initialize smart cache based on available RAM
        self._initialize_cache()
        
        # For training, use random access pattern tracking
        if split == 'training':
            self.access_pattern = deque(maxlen=100)
            self.shuffle_indices = list(range(len(self.data_files)))
            random.shuffle(self.shuffle_indices)
        
        # Preload initial samples
        self._preload_initial_samples()
        
        # Stats
        self.hits = 0
        self.misses = 0
        self.last_access_idx = -1
    
    def _load_variable_info(self):
        """Load variable information"""
        self.use_static_features = self.config['model'].get('use_static_features', True)
        self.num_levels = self.config['data'].get('levels', 10)  # Get from config
        
        # Load var_info to get exact channel breakdown
        var_info_path = self.data_path / 'var_info.json'
        if var_info_path.exists():
            try:
                with open(var_info_path, 'r') as f:
                    var_info = json.load(f)
                
                self.dynamic_channels = 0
                self.static_channels = 0
                
                # The var_info file should have the actual levels used during preprocessing
                actual_levels = var_info.get('output_levels', var_info.get('input_levels', self.num_levels))
                
                for var in var_info.get('input', []):
                    # Use the actual levels for 3D variables
                    num_channels = actual_levels if var.get('is_3d', False) else 1
                    if var['name'].startswith('static_'):
                        self.static_channels += num_channels
                    else:
                        self.dynamic_channels += num_channels
                
                self.total_input_channels = self.dynamic_channels + self.static_channels
                
                # Verify against actual file
                if self.total_input_channels != 53:  # Files have 53 channels
                    logger.warning(f"Channel calculation mismatch. Recalculating based on file structure...")
                    self.dynamic_channels = 51
                    self.static_channels = 2
                    self.total_input_channels = 53
                    actual_levels = 10
                    
            except Exception as e:
                logger.warning(f"Could not load var_info.json: {e}")
                # Fallback values for 10 levels 
                self.dynamic_channels = 51  # 5 3D vars * 10 + 1 PSFC
                self.static_channels = 2    # 2 static vars
                self.total_input_channels = 53
        else:
            # Hardcoded fallback for 10 levels
            self.dynamic_channels = 51
            self.static_channels = 2
            self.total_input_channels = 53
        
        logger.info(f"Dataset info: {self.dynamic_channels} dynamic, {self.static_channels} static channels")
        logger.info(f"Use static features: {self.use_static_features}")
        
        # Log usage
        if self.use_static_features:
            logger.info(f"Will use ALL {self.total_input_channels} channels")
        else:
            logger.info(f"Will use ONLY {self.dynamic_channels} dynamic channels (excluding {self.static_channels} static)")
    
    def _initialize_cache(self):
        """Initialize cache with proper size based on available RAM"""
        # Get system memory info
        mem_info = psutil.virtual_memory()
        available_ram_gb = mem_info.available / (1024**3)
        total_ram_gb = mem_info.total / (1024**3)
        
        logger.info(f"System RAM: {total_ram_gb:.1f} GB total, {available_ram_gb:.1f} GB available")
        
        # Calculate optimal cache size.
        # Hard cap via env CASPER_MAX_CACHE_GB so concurrent trainings don't over-commit RAM
        # (default 150 preserves old behavior; run_queue.sh sets a safe per-run value).
        cache_cap_gb = float(os.environ.get("CASPER_MAX_CACHE_GB", "150"))
        if self.split == 'training':
            target_ram_gb = min(available_ram_gb * 0.5, cache_cap_gb)
        else:
            # For validation/test, use less RAM
            target_ram_gb = min(available_ram_gb * 0.2, 20.0)
        
        # Calculate how many samples we can fit
        samples_in_target = int((target_ram_gb * 1024) / self.sample_file_size_mb)
        
        if self.split == 'training':
            # Cache up to 90% of dataset for random access pattern
            max_samples = int(len(self.data_files) * 0.9)
        else:
            max_samples = int(len(self.data_files) * 0.5)
        
        self.cache_size = min(samples_in_target, max_samples, len(self.data_files))
        
        # Ensure minimum cache size
        self.cache_size = max(self.cache_size, min(100, len(self.data_files)))
        
        actual_cache_gb = (self.cache_size * self.sample_file_size_mb) / 1024
        
        logger.info(f"Cache configuration for {self.split}:")
        logger.info(f"  Target RAM usage: {target_ram_gb:.1f} GB")
        logger.info(f"  Cache size: {self.cache_size} samples")
        logger.info(f"  Cache memory: {actual_cache_gb:.1f} GB")
        logger.info(f"  Coverage: {self.cache_size/len(self.data_files)*100:.1f}% of dataset")
        
        # Initialize cache structure
        self.cache = {}  
        self.cache_order = deque()  
        self.cache_lock = threading.RLock()
        
        # Prefetch queue for background loading
        if self.split == 'training':
            self.prefetch_queue = queue.Queue(maxsize=200) 
            self.prefetch_thread = threading.Thread(target=self._prefetch_worker, daemon=True)
            self.stop_prefetching = threading.Event()
            self.prefetch_thread.start()
    
    def _preload_initial_samples(self):
        """Preload initial samples for faster start"""
        logger.info("Preloading initial samples...")
        
        # Calculate how many to preload 
        if self.split == 'training':
            
            preload_count = min(self.cache_size // 2, 150)  # Load up to half the cache or 150 samples
        else:
            preload_count = min(20, self.cache_size // 4)
        
        if self.split == 'training':
            # For training, preload random samples to match access pattern
            indices = random.sample(range(len(self.data_files)), 
                                  min(preload_count, len(self.data_files)))
        else:
            # For validation/test, preload sequential
            indices = list(range(min(preload_count, len(self.data_files))))
        
        # Load samples
        loaded = 0
        from tqdm import tqdm
        for idx in tqdm(indices, desc="Preloading samples"):
            try:
                data = self._load_sample_from_disk(idx)
                if data is not None:
                    with self.cache_lock:
                        if len(self.cache) >= self.cache_size:
                            # Evict oldest
                            if self.cache_order:
                                old_idx = self.cache_order.popleft()
                                if old_idx in self.cache:
                                    del self.cache[old_idx]
                        
                        self.cache[idx] = data
                        self.cache_order.append(idx)
                        loaded += 1
            except Exception as e:
                logger.warning(f"Failed to preload sample {idx}: {e}")
        
        logger.info(f"Preloaded {loaded} samples into cache")
    
    def _load_sample_from_disk(self, idx):
        """Load a sample from disk"""
        try:
            file_path = self.data_files[idx]
            
            with np.load(file_path) as data:
                input_data = np.array(data['input'], dtype=np.float32)
                output_data = np.array(data['output'], dtype=np.float32)
            
            # Verify the file has the expected total channels
            file_channels = input_data.shape[0]
            
            # Handle static features exclusion
            if not self.use_static_features and self.static_channels > 0:
                # Static channels are the LAST channels
                if file_channels == 53:  # Expected for your 10-level data
                    # Remove the last 2 static channels
                    input_data = input_data[:51]
                    logger.debug(f"Excluded 2 static channels, keeping first 51 dynamic channels")
                else:
                    logger.warning(f"Unexpected file channel count: {file_channels}")

                    if file_channels > self.static_channels:
                        input_data = input_data[:file_channels - self.static_channels]
            
            # Relative humidity with respect to saturation at air temperature (humidity.py)
            if self.config['data'].get('rh_at_air_temperature', False):
                import humidity
                output_data = humidity.derive_target(humidity.load(self.data_path.parent / 'inference_info'), input_data, output_data)

            # Optional: standardization with the statistics of this configuration's own months
            # (data.norm_override, written by experiments/data_budget/make_experiment.py --own_statistics)
            override = self.config['data'].get('norm_override')
            if override:
                if not hasattr(self, '_override'):
                    import json
                    maps = json.load(open(override))
                    self._override = {k: (np.asarray(maps[k]['a'], np.float32)[:, None, None],
                                          np.asarray(maps[k]['b'], np.float32)[:, None, None]) for k in ('input', 'output')}
                (a_in, b_in), (a_out, b_out) = self._override['input'], self._override['output']
                input_data = input_data * a_in[:input_data.shape[0]] + b_in[:input_data.shape[0]]
                output_data = output_data * a_out + b_out

            # Convert to tensors
            input_tensor = torch.from_numpy(input_data)
            output_tensor = torch.from_numpy(output_data)
            
            return (input_tensor, output_tensor)
            
        except Exception as e:
            logger.error(f"Error loading sample {idx}: {e}")
            raise RuntimeError(f"Could not read sample file {file_path}: {e}") from e

    
    def _prefetch_worker(self):
        """Background worker for prefetching samples"""
        logger.debug("Prefetch worker started")
        
        while not self.stop_prefetching.is_set():
            try:
                # Get index to prefetch
                idx = self.prefetch_queue.get(timeout=0.5)
                
                if idx is None or self.stop_prefetching.is_set():
                    break
                
                # Check if already in cache
                with self.cache_lock:
                    if idx in self.cache:
                        continue
                
                # Load sample
                data = self._load_sample_from_disk(idx)
                
                if data is not None:
                    with self.cache_lock:
                        # Check cache size and evict if necessary
                        while len(self.cache) >= self.cache_size:
                            if self.cache_order:
                                # Evict least recently used
                                old_idx = self.cache_order.popleft()
                                if old_idx != idx:  # Don't evict what we're adding
                                    del self.cache[old_idx]
                            else:
                                break
                        
                        # Add to cache
                        self.cache[idx] = data
                        self.cache_order.append(idx)
                
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Prefetch worker error: {e}")
        
        logger.debug("Prefetch worker stopped")
    
    def _queue_prefetch(self, indices):
        """Queue indices for prefetching"""
        if not hasattr(self, 'prefetch_queue'):
            return
        
        for idx in indices:
            try:
                self.prefetch_queue.put_nowait(idx)
            except queue.Full:
                break
    
    def __len__(self):
        return len(self.data_files)
    
    def __getitem__(self, idx):
        # Track access pattern
        if hasattr(self, 'access_pattern'):
            self.access_pattern.append(idx)
        
        # Check cache first
        with self.cache_lock:
            if idx in self.cache:
                self.hits += 1
                try:
                    self.cache_order.remove(idx)
                except ValueError:
                    pass 
                self.cache_order.append(idx)
                data = self.cache[idx]
                
                # For training with random access, prefetch random samples
                if self.split == 'training' and hasattr(self, 'prefetch_queue'):
                    prefetch_count = min(10, self.cache_size - len(self.cache))
                    if prefetch_count > 0:
                        # Get random indices not in cache
                        all_indices = set(range(len(self.data_files)))
                        cached_indices = set(self.cache.keys())
                        available = list(all_indices - cached_indices)
                        
                        if available:
                            # Randomly select some to prefetch
                            import random
                            prefetch_indices = random.sample(available, min(prefetch_count, len(available)))
                            self._queue_prefetch(prefetch_indices[:5])
                
                # Log stats periodically
                total = self.hits + self.misses
                if total % 100 == 0 and total > 0:
                    hit_rate = self.hits / total
                    logger.debug(f"Cache stats: {hit_rate:.1%} hit rate, {len(self.cache)}/{self.cache_size} cached")
                
                return data
        
        # Cache miss - load from disk
        self.misses += 1
        data = self._load_sample_from_disk(idx)
        
        # Add to cache
        with self.cache_lock:
            # Check if we need to evict
            while len(self.cache) >= self.cache_size:
                if self.cache_order:
                    # Evict least recently used
                    old_idx = self.cache_order.popleft()
                    if old_idx in self.cache:  # Safety check
                        del self.cache[old_idx]
                else:
                    break
            
            # Add new data
            self.cache[idx] = data
            self.cache_order.append(idx)
        
        # Queue prefetch for cache filling (random strategy for training)
        if self.split == 'training' and hasattr(self, 'prefetch_queue'):
            # Fill cache with random samples since access is random
            if len(self.cache) < self.cache_size:
                # Get random indices not in cache
                all_indices = set(range(len(self.data_files)))
                cached_indices = set(self.cache.keys())
                available = list(all_indices - cached_indices)
                
                if available:
                    import random
                    # Prefetch some random samples
                    prefetch_count = min(10, self.cache_size - len(self.cache))
                    prefetch_indices = random.sample(available, min(prefetch_count, len(available)))
                    self._queue_prefetch(prefetch_indices)
        
        return data
    
    def get_stats(self):
        """Get cache statistics"""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0
        
        with self.cache_lock:
            cache_count = len(self.cache)
        
        queue_size = 0
        if hasattr(self, 'prefetch_queue'):
            queue_size = self.prefetch_queue.qsize()
        
        return {
            'buffer_size': cache_count,
            'buffer_capacity': self.cache_size,
            'hit_rate': hit_rate,
            'hits': self.hits,
            'misses': self.misses,
            'queue_size': queue_size,
            'loading': 0
        }
    
    def cleanup(self):
        """Clean up resources"""
        # Stop prefetch thread
        if hasattr(self, 'stop_prefetching'):
            self.stop_prefetching.set()
        
        if hasattr(self, 'prefetch_thread'):
            self.prefetch_thread.join(timeout=2)
        
        # Clear cache
        with self.cache_lock:
            self.cache.clear()
            self.cache_order.clear()
        
        logger.info("Dataset cleanup complete")


def create_data_loaders(config):
    """Create optimized data loaders with buffering"""
    data_path = Path(config['data']['paths']['processed'])
    batch_size = config['training']['batch_size']
    opt_config = config['training']['optimization']
    
    # Platform-specific adjustments
    system = platform.system()
    
    if system == 'Windows':
        # Windows has issues with multiprocessing in DataLoader
        num_workers = 0
        persistent_workers = False
        logger.info("Windows detected: Using 0 DataLoader workers (data loading in main thread)")
    else:
        num_workers = opt_config.get('num_workers', 2)
        persistent_workers = opt_config.get('persistent_workers', True) and num_workers > 0
        logger.info(f"Using {num_workers} DataLoader workers")
    
    # Create training dataset with optimized caching
    logger.info("Creating optimized training dataset...")
    full_dataset = OptimizedWRFDataset(data_path, config, split='training')
    
    # Split into train/validation (90/10 split)
    total_size = len(full_dataset)
    val_size = max(1, int(0.1 * total_size))
    train_size = total_size - val_size
    
    # Use generator for reproducibility
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=generator
    )
    
    logger.info(f"Dataset split: {train_size} training, {val_size} validation")
    
    # Create training dataloader
    train_kwargs = {
        'batch_size': batch_size,
        'shuffle': True,
        'num_workers': num_workers,
        'pin_memory': opt_config.get('pin_memory', True) and torch.cuda.is_available(),
        'drop_last': True
    }
    
    # Add prefetch settings only if using workers
    if num_workers > 0:
        train_kwargs['prefetch_factor'] = opt_config.get('prefetch_factor', 2)
        train_kwargs['persistent_workers'] = persistent_workers
    
    train_loader = DataLoader(train_dataset, **train_kwargs)
    
    # Create validation dataloader
    val_workers = 0 if system == 'Windows' else min(2, num_workers)
    val_kwargs = {
        'batch_size': batch_size,
        'shuffle': False,
        'num_workers': val_workers,
        'pin_memory': opt_config.get('pin_memory', True) and torch.cuda.is_available(),
        'drop_last': False
    }
    
    if val_workers > 0:
        val_kwargs['prefetch_factor'] = 2
        val_kwargs['persistent_workers'] = persistent_workers
    
    val_loader = DataLoader(val_dataset, **val_kwargs)
    
    # Create dictionary of dataloaders
    data_loaders = {
        'training': train_loader,
        'validation': val_loader,
        'dataset': full_dataset  # Return dataset for stats tracking and cleanup
    }
    
    # Try to load test datasets
    for test_split in ['test_typical', 'test_extreme']:
        test_path = data_path / f"{test_split}_preprocessed"
        if test_path.exists():
            try:
                logger.info(f"Creating {test_split} dataset...")
                test_dataset = OptimizedWRFDataset(data_path, config, split=test_split)
                
                data_loaders[test_split] = DataLoader(
                    test_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=0,
                    pin_memory=False,
                    drop_last=False
                )
                
                # Add dataset reference
                data_loaders[f'{test_split}_dataset'] = test_dataset
                    
                logger.info(f"Created {test_split} dataloader with {len(test_dataset)} samples")
            except Exception as e:
                logger.warning(f"Could not create {test_split} dataloader: {e}")
    
    # Log final configuration
    logger.info("\nData loading configuration summary:")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Training samples: {train_size}")
    logger.info(f"  Validation samples: {val_size}")
    
    if hasattr(full_dataset, 'cache_size'):
        cache_gb = (full_dataset.cache_size * full_dataset.sample_file_size_mb) / 1024
        logger.info(f"  Cache size: {full_dataset.cache_size} samples ({cache_gb:.1f} GB)")
        logger.info(f"  Cache coverage: {full_dataset.cache_size/len(full_dataset)*100:.1f}% of dataset")
    
    return data_loaders


WRFDataset = OptimizedWRFDataset
SimpleWRFDataset = OptimizedWRFDataset