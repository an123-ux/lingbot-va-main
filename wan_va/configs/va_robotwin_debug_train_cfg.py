# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict
from .va_robotwin_train_cfg import va_robotwin_train_cfg

va_robotwin_debug_train_cfg = EasyDict(__name__='Config: VA robotwin debug train')
va_robotwin_debug_train_cfg.update(va_robotwin_train_cfg)

# Debug-friendly settings: faster startup, deterministic-ish behavior, no external logging dependency.
va_robotwin_debug_train_cfg.enable_wandb = False
va_robotwin_debug_train_cfg.load_worker = 0
va_robotwin_debug_train_cfg.save_interval = 200
va_robotwin_debug_train_cfg.gc_interval = 20
va_robotwin_debug_train_cfg.batch_size = 1
va_robotwin_debug_train_cfg.gradient_accumulation_steps = 1
va_robotwin_debug_train_cfg.num_steps = 200
