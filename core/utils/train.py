import copy
import warnings

import numpy as np
import torch
import math

# customize exp lr scheduler with min lr
class ExponentialLR_with_minLr(torch.optim.lr_scheduler.ExponentialLR):
    def __init__(self, optimizer, gamma, min_lr=1e-4, last_epoch=-1, verbose=False):
        self.gamma = gamma
        self.min_lr = min_lr
        super(ExponentialLR_with_minLr, self).__init__(optimizer, gamma, last_epoch, verbose)

    def get_lr(self):
        if not self._get_lr_called_within_step:
            warnings.warn("To get the last learning rate computed by the scheduler, "
                          "please use `get_last_lr()`.", UserWarning)

        if self.last_epoch == 0:
            return self.base_lrs
        return [max(group['lr'] * self.gamma, self.min_lr)
                for group in self.optimizer.param_groups]

    def _get_closed_form_lr(self):
        return [max(base_lr * self.gamma ** self.last_epoch, self.min_lr)
                for base_lr in self.base_lrs]


class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, t_initial, warmup_t, warmup_lr_init, lr_min, t_in_epochs, last_epoch=-1):
        self.t_initial = t_initial
        self.warmup_t = warmup_t
        self.warmup_lr_init = warmup_lr_init
        self.lr_min = lr_min
        self.t_in_epochs = t_in_epochs
        super(CosineWarmupScheduler, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        # Get current step and calculate learning rate
        step = self.last_epoch
        if step < self.warmup_t:
            # Warmup phase: linear increase
            lr = self.warmup_lr_init + (self.base_lrs[0] - self.warmup_lr_init) * (step / self.warmup_t)
        else:
            # Cosine annealing phase
            cos_inner = math.pi * (step - self.warmup_t) / (self.t_initial - self.warmup_t)
            cos_out = 0.5 * (1 + math.cos(cos_inner))
            lr = (self.base_lrs[0] - self.lr_min) * cos_out + self.lr_min
        
        return [lr] * len(self.optimizer.param_groups)
    

def inf_iterator(iterable):
    iterator = iterable.__iter__()
    while True:
        try:
            yield iterator.__next__()
        except StopIteration:
            iterator = iterable.__iter__()


def get_optimizer(cfg, model):
    if cfg.type == 'adam':
        return torch.optim.Adam(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=(cfg.beta1, cfg.beta2,)
        )
    elif cfg.type == 'adamw':
        return torch.optim.AdamW(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=(cfg.beta1, cfg.beta2,)
        )
    else:
        raise NotImplementedError('Optimizer not supported: %s' % cfg.type)


def get_scheduler(train_cfg, optimizer):
    cfg = train_cfg.scheduler
    if cfg.type == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=cfg.T_max_epochs,
            eta_min=cfg.min_lr,
        )
        def get_last_lr():
            return scheduler.get_last_lr()[0]
        return {
            'scheduler': scheduler,
            'interval': 'step',
        }, get_last_lr
    elif cfg.type == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=cfg.factor,
            patience=cfg.patience,
            min_lr=cfg.min_lr
        )

        def get_last_lr():
            return optimizer.param_groups[0]['lr']
        return {
            'scheduler': scheduler,
            'monitor': 'loss',
            'interval': 'epoch',
            'frequency': train_cfg.val_freq,
        }, get_last_lr
    elif cfg.type == 'cosine_warmup_timm':
        scheduler = CosineWarmupScheduler(
            optimizer=optimizer,
            t_initial=cfg.t_initial,
            warmup_t=cfg.warmup_t,
            warmup_lr_init=cfg.warmup_lr_init,
            lr_min=cfg.lr_min,
            t_in_epochs=cfg.t_in_epochs
        )
        
        def get_last_lr():
            return scheduler.get_last_lr()[0]
        
        return {
            'scheduler': scheduler,
            'interval': 'step',  # Adjust learning rate at every step
        }, get_last_lr
    # elif cfg.type == 'warmup_plateau':
    #     return GradualWarmupScheduler(
    #         optimizer,
    #         multiplier=cfg.multiplier,
    #         total_epoch=cfg.total_epoch,
    #         after_scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(
    #             optimizer,
    #             factor=cfg.factor,
    #             patience=cfg.patience,
    #             min_lr=cfg.min_lr
    #         )
    #     )
    # elif cfg.type == 'expmin':
    #     return ExponentialLR_with_minLr(
    #         optimizer,
    #         gamma=cfg.factor,
    #         min_lr=cfg.min_lr,
    #     )
    # elif cfg.type == 'expmin_milestone':
    #     gamma = np.exp(np.log(cfg.factor) / cfg.milestone)
    #     return ExponentialLR_with_minLr(
    #         optimizer,
    #         gamma=gamma,
    #         min_lr=cfg.min_lr,
    #     )
    else:
        raise NotImplementedError('Scheduler not supported: %s' % cfg.type)
