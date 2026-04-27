import inspect
import numpy as np
import torch
import copy
import importlib
from torch.nn import functional as F
from sklearn.metrics import f1_score, roc_auc_score, matthews_corrcoef

import torch.optim.lr_scheduler as lrs
from core.datasets.data_interface import _filter_to_init_kwargs, _instantiate_hydra
from core.utils.train import get_optimizer, get_scheduler
import pytorch_lightning as pl
import os
from torch_scatter import scatter_mean,scatter_sum
from core.models.score_diff_net import ScoreDiffNet
import core.utils.transformers as trans


def log_sample_categorical(logits):
    uniform = torch.rand_like(logits)
    gumbel_noise = -torch.log(-torch.log(uniform + 1e-30) + 1e-30)
    sample_index = (gumbel_noise + logits).argmax(dim=-1)
    # sample_onehot = F.one_hot(sample, self.num_classes)
    # log_sample = index_to_log_onehot(sample, self.num_classes)
    return sample_index



def center_pos(dna_pos, ligand_pos, batch_dna, batch_ligand, mode="dna"):
    if mode == "none":
        offset = 0.0
        pass
    elif mode == "dna":
        offset = scatter_mean(dna_pos, batch_dna, dim=0) # tensor([[14.0434, 17.8929, 51.6457]
        dna_pos = dna_pos - offset[batch_dna]
        ligand_pos = ligand_pos - offset[batch_ligand]
    else:
        raise NotImplementedError
    return dna_pos, ligand_pos, offset


def mcc(logits, y):
    logits = logits.view(-1, logits.shape[-1])
    y = y.view(-1)
    y_hat = torch.argmax(logits, dim=-1)
    return matthews_corrcoef(y.cpu().numpy(), y_hat.cpu().numpy())

def bert_cross_entropy(x, y):
    logits = x[0]
    mask = x[1].reshape(y.shape)
    logits = logits[mask] 
    y = y[mask]
    return F.cross_entropy(logits, y)

def cross_entropy(logits, y, ignore_index=-100):
    logits = logits.view(-1, logits.shape[-1])
    y = y.view(-1)
    return F.cross_entropy(logits, y, ignore_index=ignore_index)

def f1_macro(logits, y):
    logits = logits.view(-1, logits.shape[-1])
    y = y.view(-1)
    y_hat = torch.argmax(logits, dim=-1)
    return f1_score(y.cpu().numpy(), y_hat.cpu().numpy(), average="macro")


class MInterface(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg=cfg
        self.save_hyperparameters()
        self.load_model()
        self.configure_loss()
        # self.configure_metrics()
        # self.num_classes = int(getattr(self.cfg.dataset, "d_output", 2))
        

    def forward(self, batch):
        return self.model(batch)

    def training_step(self, batch, batch_idx):
        dna_pos, dna_v, batch_dna, ligand_pos, ligand_v, batch_ligand = (
            batch.dna_pos,
            batch.dna_atom_feature.float(),
            batch.dna_element_batch,
            batch.ligand_pos,
            batch.ligand_atom_feature_full,
            batch.ligand_element_batch,
        )
        num_graphs = batch_dna.max().item() + 1
        
        gt_dna_pos, ligand_pos, offset = center_pos(
            dna_pos,
            ligand_pos,
            batch_dna,
            batch_ligand,
            mode='dna', #以dna 为中心
        )  
        results = self.model.get_diffusion_loss(
                dna_pos=gt_dna_pos,
                dna_v=dna_v,
                batch_dna=batch_dna,

                ligand_pos=ligand_pos,
                ligand_v=ligand_v,
                batch_ligand=batch_ligand
        )

        log_dict = {
            'train/l_pos': results['loss_pos'],
            'train/l_v':   results['loss_v'],
            'train/loss':  results['loss'],
        }
        self.log_dict(
            log_dict,
            on_step=False,      # 只按 epoch 记录
            on_epoch=True,
            prog_bar=True,      # 在进度条显示
            sync_dist=True,    # 你已手动 all_gather 过，这里不再做分布式归约
            batch_size=1,
            # 如果你没手动聚合，这里应设 True，并可指定 sync_dist_op="mean"
        )

        return results['loss']  # 在 validation_step 返回无害，但不是必须

    def validation_step(self, batch, batch_idx):
        out_data_list = self.shared_sampling_step(batch, batch_idx, sample_num_atoms='ref', desc=f'Val')
        return out_data_list

    # def on_after_backward(self):
    #     norms = []
    #     for p in self.model.parameters():
    #         if p.grad is not None:
    #             norms.append(p.grad.detach().data.norm(2))
    #     if norms:
    #         gnorm = torch.norm(torch.stack(norms), 2)
    #         self.log("train/grad_global_norm", gnorm, on_step=True, prog_bar=False)

    def test_step(self, batch, batch_idx):
        out_data_list = []
        n_samples = self.cfg.evaluation.num_samples
        for _ in range(n_samples):
            batch_output = self.shared_sampling_step(batch, batch_idx, sample_num_atoms=self.cfg.evaluation.sample_num_atoms, 
                                                     desc=f'Test-{_}/{n_samples}')
        

    def configure_loss(self):
        loss = self.cfg.train.loss.lower()
        if loss == 'bert_cross_entropy':
            self.loss_function = bert_cross_entropy
        elif loss == 'cross_entropy':
            self.loss_function = cross_entropy
        else:
            raise ValueError("Invalid Loss Type!")

    def load_model(self):
        name = self.cfg.model.model_name
        # Change the `snake_case.py` file name to `CamelCase` class name.
        # Please always name your model file name as `snake_case.py` and
        # class name corresponding `CamelCase`.
        camel_name = ''.join([i.capitalize() for i in name.split('_')])
        try:
            Model = getattr(importlib.import_module(
                '.'+name, package=__package__), camel_name)
        except:
            raise ValueError(
                f'Invalid Module File Name or Invalid Class Name {name}.{camel_name}!')
        self.model = self.instancialize(Model)

    def instancialize(self, Model, **other_args):
        """ Instancialize a model using the corresponding parameters
            from self.cfg dictionary. You can also input any args
            to overwrite the corresponding value in self.cfg.
        """

        md_cfg = self.cfg.model
        kwargs = dict(md_cfg)
        kwargs.update(other_args)
        # for k, v in list(kwargs.items()):
        #     kwargs[k] = _instantiate_hydra(v)
        kwargs = _filter_to_init_kwargs(Model, kwargs)
        return Model(**kwargs)

    
    def configure_optimizers(self):
        self.optim = get_optimizer(self.cfg.train.optimizer, self)
        self.scheduler, self.get_last_lr = get_scheduler(self.cfg.train, self.optim)

        return {
            'optimizer': self.optim, 
            'lr_scheduler': self.scheduler,
        }

    def shared_sampling_step(self, batch, batch_idx, sample_num_atoms, desc=''):
        # here we need to sample the molecules in the validation step
        dna_pos, dna_v, batch_dna, ligand_pos, ligand_v, batch_ligand = (
            batch.dna_pos,
            batch.dna_atom_feature.float(),
            batch.dna_element_batch,
            batch.ligand_pos,
            batch.ligand_atom_feature_full,
            batch.ligand_element_batch,
        )
        num_graphs = batch_dna.max().item() + 1  # B
        n_nodes = batch_ligand.size(0)  # N_lig
        # assert num_graphs == len(batch), f"num_graphs: {num_graphs} != len(batch): {len(batch)}"

        # move dna center to origin & ligand correspondingly
        dna_pos, ligand_pos, offset = center_pos(
            dna_pos,
            ligand_pos,
            batch_dna,
            batch_ligand,
            mode="dna",
        )  # TODO: ugly
        # determine the number of atoms in the ligand
        # if sample_num_atoms == 'prior':
        #     ligand_num_atoms = []
        #     for data_id in range(num_graphs):
        #         batch_dna_mask = batch_dna==data_id
        #         pocket_size = atom_num.get_space_size(dna_pos[batch_dna_mask].detach().cpu().numpy() * self.cfg.data.normalizer_dict.pos)
        #         ligand_num_atoms.append(atom_num.sample_atom_num(pocket_size).astype(int))
        #     batch_ligand = torch.repeat_interleave(torch.arange(num_graphs), torch.tensor(ligand_num_atoms)).to(ligand_pos.device)
        #     ligand_num_atoms = scatter_sum(torch.ones_like(batch_ligand), batch_ligand, dim=0).to(ligand_pos.device)
        # elif sample_num_atoms == 'ref':
        batch_ligand = batch.ligand_element_batch
        ligand_num_atoms = scatter_sum(torch.ones_like(batch_ligand), batch_ligand, dim=0).to(ligand_pos.device)
        # else:
        #     raise ValueError(f"sample_num_atoms mode: {sample_num_atoms} not supported")
        ligand_cum_atoms = torch.cat([
            torch.tensor([0], dtype=torch.long, device=ligand_pos.device), 
            ligand_num_atoms.cumsum(dim=0)
        ])
        # TODO reuse for visualization and test
        # forward pass to get the ligand sample
        batch_center_pos = offset[batch_ligand]
        init_ligand_pos = batch_center_pos + torch.randn_like(batch_center_pos)
        uniform_logits = torch.zeros(len(batch_ligand), self.cfg.model.ligand_atom_feature_dim).to(ligand_pos.device)
        init_ligand_v = log_sample_categorical(uniform_logits)
            
        all_pred_pos, all_pred_v, pred_pos_traj, pred_v_traj, pred_v0_traj, pred_vt_traj = self.model.sample(
            dna_pos=dna_pos,
            dna_v=dna_v,
            batch_dna=batch_dna,
            init_ligand_pos=init_ligand_pos,
            init_ligand_v=init_ligand_v,
            batch_ligand=batch_ligand,
        )

        # restore ligand to original position
        pred_pos, one_hot = all_pred_pos, all_pred_v

        # along with normalizer
        # pred_pos = pred_pos * torch.tensor(
        #     self.cfg.data.normalizer_dict.pos, dtype=torch.float32, device=ligand_pos.device
        # )
        out_batch = copy.deepcopy(batch)
        # out_batch.dna_pos = out_batch.dna_pos * torch.tensor(
        #     self.cfg.data.normalizer_dict.pos, dtype=torch.float32, device=ligand_pos.device
        # )

        pred_v = one_hot
        # TODO: ugly, should be done in metrics.py (but needs a way to make it compatible with pyg batch)
        pred_atom_type = trans.get_atomic_number_from_index(
            pred_v, mode=self.cfg.data.transform.ligand_atom_mode
        ) # List[int]

        # for visualization
        atom_type = [trans.MAP_ATOM_TYPE_ONLY_TO_INDEX[i] for i in pred_atom_type]  # List[int]
        atom_type = torch.tensor(atom_type, dtype=torch.long, device=ligand_pos.device)  # [N_lig]

        # for reconstruction
        pred_aromatic = trans.is_aromatic_from_index(
            pred_v, mode=self.cfg.data.transform.ligand_atom_mode
        ) # List[bool]

        # print('[DEBUG]', num_graphs, len(ligand_cum_atoms))
        
        # add necessary dict to new pyg batch
        out_batch.x, out_batch.pos = atom_type, pred_pos
        out_batch.atom_type = torch.tensor(pred_atom_type, dtype=torch.long, device=ligand_pos.device)
        out_batch.is_aromatic = torch.tensor(pred_aromatic, dtype=torch.long, device=ligand_pos.device)
        # out_batch.mol = results

        _slice_dict = {
            "x": ligand_cum_atoms,
            "pos": ligand_cum_atoms,
            "atom_type": ligand_cum_atoms,
            "is_aromatic": ligand_cum_atoms,
            # "mol": out_batch._slice_dict["ligand_filename"],
        }
        _inc_dict = {
            "x": out_batch._inc_dict["ligand_element"], # [0] * B, TODO: figure out what this is
            "pos": out_batch._inc_dict["ligand_pos"],
            "atom_type": out_batch._inc_dict["ligand_element"],
            "is_aromatic": out_batch._inc_dict["ligand_element"],
            # "mol": out_batch._inc_dict["ligand_filename"],
        }
        out_batch._inc_dict.update(_inc_dict)
        out_batch._slice_dict.update(_slice_dict)
        out_data_list = out_batch.to_data_list()
        return out_data_list