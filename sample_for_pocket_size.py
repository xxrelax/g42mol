#!/usr/bin/env python3
import os
import argparse
import traceback
from pathlib import Path

import torch
from tqdm.auto import tqdm

from repo.datasets.parsers import torchify_dict
from repo.datasets.parsers.molecule_parser import decomp_parse_sdf_file
from repo.datasets.parsers.protein_parser import PDBProteinFA
from repo.datasets.transforms import get_transform
from repo.models import get_model

from repo.utils.misc import *
from repo.utils.data import recursive_to
from repo.tools.rdkit_utils import (
    reconstruct_mol,
    evaluate_validity,
    save_mol,
    obabel_recover_bond,
)
from repo.utils.molecule.constants import *


def pdb_to_pocket_data(pdb_path, ligand_path, version="frag"):
    pocket_dict = PDBProteinFA(pdb_path).to_dict_atom()
    ligand_dict = decomp_parse_sdf_file(ligand_path, version)

    data = EasyDict({
        "protein": torchify_dict(pocket_dict),
        "ligand": torchify_dict(ligand_dict),
    })

    data.entry = (pdb_path, ligand_path)
    return data


def repeat_with_batch(x, batch_idx, repeat):
    """
    x: (N, ...)
    batch_idx: (N,)
    return:
        x_rep: (repeat * N, ...)
        batch_idx_rep: (repeat * N,)
    """
    x_rep = x.repeat(repeat, *([1] * (x.dim() - 1)))

    batch_idx_rep = torch.arange(
        repeat,
        device=x.device,
        dtype=torch.long,
    ).repeat_interleave(x.size(0))

    return x_rep, batch_idx_rep


def data_to_batch(data, device="cpu", target_ligand_size=None, repeat_batch=10):
    batch = {}

    # =============================
    # ligand
    # =============================
    lig_c = data.ligand

    lig_pos = lig_c["pos"].to(device)
    lig_atom_type = lig_c["atom_type"].to(device)
    lig_lig_flag = lig_c["lig_flag"].to(device)
    lig_gen_flag = lig_c["gen_flag"].to(device)

    lig_batch_idx = torch.zeros(
        lig_pos.size(0),
        dtype=torch.long,
        device=device,
    )

    # ---------- 补虚拟原子 ----------
    if target_ligand_size is not None and target_ligand_size > lig_pos.size(0):
        num_virtual = target_ligand_size - lig_pos.size(0)

        center = lig_pos.mean(dim=0, keepdim=True)
        virt_pos = center.repeat(num_virtual, 1)

        virt_atom_type = torch.ones(
            num_virtual,
            dtype=torch.long,
            device=device,
        )

        virt_lig_flag = torch.ones(
            num_virtual,
            dtype=torch.bool,
            device=device,
        )

        virt_gen_flag = torch.ones(
            num_virtual,
            dtype=torch.bool,
            device=device,
        )

        virt_batch_idx = torch.zeros(
            num_virtual,
            dtype=torch.long,
            device=device,
        )

        lig_pos = torch.cat([lig_pos, virt_pos], dim=0)
        lig_atom_type = torch.cat([lig_atom_type, virt_atom_type], dim=0)
        lig_lig_flag = torch.cat([lig_lig_flag, virt_lig_flag], dim=0)
        lig_gen_flag = torch.cat([lig_gen_flag, virt_gen_flag], dim=0)
        lig_batch_idx = torch.cat([lig_batch_idx, virt_batch_idx], dim=0)

    elif target_ligand_size is not None and target_ligand_size < lig_pos.size(0):
        raise ValueError(
            f"target_ligand_size={target_ligand_size} 小于参考 ligand 原子数 {lig_pos.size(0)}，"
            f"当前逻辑只支持补虚拟原子，不支持删原子。"
        )

    # ---------- repeat batch ----------
    if repeat_batch > 1:
        lig_pos, lig_batch_idx = repeat_with_batch(
            lig_pos,
            lig_batch_idx,
            repeat_batch,
        )
        lig_atom_type = lig_atom_type.repeat(repeat_batch)
        lig_lig_flag = lig_lig_flag.repeat(repeat_batch)
        lig_gen_flag = lig_gen_flag.repeat(repeat_batch)

    batch["ligand_pos"] = lig_pos
    batch["ligand_atom_type"] = lig_atom_type
    batch["ligand_lig_flag"] = lig_lig_flag
    batch["ligand_gen_flag"] = lig_gen_flag
    batch["ligand_element_batch"] = lig_batch_idx

    # =============================
    # protein
    # =============================
    rec = data["protein"]

    prot_pos = rec["pos"].to(device)
    prot_feat = rec["atom_feature"].to(device)
    prot_aa = rec["aa_type"].to(device)
    prot_lig_flag = rec["lig_flag"].to(device)

    prot_batch_idx = torch.zeros(
        prot_pos.size(0),
        dtype=torch.long,
        device=device,
    )

    if repeat_batch > 1:
        prot_pos, prot_batch_idx = repeat_with_batch(
            prot_pos,
            prot_batch_idx,
            repeat_batch,
        )
        prot_feat = prot_feat.repeat(repeat_batch, 1)
        prot_aa = prot_aa.repeat(repeat_batch)
        prot_lig_flag = prot_lig_flag.repeat(repeat_batch)

    batch["protein_pos"] = prot_pos
    batch["protein_atom_feature"] = prot_feat
    batch["protein_aa_type"] = prot_aa
    batch["protein_lig_flag"] = prot_lig_flag
    batch["protein_element_batch"] = prot_batch_idx

    return batch


def split_batch_into_samples(batch, mode="add_aromatic"):
    batch_idx = batch[-1]

    if batch_idx.numel() == 0:
        return []

    B = int(batch_idx.max().item()) + 1
    batch_split = []

    for i in range(B):
        idx = batch_idx == i

        sample = {}
        sample["pos"] = batch[0].detach().cpu()[idx].tolist()
        sample["type"] = batch[1].detach().cpu()[idx].numpy()

        if len(sample["type"].shape) == 2:
            sample["type"] = sample["type"].argmax(axis=-1)

        sample["atom"] = get_atomic_number_from_index(sample["type"], mode)
        sample["aromatic"] = is_aromatic_from_index(sample["type"], mode)

        batch_split.append(sample)

    return batch_split


def split_batch_into_samples_fg(batch, mode=None):
    batch_idx = batch[-1]

    if batch_idx.numel() == 0:
        return []

    B = int(batch_idx.max().item()) + 1
    batch_split = []

    for i in range(B):
        idx = batch_idx == i

        sample = {}
        sample["pos_center"] = batch[0].detach().cpu()[idx].tolist()
        sample["fg_type"] = batch[1].detach().cpu()[idx].numpy()

        if len(sample["fg_type"].shape) == 2:
            sample["fg_type"] = sample["fg_type"].argmax(axis=-1)

        sample["orientation"] = batch[2].detach().cpu()[idx].numpy()
        batch_split.append(sample)

    return batch_split


def build_checkpoint_path(config, tag, checkpoint):
    """
    保留你原来的 checkpoint 拼接逻辑：
    config.model.checkpoint 的前四级目录 + tag/checkpoints/xxx.pt
    """
    return os.path.join(
        "/".join(config.model.checkpoint.split("/")[:4]),
        tag,
        "checkpoints",
        checkpoint + ".pt",
    )


def load_model_once(config, args, logger):
    if "fg" not in config.model.type:
        from repo.utils.configuration import set_num_atom_type, set_num_bond_type
        set_num_atom_type(config)
        set_num_bond_type(config)
    else:
        from repo.utils.configuration import set_num_fg_type
        set_num_fg_type(config)

    config.model.checkpoint = build_checkpoint_path(
        config=config,
        tag=args.tag,
        checkpoint=args.checkpoint,
    )

    logger.info(f"Loading checkpoint: {config.model.checkpoint}")

    ckpt = torch.load(config.model.checkpoint, map_location="cpu")
    cfg_ckpt = ckpt["config"]

    model = get_model(cfg_ckpt.model).to(args.device)
    load_info = model.load_state_dict(ckpt["model"])

    model.eval()

    logger.info(str(load_info))

    return model, config


def reconstruct_and_save_results(
    result_split,
    config,
    args,
    save_dir,
    start_index=1,
):
    """
    从模型输出重建 mol，并保存为 sdf。
    返回成功保存数量。
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    count = 0

    for result in result_split:
        try:
            try:
                mol = reconstruct_mol(
                    result["pos"],
                    result["atom"],
                    result["aromatic"],
                    basic_mode=config.reconstruct.basic_mode,
                )
            except Exception:
                mol = obabel_recover_bond(
                    result["pos"],
                    result["atom"],
                )

            mol, success = evaluate_validity(
                mol,
                args.threshold,
                args.threshold_ratio,
            )

            if not success:
                continue

            count += 1
            out_fn = save_dir / f"sample_{start_index + count - 1:04d}.sdf"
            save_mol(mol, str(out_fn))

        except Exception:
            continue

    return count


def sample_once(model, batch, max_retry=20):
    """
    有些模型 sample 会返回空结果，所以做有限次数 retry。
    """
    for _ in range(max_retry):
        with torch.no_grad():
            traj_batch = model.sample(batch)

        if len(traj_batch) != 0:
            return traj_batch

    return []


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default="./configs/frag/test/targetdiff.yml",
    )
    parser.add_argument(
        "-o",
        "--out_root",
        type=str,
        default="/root/project/ecust/wkng42mol/g42mol/data/generationFor2l7v/ligprep",
    )
    parser.add_argument(
        "-t",
        "--tag",
        type=str,
        default="selftrain",
    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=2024,
    )
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default="cuda:2",
    )
    parser.add_argument(
        "-ckpt",
        "--checkpoint",
        type=str,
        default="1000000",
    )

    parser.add_argument(
        "--pdb_path",
        type=str,
        default="/root/project/ecust/wkng42mol/g42mol/4l7v_generation/2l7v_only_pdb.pdb",
    )
    parser.add_argument(
        "--ligand_path",
        type=str,
        default="/root/project/ecust/wkng42mol/g42mol/mol.sdf",
    )

    # 只生成某个 size，例如 27
    parser.add_argument(
        "--size",
        type=int,
        default=27,
    )

    # 每批生成多少个样本，对应 repeat_batch
    parser.add_argument(
        "--repeat_batch",
        type=int,
        default=20,
    )

    # 生成多少个批次目录：size_27_0001, size_27_0002, ...
    parser.add_argument(
        "--num_batches",
        type=int,
        default=1,
    )

    # 每个批次最多重试几轮，防止有效分子太少
    parser.add_argument(
        "--max_rounds_per_batch",
        type=int,
        default=10,
    )

    # 每个批次至少希望保存多少个有效 sdf
    parser.add_argument(
        "--target_valid_per_batch",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--threshold",
        type=int,
        default=-1,
    )
    parser.add_argument(
        "--threshold_ratio",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--version",
        type=str,
        default="frag",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Load config
    config, config_name = load_config(args.config)

    seed_all(args.seed if args.seed is not None else config.sampling.seed)

    # log
    log_root = out_root / "_logs"
    log_root.mkdir(parents=True, exist_ok=True)
    log_dir = get_new_log_dir(str(log_root), prefix="", tag=args.tag)
    logger = get_logger("sample", log_dir)

    logger.info(f"config: {args.config}")
    logger.info(f"config_name: {config_name}")
    logger.info(f"pdb_path: {args.pdb_path}")
    logger.info(f"ligand_path: {args.ligand_path}")
    logger.info(f"out_root: {args.out_root}")
    logger.info(f"size: {args.size}")
    logger.info(f"repeat_batch: {args.repeat_batch}")
    logger.info(f"num_batches: {args.num_batches}")
    logger.info(f"device: {args.device}")

    # Load model once
    model, config = load_model_once(config, args, logger)

    # Prepare data once
    data = pdb_to_pocket_data(
        args.pdb_path,
        args.ligand_path,
        version=args.version,
    )

    transform = get_transform(config.data.test.transform)
    data = transform(data)

    # Generate batches
    for batch_id in range(1, args.num_batches + 1):
        save_dir = out_root / f"size_{args.size}_{batch_id:04d}"

        if save_dir.exists() and not args.overwrite:
            existing_sdfs = sorted(save_dir.glob("*.sdf"))
            if len(existing_sdfs) >= args.target_valid_per_batch:
                logger.info(
                    f"Skip existing {save_dir}, existing sdf={len(existing_sdfs)}"
                )
                continue

        save_dir.mkdir(parents=True, exist_ok=True)

        logger.info("=" * 80)
        logger.info(f"Generating batch: {save_dir}")
        logger.info("=" * 80)

        total_saved = len(sorted(save_dir.glob("*.sdf")))

        for round_id in tqdm(
            range(1, args.max_rounds_per_batch + 1),
            desc=f"size_{args.size}_{batch_id:04d}",
        ):
            if total_saved >= args.target_valid_per_batch:
                break

            try:
                batch = data_to_batch(
                    data,
                    device=args.device,
                    target_ligand_size=args.size,
                    repeat_batch=args.repeat_batch,
                )

                traj_batch = sample_once(
                    model=model,
                    batch=batch,
                    max_retry=20,
                )

                if len(traj_batch) == 0:
                    logger.warning(
                        f"No trajectory returned at batch={batch_id}, round={round_id}"
                    )
                    continue

                result_batch = traj_batch[0]

                if "fg" in config.model.type:
                    result_split = split_batch_into_samples_fg(
                        result_batch,
                        mode=config.mode,
                    )
                    logger.warning(
                        "当前 config.model.type 包含 fg，但这个脚本主要保存 atom-level SDF；"
                        "如果是 fg2mol 任务，需要单独接 atom_from_fg 逻辑。"
                    )
                    continue
                else:
                    result_split = split_batch_into_samples(result_batch)

                if config.get("reconstruct", None) is None:
                    logger.warning("config 中没有 reconstruct 配置，跳过保存。")
                    continue

                saved_this_round = reconstruct_and_save_results(
                    result_split=result_split,
                    config=config,
                    args=args,
                    save_dir=save_dir,
                    start_index=total_saved + 1,
                )

                total_saved += saved_this_round

                logger.info(
                    f"batch={batch_id}, round={round_id}, "
                    f"saved_this_round={saved_this_round}, total_saved={total_saved}"
                )

            except Exception as e:
                logger.warning(
                    f"Failed at batch={batch_id}, round={round_id}: "
                    f"{type(e).__name__}: {e}"
                )
                logger.warning(traceback.format_exc())
                continue

        done_file = save_dir / "DONE"
        done_file.write_text(
            f"size={args.size}\n"
            f"batch_id={batch_id}\n"
            f"saved={total_saved}\n",
            encoding="utf-8",
        )

        logger.info(f"Finished {save_dir}, saved={total_saved}")

    logger.info("All done.")


if __name__ == "__main__":
    main()