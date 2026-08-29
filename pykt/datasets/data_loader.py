#!/usr/bin/env python
# coding=utf-8

import io
import os, sys
import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np

from torch import FloatTensor, LongTensor


def read_pickle_compat(path):
    original_loader = torch.storage._load_from_bytes

    def cpu_load_from_bytes(blob):
        return torch.load(io.BytesIO(blob), map_location=torch.device("cpu"), weights_only=False)

    torch.storage._load_from_bytes = cpu_load_from_bytes
    try:
        return pd.read_pickle(path)
    finally:
        torch.storage._load_from_bytes = original_loader


def move_to_cpu(data):
    if isinstance(data, torch.Tensor):
        return data.cpu()
    if isinstance(data, dict):
        return {k: move_to_cpu(v) for k, v in data.items()}
    if isinstance(data, list):
        return [move_to_cpu(v) for v in data]
    if isinstance(data, tuple):
        return tuple(move_to_cpu(v) for v in data)
    return data

class KTDataset(Dataset):
    """Dataset for KT
        can use to init dataset for: (for models except dkt_forget)
            train data, valid data
            common test data(concept level evaluation), real educational scenario test data(question level evaluation).
    Args:
        file_path (str): train_valid/test file path
        input_type (list[str]): the input type of the dataset, values are in ["questions", "concepts"]
        folds (set(int)): the folds used to generate dataset, -1 for test data
        qtest (bool, optional): is question evaluation or not. Defaults to False.
    """
    def __init__(self, file_path, input_type, folds, qtest=False, use_semantic_aug=False, semantic_seed=0):
        super(KTDataset, self).__init__()
        sequence_path = file_path
        self.input_type = input_type
        self.qtest = qtest
        self.use_semantic_aug = use_semantic_aug and (not qtest)
        self.semantic_seed = semantic_seed
        folds = sorted(list(folds))
        folds_str = "_" + "_".join([str(_) for _ in folds])
        if self.qtest:
            processed_data = file_path + folds_str + "_qtest.pkl"
        else:
            processed_data = file_path + folds_str + ".pkl"

        semantic_aug_path = file_path + folds_str + "_semantic_aug.pkl"

        if not os.path.exists(processed_data):
            print(f"Start preprocessing {file_path} fold: {folds_str}...")
            if self.qtest:
                self.dori, self.dqtest = self.__load_data__(sequence_path, folds)
                save_data = move_to_cpu([self.dori, self.dqtest])
            else:
                self.dori = self.__load_data__(sequence_path, folds)
                save_data = move_to_cpu(self.dori)
            pd.to_pickle(save_data, processed_data)
        else:
            print(f"Read data from processed file: {processed_data}")
            if self.qtest:
                self.dori, self.dqtest = move_to_cpu(read_pickle_compat(processed_data))
            else:
                self.dori = move_to_cpu(read_pickle_compat(processed_data))
                for key in self.dori:
                    self.dori[key] = self.dori[key]#[:100]
        print(f"file path: {file_path}, qlen: {len(self.dori['qseqs'])}, clen: {len(self.dori['cseqs'])}, rlen: {len(self.dori['rseqs'])}")

        self.same_target_index = None
        if self.use_semantic_aug:
            self.same_target_index = self.__load_or_build_semantic_aug__(semantic_aug_path)

    def __load_or_build_semantic_aug__(self, semantic_aug_path):
        expected_len = len(self.dori["rseqs"])
        if os.path.exists(semantic_aug_path):
            print(f"Read semantic augmentation index from: {semantic_aug_path}")
            same_target_index, semantic_pos_index = read_pickle_compat(semantic_aug_path)
            if len(semantic_pos_index) == expected_len:
                return same_target_index, semantic_pos_index
            print("Semantic augmentation cache size mismatch, rebuilding...")

        same_target_index, semantic_pos_index = self.__build_semantic_aug__()
        pd.to_pickle((same_target_index, semantic_pos_index), semantic_aug_path)
        return same_target_index, semantic_pos_index

    def __build_semantic_aug__(self):
        target_source = "qseqs" if len(self.dori["qseqs"]) != 0 else "cseqs"
        itemseqs = self.dori[target_source]
        smasks = self.dori["smasks"]

        num_samples = itemseqs.size(0)
        target_items = torch.zeros(num_samples, dtype=torch.long)
        for idx in range(num_samples):
            sm = smasks[idx]
            sel = torch.nonzero(sm, as_tuple=False).squeeze(-1)
            if sel.numel() > 0:
                target_pos = int(sel[-1].item()) + 1
                target_items[idx] = itemseqs[idx][target_pos].long().cpu()
            else:
                valid_q = torch.nonzero(itemseqs[idx] >= 0, as_tuple=False).squeeze(-1)
                target_items[idx] = itemseqs[idx][valid_q[-1]].long().cpu() if valid_q.numel() > 0 else 0

        target2indices = dict()
        for idx, item_id in enumerate(target_items.tolist()):
            target2indices.setdefault(item_id, []).append(idx)

        same_target_index = []
        rng = np.random.default_rng(self.semantic_seed)
        semantic_pos_index = np.zeros(num_samples, dtype=np.int64)
        for idx, item_id in enumerate(target_items.tolist()):
            candidates = [x for x in target2indices[item_id] if x != idx]
            same_target_index.append(candidates)
            if len(candidates) == 0:
                semantic_pos_index[idx] = idx
            else:
                semantic_pos_index[idx] = int(rng.choice(candidates))

        semantic_pos_index = LongTensor(semantic_pos_index)
        return same_target_index, semantic_pos_index

    def __len__(self):
        """return the dataset length
        Returns:
            int: the length of the dataset
        """
        return len(self.dori["rseqs"])

    def __getitem__(self, index):
        """
        Args:
            index (int): the index of the data want to get
        Returns:
            (tuple): tuple containing:
            
            - **q_seqs (torch.tensor)**: question id sequence of the 0~seqlen-2 interactions
            - **c_seqs (torch.tensor)**: knowledge concept id sequence of the 0~seqlen-2 interactions
            - **r_seqs (torch.tensor)**: response id sequence of the 0~seqlen-2 interactions
            - **qshft_seqs (torch.tensor)**: question id sequence of the 1~seqlen-1 interactions
            - **cshft_seqs (torch.tensor)**: knowledge concept id sequence of the 1~seqlen-1 interactions
            - **rshft_seqs (torch.tensor)**: response id sequence of the 1~seqlen-1 interactions
            - **mask_seqs (torch.tensor)**: masked value sequence, shape is seqlen-1
            - **select_masks (torch.tensor)**: is select to calculate the performance or not, 0 is not selected, 1 is selected, only available for 1~seqlen-1, shape is seqlen-1
            - **dcur (dict)**: used only self.qtest is True, for question level evaluation
        """
        dcur = dict()
        mseqs = self.dori["masks"][index]
        for key in self.dori:
            if key in ["masks", "smasks"]:
                continue
            if len(self.dori[key]) == 0:
                dcur[key] = self.dori[key]
                dcur["shft_"+key] = self.dori[key]
                continue
            # print(f"key: {key}, len: {len(self.dori[key])}")
            seqs = self.dori[key][index][:-1] * mseqs
            shft_seqs = self.dori[key][index][1:] * mseqs
            dcur[key] = seqs
            dcur["shft_"+key] = shft_seqs
        dcur["masks"] = mseqs
        dcur["smasks"] = self.dori["smasks"][index]

        if self.use_semantic_aug and self.same_target_index is not None:
            _, semantic_pos_index = self.same_target_index
            sem_index = int(semantic_pos_index[index].item())
            sem_mseqs = self.dori["masks"][sem_index]
            sem_dcur = dict()
            for key in self.dori:
                if key in ["masks", "smasks"]:
                    continue
                if len(self.dori[key]) == 0:
                    sem_dcur[key] = self.dori[key]
                    sem_dcur["shft_" + key] = self.dori[key]
                    continue
                sem_seqs = self.dori[key][sem_index][:-1] * sem_mseqs
                sem_shft_seqs = self.dori[key][sem_index][1:] * sem_mseqs
                sem_dcur[key] = sem_seqs
                sem_dcur["shft_" + key] = sem_shft_seqs

            dcur["sem_qseqs"] = sem_dcur.get("qseqs", dcur["qseqs"])
            dcur["sem_cseqs"] = sem_dcur.get("cseqs", dcur["cseqs"])
            dcur["sem_rseqs"] = sem_dcur.get("rseqs", dcur["rseqs"])
            dcur["sem_shft_qseqs"] = sem_dcur.get("shft_qseqs", dcur["shft_qseqs"])
            dcur["sem_shft_cseqs"] = sem_dcur.get("shft_cseqs", dcur["shft_cseqs"])
            dcur["sem_shft_rseqs"] = sem_dcur.get("shft_rseqs", dcur["shft_rseqs"])
            dcur["sem_masks"] = sem_mseqs
            sem_smasks = self.dori["smasks"][sem_index]
            dcur["sem_smasks"] = sem_smasks
            dcur["sem_valid_len"] = sem_smasks.long().sum()
        # print("tseqs", dcur["tseqs"])
        if not self.qtest:
            return dcur
        else:
            dqtest = dict()
            for key in self.dqtest:
                dqtest[key] = self.dqtest[key][index]
            return dcur, dqtest

    def __load_data__(self, sequence_path, folds, pad_val=-1):
        """
        Args:
            sequence_path (str): file path of the sequences
            folds (list[int]): 
            pad_val (int, optional): pad value. Defaults to -1.
        Returns: 
            (tuple): tuple containing
            - **q_seqs (torch.tensor)**: question id sequence of the 0~seqlen-1 interactions
            - **c_seqs (torch.tensor)**: knowledge concept id sequence of the 0~seqlen-1 interactions
            - **r_seqs (torch.tensor)**: response id sequence of the 0~seqlen-1 interactions
            - **mask_seqs (torch.tensor)**: masked value sequence, shape is seqlen-1
            - **select_masks (torch.tensor)**: is select to calculate the performance or not, 0 is not selected, 1 is selected, only available for 1~seqlen-1, shape is seqlen-1
            - **dqtest (dict)**: not null only self.qtest is True, for question level evaluation
        """
        dori = {"qseqs": [], "cseqs": [], "rseqs": [], "tseqs": [], "utseqs": [], "smasks": []}

        # seq_qids, seq_cids, seq_rights, seq_mask = [], [], [], []
        df = pd.read_csv(sequence_path)#[0:1000]
        df = df[df["fold"].isin(folds)]
        interaction_num = 0
        # seq_qidxs, seq_rests = [], []
        dqtest = {"qidxs": [], "rests":[], "orirow":[]}
        for i, row in df.iterrows():
            #use kc_id or question_id as input
            if "concepts" in self.input_type:
                dori["cseqs"].append([int(_) for _ in row["concepts"].split(",")])
            if "questions" in self.input_type:
                dori["qseqs"].append([int(_) for _ in row["questions"].split(",")])
            if "timestamps" in row:
                dori["tseqs"].append([int(_) for _ in row["timestamps"].split(",")])
            if "usetimes" in row:
                dori["utseqs"].append([int(_) for _ in row["usetimes"].split(",")])
                
            dori["rseqs"].append([int(_) for _ in row["responses"].split(",")])
            dori["smasks"].append([int(_) for _ in row["selectmasks"].split(",")])

            interaction_num += dori["smasks"][-1].count(1)

            if self.qtest:
                dqtest["qidxs"].append([int(_) for _ in row["qidxs"].split(",")])
                dqtest["rests"].append([int(_) for _ in row["rest"].split(",")])
                dqtest["orirow"].append([int(_) for _ in row["orirow"].split(",")])
        for key in dori:
            if key not in ["rseqs"]:#in ["smasks", "tseqs"]:
                dori[key] = LongTensor(dori[key])
            else:
                dori[key] = FloatTensor(dori[key])

        mask_seqs = (dori["cseqs"][:,:-1] != pad_val) * (dori["cseqs"][:,1:] != pad_val)
        dori["masks"] = mask_seqs

        dori["smasks"] = (dori["smasks"][:, 1:] != pad_val)
        print(f"interaction_num: {interaction_num}")
        # print("load data tseqs: ", dori["tseqs"])

        if self.qtest:
            for key in dqtest:
                dqtest[key] = LongTensor(dqtest[key])[:, 1:]
            
            return dori, dqtest
        return dori
