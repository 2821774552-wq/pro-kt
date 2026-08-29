import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from pykt.preprocess import process_raw_data
from pykt.preprocess.split_datasets import (
    ALL_KEYS,
    ONE_KEYS,
    KFold_split,
    calStatistics,
    extend_multi_concepts,
    get_inter_qidx,
    get_max_concepts,
    id_mapping,
    read_data,
    train_test_split,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "data_config.json"


DNAME2PATHS = {
    "assist2009": "../data/assist2009/skill_builder_data_corrected_collapsed.csv",
    "assist2012": "../data/assist2012/2012-2013-data-with-predictions-4-final.csv",
    "assist2015": "../data/assist2015/2015_100_skill_builders_main_problems.csv",
    "algebra2005": "../data/algebra2005/algebra_2005_2006_train.txt",
    "algebra_2006_2007": "../data/algebra_2006_2007/algebra_2006_2007_train.txt",
    "algebra_2008_2009": "../data/algebra_2008_2009/algebra_2008_2009_train.txt",
    "bridge2algebra2006": "../data/bridge2algebra2006/bridge_to_algebra_2006_2007_train.txt",
    # maxlen=500 诊断实验别名（同一原始数据、同一固定种子切分，仅窗口长度不同）
    "bridge2algebra2006_ml500": "../data/bridge2algebra2006_ml500/bridge_to_algebra_2006_2007_train.txt",
    # junyi (Learning Activity 2020+) — 由 examples/junyi_adapter.py 生成的 data.txt, 必须配 --skip_raw
    "junyi": "../data/junyi/data.txt",
    "bridge_to_algebra_2008_2009": "../data/bridge_to_algebra_2008_2009/bridge_to_algebra_2008_2009_train.txt",
    "statics2011": "../data/statics2011/AllData_student_step_2011F.csv",
    "nips_task34": "../data/nips_task34/train_task_3_4.csv",
    "poj": "../data/poj/poj_log.csv",
    "slepemapy": "../data/slepemapy/answer.csv",
    "assist2017": "../data/assist2017/anonymized_full_release_competition_dataset.csv",
    "junyi2015": "../data/junyi2015/junyi_ProblemLog_original.csv",
    "ednet": "../data/ednet/",
    "ednet5w": "../data/ednet/",
    "peiyou": "../data/peiyou/grade3_students_b_200.csv",
}


def to_scalar(value):
    try:
        return value.item()
    except AttributeError:
        return value


def parse_row(row, keys):
    dcur = {}
    for key in keys:
        value = to_scalar(row[key])
        if key in ONE_KEYS:
            dcur[key] = value
        else:
            dcur[key] = str(value).split(",")
    return dcur


def ensure_parent(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def stream_write_rows(csv_path, fieldnames, row_iter, chunk_size=2000):
    ensure_parent(csv_path)
    total_rows = 0
    with open(csv_path, "w", newline="", encoding="utf8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        chunk = []
        for row in row_iter:
            chunk.append(row)
            if len(chunk) >= chunk_size:
                writer.writerows(chunk)
                total_rows += len(chunk)
                chunk = []
        if chunk:
            writer.writerows(chunk)
            total_rows += len(chunk)
    return total_rows


def iter_fixed_sequences(df, effective_keys, min_seq_len=3, maxlen=200, pad_val="-1"):
    for _, row in df.iterrows():
        dcur = parse_row(row, effective_keys)
        rest = len(dcur["responses"])
        lenrs = rest
        j = 0
        while lenrs >= j + maxlen:
            out = {}
            for key in effective_keys:
                if key in ONE_KEYS:
                    out[key] = dcur[key]
                else:
                    out[key] = ",".join(dcur[key][j:j + maxlen])
            out["selectmasks"] = ",".join(["1"] * maxlen)
            yield out
            j += maxlen
            rest -= maxlen

        if rest < min_seq_len:
            continue

        pad_dim = maxlen - rest
        out = {}
        for key in effective_keys:
            if key in ONE_KEYS:
                out[key] = dcur[key]
            else:
                out[key] = ",".join(dcur[key][j:] + [pad_val] * pad_dim)
        out["selectmasks"] = ",".join(["1"] * rest + [pad_val] * pad_dim)
        yield out


def iter_window_sequences(df, effective_keys, maxlen=200, pad_val="-1"):
    for _, row in df.iterrows():
        dcur = parse_row(row, effective_keys)
        lenrs = len(dcur["responses"])
        if lenrs > maxlen:
            first = {}
            for key in effective_keys:
                if key in ONE_KEYS:
                    first[key] = dcur[key]
                else:
                    first[key] = ",".join(dcur[key][0:maxlen])
            first["selectmasks"] = ",".join(["1"] * maxlen)
            yield first

            for j in range(maxlen + 1, lenrs + 1):
                out = {}
                for key in effective_keys:
                    if key in ONE_KEYS:
                        out[key] = dcur[key]
                    else:
                        out[key] = ",".join(dcur[key][j - maxlen:j])
                out["selectmasks"] = ",".join([pad_val] * (maxlen - 1) + ["1"])
                yield out
        else:
            pad_dim = maxlen - lenrs
            out = {}
            for key in effective_keys:
                if key in ONE_KEYS:
                    out[key] = dcur[key]
                else:
                    out[key] = ",".join(dcur[key] + [pad_val] * pad_dim)
            out["selectmasks"] = ",".join(["1"] * lenrs + [pad_val] * pad_dim)
            yield out


def write_config_exact(dataset_name, dkeyid2idx, effective_keys, dpath, k=5, min_seq_len=3, maxlen=200):
    input_type = []
    num_q = 0
    num_c = 0
    if "questions" in effective_keys:
        input_type.append("questions")
        num_q = len(dkeyid2idx["questions"])
    if "concepts" in effective_keys:
        input_type.append("concepts")
        num_c = len(dkeyid2idx["concepts"])

    dconfig = {
        "dpath": dpath,
        "num_q": num_q,
        "num_c": num_c,
        "input_type": input_type,
        "max_concepts": dkeyid2idx["max_concepts"],
        "min_seq_len": min_seq_len,
        "maxlen": maxlen,
        "emb_path": "",
        "train_valid_original_file": "train_valid.csv",
        "train_valid_file": "train_valid_sequences.csv",
        "folds": list(range(0, k)),
        "test_original_file": "test.csv",
        "test_file": "test_sequences.csv",
        "test_window_file": "test_window_sequences.csv",
    }

    with open(CONFIG_PATH, "r", encoding="utf8") as fin:
        data_config = json.load(fin)
    data_config[dataset_name] = dconfig
    with open(CONFIG_PATH, "w", encoding="utf8") as fout:
        json.dump(data_config, fout, ensure_ascii=False, indent=4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset_name", type=str, default="assist2015")
    parser.add_argument("-m", "--min_seq_len", type=int, default=3)
    parser.add_argument("-l", "--maxlen", type=int, default=200)
    parser.add_argument("-k", "--kfold", type=int, default=5)
    parser.add_argument(
        "--skip_raw",
        action="store_true",
        help="Reuse existing data.txt instead of rebuilding it from raw files.",
    )
    args = parser.parse_args()

    print(args)

    if args.skip_raw:
        raw_path = DNAME2PATHS[args.dataset_name]
        dname = os.path.dirname(raw_path.rstrip("/"))
        writef = os.path.join(dname, "data.txt")
        if not os.path.exists(writef):
            raise FileNotFoundError(f"Missing existing processed text file: {writef}")
        print(f"Reuse processed text file: {writef}")
    else:
        dname, writef = process_raw_data(args.dataset_name, DNAME2PATHS)

    print("-" * 50)
    print(f"dname: {dname}, writef: {writef}")

    total_df, effective_keys = read_data(writef)
    max_concepts = get_max_concepts(total_df) if "concepts" in effective_keys else -1

    stares = []
    oris, _, qs, cs, seqnum = calStatistics(total_df, stares, "original")
    print("=" * 20)
    print(f"original total interactions: {oris}, qs: {qs}, cs: {cs}, seqnum: {seqnum}")

    total_df, effective_keys = extend_multi_concepts(total_df, effective_keys)
    total_df, dkeyid2idx = id_mapping(total_df)
    dkeyid2idx["max_concepts"] = max_concepts

    extends, _, qs, cs, seqnum = calStatistics(total_df, stares, "extend multi")
    print("=" * 20)
    print(f"after extend multi, total interactions: {extends}, qs: {qs}, cs: {cs}, seqnum: {seqnum}")

    keyid_path = os.path.join(dname, "keyid2idx.json")
    with open(keyid_path, "w", encoding="utf8") as fout:
        json.dump(dkeyid2idx, fout)

    effective_keys.add("fold")
    config_keys = [key for key in ALL_KEYS if key in effective_keys]

    train_df, test_df = train_test_split(total_df, 0.2)
    splitdf = KFold_split(train_df, args.kfold)
    train_valid_csv = os.path.join(dname, "train_valid.csv")
    splitdf[config_keys].to_csv(train_valid_csv, index=None)
    ins, ss, qs, cs, seqnum = calStatistics(splitdf, stares, "original train+valid")
    print(f"train+valid original interactions num: {ins}, select num: {ss}, qs: {qs}, cs: {cs}, seqnum: {seqnum}")

    train_seq_fields = [key for key in ALL_KEYS if key in effective_keys or key == "selectmasks"]
    train_valid_sequences_csv = os.path.join(dname, "train_valid_sequences.csv")
    train_seq_rows = stream_write_rows(
        train_valid_sequences_csv,
        train_seq_fields,
        iter_fixed_sequences(splitdf, list(effective_keys), args.min_seq_len, args.maxlen),
    )
    print(f"wrote train_valid_sequences rows: {train_seq_rows}")

    test_df["fold"] = [-1] * test_df.shape[0]
    test_df["cidxs"] = get_inter_qidx(test_df)
    test_csv = os.path.join(dname, "test.csv")
    test_df[config_keys + ["cidxs"]].to_csv(test_csv, index=None)
    ins, ss, qs, cs, seqnum = calStatistics(test_df, stares, "test original")
    print(f"original test interactions num: {ins}, select num: {ss}, qs: {qs}, cs: {cs}, seqnum: {seqnum}")

    test_effective_keys = list(effective_keys) + ["cidxs"]
    test_seq_fields = [key for key in ALL_KEYS if key in test_effective_keys or key == "selectmasks"]
    test_sequences_csv = os.path.join(dname, "test_sequences.csv")
    test_seq_rows = stream_write_rows(
        test_sequences_csv,
        test_seq_fields,
        iter_fixed_sequences(test_df, test_effective_keys, args.min_seq_len, args.maxlen),
    )
    print(f"wrote test_sequences rows: {test_seq_rows}")

    test_window_csv = os.path.join(dname, "test_window_sequences.csv")
    test_window_rows = stream_write_rows(
        test_window_csv,
        test_seq_fields,
        iter_window_sequences(test_df, test_effective_keys, args.maxlen),
    )
    print(f"wrote test_window_sequences rows: {test_window_rows}")

    write_config_exact(
        dataset_name=args.dataset_name,
        dkeyid2idx=dkeyid2idx,
        effective_keys=effective_keys,
        dpath=dname,
        k=args.kfold,
        min_seq_len=args.min_seq_len,
        maxlen=args.maxlen,
    )

    print("=" * 20)
    print("Low-memory preprocessing finished.")
    print(f"train_valid.csv -> {train_valid_csv}")
    print(f"train_valid_sequences.csv -> {train_valid_sequences_csv}")
    print(f"test.csv -> {test_csv}")
    print(f"test_sequences.csv -> {test_sequences_csv}")
    print(f"test_window_sequences.csv -> {test_window_csv}")


if __name__ == "__main__":
    main()
