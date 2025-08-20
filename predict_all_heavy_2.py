#!/usr/bin/env python3
import os
import subprocess
import json
import re
from pathlib import Path

# ------------------ CONFIG ------------------
INPUT_FASTA_DIR = "/mnt/speedy/achavan/Fab_project/Fab_CDR_mutations/FabHeavyCDRMutants_2025_08_19"
PARENT_DIR      = "/mnt/speedy/achavan/Fab_project/predict_all_complex_2025_08_19/heavy"
MODEL_DIR       = "/mnt/speedy/shared/alphafold_3_parameters"
DB_DIR          = "/mnt/speedy/shared/af3_db"
DOCKER_IMAGE    = "alphafold3"
ADDL_INFO       = "complex"

# Restrict to a single GPU (choose 0 or 1)
GPU_ID          = 0   # <<< set to 0 or 1
# --------------------------------------------

Path(PARENT_DIR).mkdir(parents=True, exist_ok=True)

def list_fastas(dir_path: str):
    files = []
    for f in os.listdir(dir_path):
        if f.startswith("."):
            continue
        if f.endswith(".fasta") or f.endswith(".fa"):
            files.append(os.path.join(dir_path, f))
    return sorted(files)

def parse_fasta_header_and_seq(fp: str):
    header = None
    seq = []
    with open(fp) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                header = line[1:].strip()
            else:
                seq.append(line)
    seq = "".join(seq)
    return header, seq

def find_existing_job_dir(parent_dir: str, header: str, addl: str):
    """
    Return full path to existing job dir matching *_<header>_<addl>, or None.
    """
    target_suffix = f"_{header}_{addl}"
    for name in os.listdir(parent_dir):
        if not name.startswith("job_"):
            continue
        if name.endswith(target_suffix):
            full = os.path.join(parent_dir, name)
            if os.path.isdir(full):
                return full
    return None

def next_job_index(parent_dir: str) -> int:
    """
    Find the next available numeric index based on existing job_* dirs.
    """
    max_idx = 0
    pat = re.compile(r"^job_(\d{3})_")
    for name in os.listdir(parent_dir):
        m = pat.match(name)
        if m:
            try:
                idx = int(m.group(1))
                max_idx = max(max_idx, idx)
            except ValueError:
                pass
    return max_idx + 1

def has_model_cif(job_dir: str) -> bool:
    """
    True if any '*_model.cif' exists recursively under job_dir/output.
    """
    out_dir = os.path.join(job_dir, "output")
    if not os.path.isdir(out_dir):
        return False
    for dpath, _, fnames in os.walk(out_dir):
        for fn in fnames:
            if fn.casefold().endswith("_model.cif"):
                return True
    return False

def ensure_dirs(job_dir: str):
    os.makedirs(os.path.join(job_dir, "input"), exist_ok=True)
    os.makedirs(os.path.join(job_dir, "output"), exist_ok=True)

def write_fold_input(job_dir: str, job_name: str, variable_chain_B: str):
    input_dir = os.path.join(job_dir, "input")
    json_path = os.path.join(input_dir, "fold_input.json")

    json_data = {
        "name": job_name,
        "modelSeeds": [42],
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": "TQVCTGTDMKLRLPASPETHLDMLRHLYQGCQVVQGNLELTYLPTNASLSFLQDIQEVQGYVLIAHNQVRQVPLQRLRIVRGTQLFEDNYALAVLDNGDPLNNTTPVTGASPGGLRELQLRSLTEILKGGVLIQRNPQLCYQDTILWKDIFHKNNQLALTLIDTNRSRACHPCSPMCKGSRCWGESSEDCQSLTRTVCAGGCARCKGPLPTDCCHEQCAAGCTGPKHSDCLACLHFNHSGICELHCPALVTYNTDTFESMPNPEGRYTFGASCVTACPYNYLSTDVGSCTLVCPLHNQEVTAEDGTQRCEKCSKPCARVCYGLGMEHLREVRAVTSANIQEFAGCKKIFGSLAFLPESFDGDPASNTAPLQPEQLQVFETLEEITGYLYISAWPDSLPDLSVFQNLQVIRGRILHNGAYSLTLQGLGISWLGLRSLRELGSGLALIHHNTHLCFVHTVPWDQLFRNPHQALLHTANRPEDECVGEGLACHQLCARGHCWGPGPTQCVNCSQFLRGQECVEECRVLQGLPREYVNARHCLPCHPECQPQNGSVTCFGPEADQCVACAHYKDPPFCVARCPSGVKPDLSYMPIWKFPDEEGACQPCPINCTHSCVDLDDKGCPAEQRASPLT"
                }
            },
            {
                "protein": {
                    "id": "B",
                    "sequence": variable_chain_B
                }
            },
            {
                "protein": {
                    "id": "C",
                    "sequence": "DIVMTQTPLSLSVTPGQPASISCKSSQSVFFRSNNKNILAWYLQKPGQPPQLLIYWASSRESGVPDRFSGSGSGTDFTLKISRVEAEDVGVYYCQQYFGSPFTFGPGTKVDIKRTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYEKHKVYACEVTHQGLSSPVTKSFNRGEC"
                }
            }
        ],
        "dialect": "alphafold3",
        "version": 3
    }

    with open(json_path, "w") as jf:
        json.dump(json_data, jf)
    return json_path

def run_docker(job_dir: str, json_path: str) -> int:
    input_dir  = os.path.join(job_dir, "input")
    output_dir = os.path.join(job_dir, "output")

    # Pin to a single GPU via docker --gpus device=<GPU_ID> and CUDA_VISIBLE_DEVICES
    docker_cmd = [
        "docker", "run", "--rm", "-t",
        "--gpus", f"device={GPU_ID}",
        "--volume", f"{input_dir}:/root/af_input",
        "--volume", f"{output_dir}:/root/af_output",
        "--volume", f"{MODEL_DIR}:/root/models",
        "--volume", f"{DB_DIR}:/root/public_databases",
        DOCKER_IMAGE,
        "python", "run_alphafold.py",
        "--json_path=/root/af_input/fold_input.json",
        "--model_dir=/root/models",
        "--db_dir=/root/public_databases",
        "--output_dir=/root/af_output",
    ]

    # Run and return code
    proc = subprocess.run(docker_cmd)
    return proc.returncode

def main():
    fasta_files = list_fastas(INPUT_FASTA_DIR)
    total_jobs = len(fasta_files)
    completed = 0
    rerun = 0
    skipped = 0
    failed = []

    print(f"Found {total_jobs} FASTA files in {INPUT_FASTA_DIR}")
    # For consistent behavior across runs, iterate in sorted order
    for fasta_path in fasta_files:
        header, sequence = parse_fasta_header_and_seq(fasta_path)
        if not header or not sequence:
            print(f"Skipping {os.path.basename(fasta_path)} (no header or sequence)")
            continue

        # Reuse existing dir if present; else create a new one with next index
        existing = find_existing_job_dir(PARENT_DIR, header, ADDL_INFO)
        if existing:
            job_dir = existing
            job_name = os.path.basename(job_dir)
        else:
            idx = next_job_index(PARENT_DIR)
            job_name = f"job_{idx:03d}_{header}_{ADDL_INFO}"
            job_dir = os.path.join(PARENT_DIR, job_name)

        ensure_dirs(job_dir)

        if has_model_cif(job_dir):
            print(f"[SKIP] {job_name} (CIF already present)")
            skipped += 1
            continue

        # Write/refresh input JSON (safe to overwrite)
        json_path = write_fold_input(job_dir, job_name, sequence)

        # Run (or rerun) the job
        already_existed = (existing is not None)
        label = "RERUN" if already_existed else "RUN  "
        print(f"[{label}] {job_name}")
        rc = run_docker(job_dir, json_path)

        if rc == 0 and has_model_cif(job_dir):
            completed += 1
            if already_existed:
                rerun += 1
        else:
            failed.append(job_name)

    print("\nSummary:")
    print(f"  Completed (with CIF): {completed}")
    print(f"  Reran existing jobs : {rerun}")
    print(f"  Skipped (already had CIF): {skipped}")
    if failed:
        print(f"  Failed: {len(failed)}")
        for j in failed:
            print(f"    - {j}")

if __name__ == "__main__":
    main()

