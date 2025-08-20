#!/usr/bin/env python3
import os
import subprocess
import json
import re
from pathlib import Path

# ------------------ CONFIG ------------------
INPUT_FASTA_DIR = "/mnt/speedy/achavan/Fab_project/Fab_CDR_mutations/FabLightCDRMutants_2025_08_19"
PARENT_DIR      = "/mnt/speedy/achavan/Fab_project/predict_all_complex_2025_08_19/light"
MODEL_DIR       = "/mnt/speedy/shared/alphafold_3_parameters"
DB_DIR          = "/mnt/speedy/shared/af3_db"
DOCKER_IMAGE    = "alphafold3"
ADDL_INFO       = "complex"

# Restrict to a single GPU (choose 0 or 1)
GPU_ID          = 1
# --------------------------------------------

Path(PARENT_DIR).mkdir(parents=True, exist_ok=True)

JOB_DIR_RE = re.compile(rf"^job_(\d{{3}})_(.+?)_{re.escape(ADDL_INFO)}$")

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

def build_header_to_seq(fasta_dir: str):
    mapping = {}
    for fp in list_fastas(fasta_dir):
        header, seq = parse_fasta_header_and_seq(fp)
        if header and seq:
            mapping[header] = seq
    return mapping

def scan_existing_jobs(parent_dir: str):
    """
    Returns:
      - jobs: list of dicts with keys {idx:int, header:str, dir:str, has_cif:bool}
      - max_idx: highest idx seen
    """
    jobs = []
    max_idx = 0
    for name in os.listdir(parent_dir):
        m = JOB_DIR_RE.match(name)
        if not m:
            continue
        idx = int(m.group(1))
        header = m.group(2)
        job_dir = os.path.join(parent_dir, name)
        max_idx = max(max_idx, idx)
        jobs.append({
            "idx": idx,
            "header": header,
            "dir": job_dir,
            "has_cif": has_model_cif(job_dir),
        })
    jobs.sort(key=lambda j: j["idx"])
    return jobs, max_idx

def has_model_cif(job_dir: str) -> bool:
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

def write_fold_input(job_dir: str, job_name: str, variable_chain_C: str):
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
                    "sequence": "EVQLVESGGGLVKPGGSLRLSCAASGFTFSSYSMSWVRQAPGKGLEWVSSISSSSSYIYYADSVKGRFTISRDNAKNSLYLQMNSLRAEDTAVYYCARGGDAYNYYYFDYWGQGTLVTVSSASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKRVEPKSC"
                }
            },
            {
                "protein": {
                    "id": "C",
                    "sequence": variable_chain_C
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

    docker_cmd = [
        "docker", "run", "--rm", "-t",
        "--gpus", f"device={GPU_ID}",  # expose exactly one GPU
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
    return subprocess.run(docker_cmd).returncode

def main():
    # Build FASTA header->sequence map once
    header_to_seq = build_header_to_seq(INPUT_FASTA_DIR)

    # First, scan existing jobs and figure out which are missing CIFs
    existing_jobs, max_idx = scan_existing_jobs(PARENT_DIR)
    existing_headers = {j["header"] for j in existing_jobs}

    # 1) PRIORITY: rerun existing jobs missing CIF, in ascending job index
    completed = 0
    rerun = 0
    skipped = 0
    failed = []

    unfinished = [j for j in existing_jobs if not j["has_cif"]]
    for j in unfinished:
        job_name = os.path.basename(j["dir"])
        header = j["header"]
        seq = header_to_seq.get(header)
        if not seq:
            print(f"[WARN] {job_name}: no sequence found for header '{header}' in FASTAs; skipping")
            continue

        ensure_dirs(j["dir"])
        if has_model_cif(j["dir"]):
            print(f"[SKIP] {job_name} (CIF now present)")
            skipped += 1
            continue

        json_path = write_fold_input(j["dir"], job_name, seq)
        print(f"[RERUN] {job_name}")
        rc = run_docker(j["dir"], json_path)
        if rc == 0 and has_model_cif(j["dir"]):
            completed += 1
            rerun += 1
        else:
            failed.append(job_name)

    # 2) NEW jobs: any FASTA headers not yet in existing job dirs
    next_idx = max_idx + 1
    new_headers = [h for h in sorted(header_to_seq.keys()) if h not in existing_headers]
    for header in new_headers:
        seq = header_to_seq[header]
        job_name = f"job_{next_idx:03d}_{header}_{ADDL_INFO}"
        job_dir  = os.path.join(PARENT_DIR, job_name)
        next_idx += 1

        ensure_dirs(job_dir)
        if has_model_cif(job_dir):
            print(f"[SKIP] {job_name} (CIF already present)")
            skipped += 1
            continue

        json_path = write_fold_input(job_dir, job_name, seq)
        print(f"[RUN  ] {job_name}")
        rc = run_docker(job_dir, json_path)
        if rc == 0 and has_model_cif(job_dir):
            completed += 1
        else:
            failed.append(job_name)

    # 3) Already-completed jobs (with CIF) were skipped implicitly
    already_done = sum(1 for j in existing_jobs if j["has_cif"])

    print("\nSummary:")
    print(f"  Completed (with CIF) this run : {completed}")
    print(f"  Reran existing jobs           : {rerun}")
    print(f"  Skipped (already had CIF)     : {already_done} existing + {skipped} during pass")
    if failed:
        print(f"  Failed: {len(failed)}")
        for jn in failed:
            print(f"    - {jn}")

if __name__ == "__main__":
    main()

