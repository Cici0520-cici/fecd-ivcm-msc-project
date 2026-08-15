import pandas as pd
import imagehash
import numpy as np
from tqdm import tqdm
from pathlib import Path
import sys
import shutil
import os

# --- 1. Configuration and Paths ---

# (INPUT 1) Path to the final output of Script C
INPUT_CLEAN_METADATA = Path("/media/pontikos_nas2/MSc/For_full_dataset/ivcm_image_metadata_with_time_full.csv")

# (INPUT 2) Patient group list for analysis
INPUT_GENOTYPES = Path("/media/pontikos_nas2/MSc/For_30patients_try/ivcm1_extracted/ivcm_patient_list_with_genotypes.csv")

# (INPUT 3) The root folder of the raw images
SOURCE_IMAGE_ROOT = Path("/media/pontikos_nas2/MSc/For_full_dataset/ivcm_images_metadata_full")

# (OUTPUT 1) Final clean output (Deduplicated Master Menu)
OUTPUT_CSV = Path("/media/pontikos_nas2/MSc/For_full_dataset/ivcm_image_metadata_with_time_full_DEDUPED.csv")

# (OUTPUT 2) Evidence folder root (Saved to your HOME directory)
EVIDENCE_ROOT = Path("/home/schen/deduplication_evidence")

# (Setting) pHash Hamming distance threshold
PHASH_THRESHOLD = 5
NUM_VISUAL_SAMPLES = 100

# --- 2. Helper Function: Get Group Distribution ---

def get_group_distribution(df, df_groups):
    if df.empty: return pd.Series(dtype='int')
    df_groups_simple = df_groups[['MEH num', 'Group']].copy()
    df_groups_simple.rename(columns={'MEH num': 'patient_id'}, inplace=True)
    df['patient_id'] = df['patient_id'].astype(str)
    df_groups_simple['patient_id'] = df_groups_simple['patient_id'].astype(str)
    df_merged = pd.merge(df, df_groups_simple, on='patient_id', how='left')
    df_merged['Group'] = df_merged['Group'].fillna('Unknown')
    return df_merged['Group'].value_counts()

# --- 3. Main Processing Logic ---
print(f"--- Script Start: FINAL Deduplication (With Exact Pairs) ---")

# Load data
try:
    df = pd.read_csv(INPUT_CLEAN_METADATA)
    df_groups = pd.read_csv(INPUT_GENOTYPES)
except Exception as e:
    print(f"Error loading files: {e}")
    sys.exit(1)

df_original = df.copy()
print(f"Original image count: {len(df)}")

# Prepare evidence folders
if EVIDENCE_ROOT.exists(): shutil.rmtree(EVIDENCE_ROOT)
EVIDENCE_ROOT.mkdir(parents=True, exist_ok=True)
(EVIDENCE_ROOT / "1_Exact_Duplicates_Comparison").mkdir() 
(EVIDENCE_ROOT / "2_Near_Duplicates_Comparison").mkdir()  

print("-" * 30)

# --- Step 1: Exact Deduplication (SHA-256) ---
print("Step 1: Removing Exact Duplicates (SHA-256)...")

exact_dupes_mask = df.duplicated(subset=['hash_sha256'], keep='first')
exact_dupes_indices = df[exact_dupes_mask].index
df_clean = df[~exact_dupes_mask].copy()

print(f"  >> Found {len(exact_dupes_indices)} exact duplicates.")

print(f"  >> Generating {NUM_VISUAL_SAMPLES} visual pairs for EXACT duplicates...")

for i, remove_idx in enumerate(exact_dupes_indices[:NUM_VISUAL_SAMPLES]):
    removed_row = df.loc[remove_idx]
    sha_hash = removed_row['hash_sha256']
    
    matching_rows = df[df['hash_sha256'] == sha_hash]
    keep_idx = matching_rows.index[0] 
    
    if keep_idx == remove_idx:
        continue

    keep_src = SOURCE_IMAGE_ROOT / df.loc[keep_idx, 'image_path']
    rem_src = SOURCE_IMAGE_ROOT / df.loc[remove_idx, 'image_path']
    
    if keep_src.exists() and rem_src.exists():
        pair_dir = EVIDENCE_ROOT / "1_Exact_Duplicates_Comparison" / f"Pair_{i+1:03d}"
        pair_dir.mkdir()
        
        shutil.copy(keep_src, pair_dir / f"KEPT_{keep_src.name}")
        shutil.copy(rem_src, pair_dir / f"REMOVED_{rem_src.name}")

print("-" * 30)

# --- Step 2: Perceptual Deduplication (pHash) - FAST VERSION ---
print("Step 2: Removing Near-Duplicates (pHash) using Matrix Acceleration...")

print("  >> Converting hashes to matrix...")
def hex_to_bool_array(hex_str):
    hash_obj = imagehash.hex_to_hash(str(hex_str))
    return hash_obj.hash.flatten()

hash_matrix = np.vstack(df_clean['hash_phash'].apply(hex_to_bool_array).values)

indices = df_clean.index.tolist()
indices_to_drop = set()
comparison_pairs = [] 
n_samples = len(hash_matrix)

print(f"  >> Starting fast comparison...")

for i in tqdm(range(n_samples), desc="Fast Comparing"):
    if indices[i] in indices_to_drop:
        continue
    
    diffs = np.count_nonzero(hash_matrix[i] != hash_matrix[i+1:], axis=1)
    match_rel_indices = np.where(diffs < PHASH_THRESHOLD)[0]
    
    for rel_idx in match_rel_indices:
        actual_j_idx = i + 1 + rel_idx
        original_index_j = indices[actual_j_idx]
        
        if original_index_j not in indices_to_drop:
            indices_to_drop.add(original_index_j)
            
            comparison_pairs.append({
                'keep_idx': indices[i],
                'remove_idx': original_index_j,
                'distance': diffs[rel_idx]
            })

removed_count_near = len(indices_to_drop)
df_final = df_clean.drop(index=list(indices_to_drop))

print(f"  >> Found {removed_count_near} near-duplicates.")

# --- Step 2.2: Generate Comparison Pairs for Near Duplicates ---
print(f"  >> Generating {NUM_VISUAL_SAMPLES} visual pairs for NEAR duplicates...")
for i, item in enumerate(comparison_pairs[:NUM_VISUAL_SAMPLES]):
    keep_src = SOURCE_IMAGE_ROOT / df_clean.loc[item['keep_idx'], 'image_path']
    rem_src = SOURCE_IMAGE_ROOT / df_clean.loc[item['remove_idx'], 'image_path']
    
    if keep_src.exists() and rem_src.exists():
        pair_dir = EVIDENCE_ROOT / "2_Near_Duplicates_Comparison" / f"Pair_{i+1:03d}_Dist_{item['distance']}"
        pair_dir.mkdir()
        shutil.copy(keep_src, pair_dir / f"KEPT_{keep_src.name}")
        shutil.copy(rem_src, pair_dir / f"REMOVED_{rem_src.name}")

print("-" * 30)

# --- Step 3: Distribution Analysis ---
print("Step 3: Analyzing impact on sample distribution...")

dist_orig = get_group_distribution(df_original, df_groups)
dist_final = get_group_distribution(df_final, df_groups)

comparison_df = pd.DataFrame({
    'Original': dist_orig,
    'Final': dist_final,
    'Removed_Count': dist_orig - dist_final,
    'Removed_Percent': ((dist_orig - dist_final) / dist_orig * 100).round(2)
}).sort_values('Original', ascending=False)

print("\n[Group Distribution Change]")
print(comparison_df.to_string())

comparison_df.to_csv(EVIDENCE_ROOT / "distribution_analysis.csv")

# --- Step 4: Logging and Saving ---
print("Step 4: Saving logs and final menu...")

# Log Exact Duplicates (NEW Logic to find 'kept' path)
log_rows = []
for idx in exact_dupes_indices: 
    removed_row = df.loc[idx]
    matching_kept = df[(df['hash_sha256'] == removed_row['hash_sha256']) & (~df.index.isin(exact_dupes_indices))]
    kept_path = matching_kept.iloc[0]['image_path'] if not matching_kept.empty else "Unknown"

    log_rows.append({
        'removed_image_path': removed_row['image_path'],
        'keeping_image_path': kept_path,
        'hash_distance': 0,
        'removal_reason': 'Exact_SHA256'
    })

# Log Near Duplicates
for item in comparison_pairs:
    log_rows.append({
        'removed_image_path': df_clean.loc[item['remove_idx'], 'image_path'],
        'keeping_image_path': df_clean.loc[item['keep_idx'], 'image_path'],
        'hash_distance': item['distance'],
        'removal_reason': 'Perceptual_pHash'
    })

log_df = pd.DataFrame(log_rows)
log_df.to_csv(EVIDENCE_ROOT / "removed_images_log.csv", index=False)

df_final.to_csv(OUTPUT_CSV, index=False)

print(f"\nDONE!")
print(f"Evidence Folder: {EVIDENCE_ROOT}")
print(f"Please COPY the evidence folder to the NAS manually.")