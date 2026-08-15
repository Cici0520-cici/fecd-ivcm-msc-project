import pandas as pd
from sklearn.model_selection import StratifiedKFold
import os 

# Read two csv files: 1.ivcm_image_matadata_with_times.csv & 2.ivcm_patient_list_with_genotypes.csv
df_images = pd.read_csv("/media/pontikos_nas2/MSc/For_full_dataset/ivcm_image_metadata_with_time_full_DEDUPED.csv")
df_groups = pd.read_csv("/media/pontikos_nas2/MSc/For_30patients_try/ivcm1_extracted/ivcm_patient_list_with_genotypes.csv")

# Select unique patient id from 1.ivcm_image_metadata_with_time.csv
unique_patient_ids_in_subset = df_images['patient_id'].unique()
print(f"found {len(unique_patient_ids_in_subset)} unique patient ID in ivcm_image_metadata_with_time")

# Convert the ID list into a pandas table
df_subset_patients = pd.DataFrame({
    'patient_id': unique_patient_ids_in_subset  
})

# Select patient_id and their group from 2.ivcm_patient_list_with_genotypes.csv
df_groups_cleaned = df_groups[['MEH num', 'Group']].copy()

# Change "MEH num" into "patient_id"
df_groups_cleaned.rename(columns={'MEH num': 'patient_id'}, inplace = True)

# Merge df_subset_patients and df_groups_cleaned
df_master_patient_list = pd.merge(
    df_subset_patients,
    df_groups_cleaned,
    on='patient_id',
    how='left'
)

# Check whether each patient has their group
missing_groups = df_master_patient_list['Group'].isnull().sum()
if missing_groups > 0:
    print(f"Warning: {missing_groups} patients don't find their groups in master lists") 
    df_master_patient_list['Group'] = df_master_patient_list['Group'].fillna('Unknown')
else:
    print("All the 30 patients find their groups. The master patient list is ready.")
    print(df_master_patient_list)

# K-Fold Cross Validation
N_SPLITS = 5
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42) 

# X is what we need to spilt (patients)
# Y is the reason we split the patients (Groups)
X_data = df_master_patient_list['patient_id']
y_labels = df_master_patient_list['Group']   

output_folder = "/media/pontikos_nas2/Msc/For_full_dataset/results_of_KFolderCrossValidation_DEDUPED_full" 
os.makedirs(output_folder, exist_ok=True)
print(f"--- Save result to: {output_folder} ---")


# Begin spliting the patients
fold_number = 1
for train_index, test_index in skf.split(X_data, y_labels):
    train_patient_ids = df_master_patient_list.iloc[train_index]['patient_id']
    test_patient_ids = df_master_patient_list.iloc[test_index]['patient_id']

    print(f"\n--- Fold (Bench) {fold_number} ---")
    print(f"  Number of patients in Test Set: {len(test_patient_ids)} ")
    print(f"  Patient id in Test Set: {list(test_patient_ids)}") 
    print(f"  Number of patients in Train Set: {len(train_patient_ids)}")
    print(f"  Patient id in Train Set: {list(train_patient_ids)}") 

    # Check the split performance in this bench
    print("  Distribution of 'Group' in this Fold (Test Set)")
    test_groups = df_master_patient_list.iloc[test_index]['Group']
    print(test_groups.value_counts().to_string()) 

    # Save the results of spliting patients as new CSV file
    train_menu_df = df_images[df_images['patient_id'].isin(train_patient_ids)]
    test_menu_df = df_images[df_images['patient_id'].isin(test_patient_ids)] 

    train_filename = os.path.join(output_folder, f"fold_{fold_number}_train_menu.csv")
    test_filename = os.path.join(output_folder, f"fold_{fold_number}_test_menu.csv")

    # Save files
    train_menu_df.to_csv(train_filename, index= False)
    test_menu_df.to_csv(test_filename, index= False)

    print(f"  Save {train_filename} sucessfully including {len(train_menu_df)} images")
    print(f"  Save {test_filename} sucessfully including {len(test_menu_df)} images")

    fold_number +=1

print("\n--- Finish! ---")