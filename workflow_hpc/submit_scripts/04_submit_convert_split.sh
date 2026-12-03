#!/bin/bash
#SBATCH --job-name=prepare_raw
#SBATCH --chdir=/work/phalempi
#SBATCH --output=/work/%u/%x-%A-%a.log        #/work/user/job-name/jobid
#SBATCH --partition=compute
#SBATCH --time=20
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1                  ## 1 CPU per image
#SBATCH --mem-per-cpu=50G                  ## 10*10=200GB

##  loading Python version 3.10
module load foss/2022b Python/3.10.8

##  activating  the virtual environment
source /home/phalempi/venv310/bin/activate # modify with your paths

## set path to find scripts 
cd /home/phalempi/nnUNet4SoilXrayCT/workflow_hpc/

## retrieve file paths from __path__.py (in pwd)
input_dir_images=/home/phalempi/data/to_predict_tif

# Initialize an empty list
file_list=()
# Loop through all files in the folder and add them to the list
# this works assuming that grayscale and annotations have the same name but are located in different folders!
for file in "$input_dir_images"/*; do
    # Check if it's a file (not a directory)
    if [ -f "$file" ]; then
        file_list+=("$(basename "$file")")
    fi
done

## Prepare raw data /!\ modify input args
python convert_and_split_for_inference_hpc.py -i "$input_dir_images"/"${file_list[$SLURM_ARRAY_TASK_ID]}" -o /home/phalempi/data/to_predict_splits -s 8 -m /work/phalempi//nnUNet_results/Dataset777_GCEF/nnUNetTrainer_betterIgnoreSampling__nnUNetResEncUNetPlans_M40G__3d_fullres
