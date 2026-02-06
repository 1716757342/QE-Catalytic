

import torch
from transformers import AutoProcessor
import os
import json
import re
import csv
import yaml
from tqdm import tqdm
from typing import Optional, List, Union, Tuple
import numpy as np
import sys
from pathlib import Path
import random
from types import SimpleNamespace

# ==============================================================================
# --- Step 1: Environment setup and custom imports ---
# ==============================================================================
print("="*60)
print("📦 Setting up environment and importing custom modules...")

# --- Dynamic path setup (find custom classes) ---
# Ensure this script can locate the `qwen-vl-finetune` directory.
try:
    # Assume this script and 'qwen-vl-finetune' share the same parent directory.
    qwen_finetune_root = Path(__file__).resolve().parent / 'qwen-vl-finetune'
    if not qwen_finetune_root.is_dir():
        # If the layout is different, hard-code the correct path here.
        # qwen_finetune_root = Path("/path/to/your/Qwen2.5-VL-main/qwen-vl-finetune")
        raise FileNotFoundError
        
    if str(qwen_finetune_root) not in sys.path:
        sys.path.append(str(qwen_finetune_root))
    
    # Import the custom model class from the project.
    from qwenvl.train.train_qwen import Qwen2_5_VLForMolecule
    print("✅ Imported custom model class Qwen2_5_VLForMolecule.")

except (ImportError, FileNotFoundError) as e:
    print("❌ Error: Failed to import custom modules. Ensure this script can locate 'qwen-vl-finetune'.")
    print(f"   Tried path: {qwen_finetune_root}")
    print(f"   Details: {e}")
    sys.exit(1)

try:
    import ase.data
    import ase.io
    print("✅ ASE library found.")
except ImportError:
    print("❌ Error: 'ase' library not found. Run 'pip install ase'.")
    sys.exit(1)


# ==============================================================================
# --- Step 2: Configuration ---
# ==============================================================================
print("\n" + "="*60)
print("⚙️  Loading configuration...")


# FINETUNED_MODEL_PATH = "/home/liyanjie/Qwen2.5_vl_EQU2-pre2_cell/Qwen2.5-VL-main/checkpoints/Qwen-fintune-eqt-7b-cell-merged-fin340k-lora24k"
FINETUNED_MODEL_PATH = "/home/dataset-local/liyanjie/Qwen2.5-VL-main/checkpoints/Qwen-fintune-eqt-mlp-3b-CIF-340k-24k-design-V3"
JSON_DATA_PATH = "/home/dataset-local/liyanjie/Qwen2.5-VL-main/final_training_data_test_2k.json"
CSV_OUTPUT_PATH = "final_evaluation_report_cell_60.csv"
NUM_SAMPLES_TO_TEST = 100 # Set to None to evaluate all samples
OUTLIER_THRESHOLD = 38 # Absolute error above this is considered an outlier

print(f"   - Model path: {FINETUNED_MODEL_PATH}")

# ==============================================================================
# --- Step 3: Model and processor initialization ---
# ==============================================================================
print("\n" + "="*60)
print("🚀 Initializing model...")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") # Use cuda:0 (first visible GPU)
print(f"   - Device: {device}")

try:
    # from_pretrained loads the fine-tuned visual module weights automatically.
    model = Qwen2_5_VLForMolecule.from_pretrained(
        FINETUNED_MODEL_PATH, 
        torch_dtype=torch.bfloat16, 
        trust_remote_code=True # Allow loading custom project code
    ).to(device).eval()
    
    processor = AutoProcessor.from_pretrained(FINETUNED_MODEL_PATH, trust_remote_code=True)
    IMAGE_TOKEN = "<image>"
    print("✅ Model and processor initialized with fine-tuned weights.")
except Exception as e:
    print(f"❌ Initialization failed: {e}")
    sys.exit(1)

# --- Data loading and helper functions ---
print("\n" + "="*60)
print("📚 Loading data...")
try:
    with open(JSON_DATA_PATH, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    if NUM_SAMPLES_TO_TEST is not None and len(all_data) > NUM_SAMPLES_TO_TEST:
        print(f"   - Total samples: {len(all_data)}. Randomly testing {NUM_SAMPLES_TO_TEST} samples.")
        all_data = random.sample(all_data, NUM_SAMPLES_TO_TEST)
    else:
        print(f"   - Evaluating all {len(all_data)} samples.")
except Exception as e:
    print(f"❌ Failed to load data: {e}")
    sys.exit(1)

def parse_numerical_value(text: str) -> Optional[float]:
    """Extract the last floating-point number from a string."""
    matches = re.findall(r"[-+]?\d*\.\d+|\d+", text)
    return float(matches[-1]) if matches else None

# --- Unified batch evaluation loop ---
def run_unified_batch_evaluation():
    results_by_type = {
        '3D_Molecule_Input': {'errors': [], 'success': 0, 'fail': 0, 'outliers': 0},
        'Text_Only_Input': {'errors': [], 'success': 0, 'fail': 0, 'outliers': 0}
    }
    
    print("\n" + "="*60)
    print("📊 Starting unified batch evaluation...")
    
    with open(CSV_OUTPUT_PATH, 'w', newline='', encoding='utf-8') as csv_file:
        csv_writer = csv.writer(csv_file)
        header = ['ID', 'Input Type', 'Question', 'Model Prediction', 'Ground Truth', 'Absolute Error', 'Status']
        csv_writer.writerow(header)

        progress_bar = tqdm(all_data, desc="Evaluation progress", unit="items")

        for item in progress_bar:
            item_id = item.get('id', 'N/A')
            question_with_placeholder = item['conversations'][0]['value']
            true_response = item['conversations'][1]['value']
            
            is_3d_input = 'molecule' in item and item.get('molecule')
            input_type = '3D_Molecule_Input' if is_3d_input else 'Text_Only_Input'
            
            model_inputs = {}
            response_text, status = "", "Success"
            abs_error = 'N/A'

            try:
                if is_3d_input:
                    molecule_data = item['molecule']
                    num_atoms = len(molecule_data['z'])
                    
                    # Remove placeholders to get plain text
                    clean_question_text = question_with_placeholder.replace(IMAGE_TOKEN, "").strip()
                    prompt_text = f"{IMAGE_TOKEN * num_atoms}\n{clean_question_text}"
                    
                    model_inputs['atomic_numbers'] = torch.tensor(molecule_data['z'], dtype=torch.long).unsqueeze(0)
                    model_inputs['coordinates'] = torch.tensor(molecule_data['pos'], dtype=torch.float32).unsqueeze(0)
                    model_inputs['molecule_mask'] = torch.ones(num_atoms, dtype=torch.bool).unsqueeze(0)
                    
                    if 'cell' in molecule_data and molecule_data['cell']:
                        model_inputs['cell'] = torch.tensor(molecule_data['cell'], dtype=torch.float32).unsqueeze(0)
                else:
                    prompt_text = question_with_placeholder
                
                chat_history = [{"role": "user", "content": prompt_text}]
                templated_text = processor.tokenizer.apply_chat_template(chat_history, tokenize=False, add_generation_prompt=True)
                text_inputs = processor.tokenizer([templated_text], return_tensors="pt")
                model_inputs.update(text_inputs)
                
                with torch.no_grad():
                    generated_ids = model.generate(
                        **{k: v.to(device) for k, v in model_inputs.items()}, 
                        max_new_tokens=128,
                        pad_token_id=processor.tokenizer.pad_token_id
                    )
                
                response_ids = generated_ids[0][len(model_inputs['input_ids'][0]):]
                response_text = processor.tokenizer.decode(response_ids, skip_special_tokens=True).strip()
                
                predicted_value = parse_numerical_value(response_text)
                true_value = parse_numerical_value(true_response)
                
                if true_value is not None and predicted_value is not None:
                    abs_error = abs(predicted_value - true_value)
                    
                    if abs_error > OUTLIER_THRESHOLD:
                        status = 'Success (Outlier)'
                        results_by_type[input_type]['outliers'] += 1
                    else:
                        results_by_type[input_type]['errors'].append(abs_error)
                    
                    results_by_type[input_type]['success'] += 1
                else:
                    status = 'Failed: Unable to parse value'
                    results_by_type[input_type]['fail'] += 1
                    
            except Exception as e:
                status = f'Failed: {e}'
                results_by_type[input_type]['fail'] += 1

            csv_writer.writerow([item_id, input_type, question_with_placeholder, response_text, true_response, abs_error, status])
            
            postfix_stats = {}
            for type_name, results in results_by_type.items():
                if results['errors']:
                    mae = np.mean(results['errors'])
                    postfix_stats[f"MAE_{type_name.split('_')[0]}"] = f"{mae:.4f}"
            if postfix_stats:
                progress_bar.set_postfix(postfix_stats)

    return results_by_type

# --- Main execution and report generation ---
def print_metrics_report(title, results):
    """Print a detailed metrics report."""
    total_processed = results['success'] + results['fail']
    if total_processed == 0: return

    print(f"\n--- Task Type: {title.replace('_', ' ')} ---")
    print(f"   Total processed: {total_processed}")
    print(f"   Success (parsable): {results['success']}")
    print(f"   Failed (unparsable/error): {results['fail']}")
    
    if results['errors']:
        errors_np = np.array(results['errors'])
        stats_sample_count = len(errors_np) 
        
        print(f"   Outliers removed: {results['outliers']} (error > {OUTLIER_THRESHOLD})")
        print(f"   Samples used for stats: {stats_sample_count}")
        
        print(f"\n   📊 Error statistics (based on {stats_sample_count} samples):")
        print(f"      - Mean absolute error (MAE): {np.mean(errors_np):.8f}")
        print(f"      - Median absolute error:     {np.median(errors_np):.8f}")
        print(f"      - Error std dev:             {np.std(errors_np):.8f}")
        print(f"      - Min error:                 {np.min(errors_np):.8f}")
        print(f"      - Max error:                 {np.max(errors_np):.8f}")
        
        error_ranges = [
            (0, 0.01, "< 0.01"), (0.01, 0.1, "0.01-0.1"),
            (0.1, 1.0, "0.1-1.0"), (1.0, float('inf'), "> 1.0")
        ]
        print(f"\n   📈 Error distribution (based on {stats_sample_count} samples):")
        for min_err, max_err, label in error_ranges:
            count = np.sum((errors_np >= min_err) & (errors_np < max_err))
            if stats_sample_count > 0:
                percentage = count / stats_sample_count * 100
                print(f"      - {label.ljust(10)}: {count} samples ({percentage:.1f}%)")
    else:
        print(f"   Outliers removed: {results['outliers']}")
        print("\n   📊 No valid samples for error statistics.")


if __name__ == "__main__":
    results_by_type = run_unified_batch_evaluation()
    
    print("\n" + "="*60)
    print("📋 Unified Evaluation Summary")
    print("="*60)
    
    print_metrics_report("3D_Molecule_Input", results_by_type["3D_Molecule_Input"])
    print_metrics_report("Text_Only_Input", results_by_type["Text_Only_Input"])
    
    print(f"\n✅ Detailed per-sample report saved to: {CSV_OUTPUT_PATH}")
    print("="*60)