import os
import sys
import json
import torch
from pathlib import Path
from typing import Dict, Any, Optional, List
from threading import Thread

from transformers import AutoProcessor, TextIteratorStreamer

# ==============================================================================
# 1) Environment setup and custom imports
# ==============================================================================
print("=" * 60)
print("📦 Setting up environment and importing custom modules...")

try:
    # Assume this script and 'qwen-vl-finetune' share the same parent directory.
    qwen_finetune_root = Path(__file__).resolve().parent / "qwen-vl-finetune"
    if not qwen_finetune_root.is_dir():
        raise FileNotFoundError(f"Cannot find directory: {qwen_finetune_root}")

    if str(qwen_finetune_root) not in sys.path:
        sys.path.append(str(qwen_finetune_root))

    from qwenvl.train.train_qwen import Qwen2_5_VLForMolecule
    print("✅ Imported Qwen2_5_VLForMolecule.")
except Exception as e:
    print("❌ Failed to import custom modules.")
    print(f"   Tried path: {qwen_finetune_root}")
    print(f"   Error: {e}")
    sys.exit(1)

# ==============================================================================
# 2) Configuration
# ==============================================================================
FINETUNED_MODEL_PATH = "/home/dataset-local/liyanjie/Qwen2.5-VL-main/checkpoints/Qwen-fintune-eqt-mlp-3b-CIF-340k-design-V3/checkpoint-135000"
JSON_DATA_PATH = "/home/dataset-local/liyanjie/Qwen2.5-VL-main/data_many_turn/training_data_single_turns_20_cell_with_inverse_design_v2.json"

# GPU mapping: keep the first visible GPU as cuda:0.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Max output length (adjust if needed)
MAX_NEW_TOKENS = 9000

IMAGE_TOKEN = "<image>"

print("=" * 60)
print("⚙️  Config")
print(f"   - Model path: {FINETUNED_MODEL_PATH}")
print(f"   - JSON path : {JSON_DATA_PATH}")
print(f"   - Device    : {device}")
print(f"   - Max tokens: {MAX_NEW_TOKENS}")

# ==============================================================================
# 3) Model and processor initialization
# ==============================================================================
print("=" * 60)
print("🚀 Initializing model/processor...")

try:
    model = Qwen2_5_VLForMolecule.from_pretrained(
        FINETUNED_MODEL_PATH,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device).eval()

    processor = AutoProcessor.from_pretrained(
        FINETUNED_MODEL_PATH,
        trust_remote_code=True
    )

    # pad_token fallback
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    print("✅ Model and processor are ready.")
except Exception as e:
    print(f"❌ Initialization failed: {e}")
    sys.exit(1)

# ==============================================================================
# 4) Data loading: build id -> item index
# ==============================================================================
print("=" * 60)
print("📚 Loading JSON data...")

try:
    with open(JSON_DATA_PATH, "r", encoding="utf-8") as f:
        all_data: List[Dict[str, Any]] = json.load(f)
except Exception as e:
    print(f"❌ Failed to load JSON: {e}")
    sys.exit(1)

id2item: Dict[str, Dict[str, Any]] = {}
for it in all_data:
    if "id" in it:
        id2item[it["id"]] = it

print(f"✅ Loaded {len(all_data)} items, indexed {len(id2item)} ids.")


def has_molecule_data(item: Dict[str, Any]) -> bool:
    """
    Check whether the sample contains a valid molecule field.
    """
    return "molecule" in item and item["molecule"] and "z" in item["molecule"] and "pos" in item["molecule"]


def build_3d_inputs_from_item(item: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """
    Build 3D input tensors from item['molecule']:
      - atomic_numbers: (1, N)
      - coordinates:    (1, N, 3)
      - molecule_mask:  (1, N)
      - cell:           (1, 6)  (optional)
    """
    if not has_molecule_data(item):
        raise ValueError("This item has no valid 'molecule' field.")

    mol = item["molecule"]
    z = torch.tensor(mol["z"], dtype=torch.long).unsqueeze(0)          # (1, N)
    pos = torch.tensor(mol["pos"], dtype=torch.float32).unsqueeze(0)   # (1, N, 3)
    n = z.shape[1]
    mask = torch.ones(n, dtype=torch.bool).unsqueeze(0)                # (1, N)

    model_inputs = {
        "atomic_numbers": z,
        "coordinates": pos,
        "molecule_mask": mask,
    }

    # cell: [a,b,c,alpha,beta,gamma] -> (1, 6)
    if "cell" in mol and mol["cell"]:
        cell = torch.tensor(mol["cell"], dtype=torch.float32).unsqueeze(0)
        model_inputs["cell"] = cell

    return model_inputs


def detect_multimodal_mode(item: Dict[str, Any]) -> bool:
    """
    Detect whether the training sample is multimodal (contains <image> tokens).
    """
    conv = item.get("conversations", [])
    if conv and isinstance(conv, list):
        for c in conv:
            if c.get("from") in ("human", "user"):
                content = c.get("value", "")
                if IMAGE_TOKEN in content:
                    return True
    return False


def make_user_prompt(question: str, num_atoms: int = 0, multimodal: bool = False) -> str:
    """
    Add <image> tokens based on the multimodal flag.
    
    Args:
        question: User input question.
        num_atoms: Number of atoms in the molecule (multimodal only).
        multimodal: Whether to use multimodal mode (add <image> tokens).
    
    Returns:
        Formatted prompt.
    """
    clean_q = question.replace(IMAGE_TOKEN, "").strip()
    
    if multimodal and num_atoms > 0:
        # Multimodal: add image tokens
        return f"{IMAGE_TOKEN * num_atoms}\n{clean_q}"
    else:
        # Text-only: no image tokens
        return clean_q


def print_item_brief(item: Dict[str, Any], multimodal: bool, has_molecule: bool) -> None:
    """
    Print a brief summary of the sample.
    """
    item_id = item.get("id", "N/A")
    
    if has_molecule:
        mol = item.get("molecule", {}) or {}
        n_atoms = len(mol.get("z", [])) if "z" in mol else 0
        has_cell = bool(mol.get("cell", None))
        print(f"Current sample ID: {item_id}")
        print("Mode: Multimodal")
        print(f"Atoms: {n_atoms} | Cell: {'Yes' if has_cell else 'No'}")
    else:
        print(f"Current sample ID: {item_id}")
        print("Mode: Text-only")
    
    detected_mode = "Multimodal" if detect_multimodal_mode(item) else "Text-only"
    current_mode = "Multimodal" if multimodal else "Text-only"
    print(f"Training data mode: {detected_mode}")
    print(f"Current mode: {current_mode}")
    
    conv = item.get("conversations", [])
    if conv and isinstance(conv, list):
        first_human = None
        for c in conv:
            if c.get("from") in ("human", "user"):
                first_human = c.get("value", "")
                break
        if first_human:
            preview = first_human.replace("\n", " ")[:160]
            print(f"Example user message (truncated): {preview}...")


def generate_one_turn_streaming(
    chat_history: List[Dict[str, str]],
    model_inputs_3d: Optional[Dict[str, torch.Tensor]] = None,
    max_new_tokens: int = 9000,
) -> str:
    """
    Stream autoregressive generation via TextIteratorStreamer:
      - Run model.generate in a background thread
      - Stream tokens in the main thread
    
    Args:
        chat_history: Conversation history.
        model_inputs_3d: Optional 3D inputs (None for text-only mode).
        max_new_tokens: Max number of generated tokens.
    
    Returns:
        Full assistant response for this turn (to append to chat_history).
    """
    templated_text = processor.tokenizer.apply_chat_template(
        chat_history,
        tokenize=False,
        add_generation_prompt=True
    )
    text_inputs = processor.tokenizer([templated_text], return_tensors="pt")

    # Merge 3D + text inputs (if any)
    model_inputs: Dict[str, torch.Tensor] = {}
    if model_inputs_3d is not None:
        model_inputs.update(model_inputs_3d)
    model_inputs.update(text_inputs)

    streamer = TextIteratorStreamer(
        processor.tokenizer,
        skip_prompt=True,
        skip_special_tokens=True
    )

    gen_kwargs = dict(
        **{k: v.to(device) for k, v in model_inputs.items()},
        max_new_tokens=max_new_tokens,
        pad_token_id=processor.tokenizer.pad_token_id,
        streamer=streamer,
    )

    # Run generate in the background
    t = Thread(target=model.generate, kwargs=gen_kwargs, daemon=True)
    t.start()

    # Stream output in the main thread
    full_text = ""
    for chunk in streamer:
        print(chunk, end="", flush=True)
        full_text += chunk

    t.join()
    return full_text.strip()


# ==============================================================================
# 5) Main interaction loop
# ==============================================================================
print("=" * 60)
print("🧪 Interactive multi-turn chat (auto multimodal/text-only)")
print("Commands:")
print("  - Exit: exit / quit")
print("  - Switch sample: :id <sample_id>")
print("  - Show current sample: :info")
print("  - Reset conversation: :reset")
print("  - Force multimodal mode: :multimodal (only for molecule samples)")
print("  - Force text-only mode: :textonly")
print("  - Auto-detect mode from training data: :auto")
print("=" * 60)

# Select initial sample
current_item: Optional[Dict[str, Any]] = None
current_3d_inputs: Optional[Dict[str, torch.Tensor]] = None
num_atoms: int = 0
multimodal_mode: bool = False  # Auto-detect by default
has_molecule: bool = False

while current_item is None:
    sample_id = input("Enter a sample id to test: ").strip()
    if sample_id in id2item:
        current_item = id2item[sample_id]
        
        # Check whether molecule data exists
        has_molecule = has_molecule_data(current_item)
        
        if has_molecule:
            try:
                current_3d_inputs = build_3d_inputs_from_item(current_item)
                num_atoms = current_3d_inputs["atomic_numbers"].shape[1]
                print("✅ Sample loaded successfully (multimodal mode).")
            except Exception as e:
                print(f"❌ Failed to build 3D inputs: {e}")
                current_item = None
                current_3d_inputs = None
                continue
        else:
            current_3d_inputs = None
            num_atoms = 0
            print("✅ Sample loaded successfully (text-only mode).")
        
        # Auto-detect training mode for this sample
        multimodal_mode = detect_multimodal_mode(current_item)
        print_item_brief(current_item, multimodal_mode, has_molecule)
    else:
        print("❌ Sample id not found. Check the JSON file.")

# Multi-turn chat history (for the chat template)
chat_history: List[Dict[str, str]] = []

while True:
    user_in = input("\nUser> ").strip()
    if not user_in:
        continue

    if user_in.lower() in ("exit", "quit"):
        print("Bye.")
        break

    # Command: switch sample
    if user_in.startswith(":id "):
        new_id = user_in[4:].strip()
        if new_id not in id2item:
            print("❌ Sample id not found.")
            continue
        new_item = id2item[new_id]
        
        # Check whether the new sample has molecule data
        has_molecule = has_molecule_data(new_item)
        
        if has_molecule:
            try:
                new_3d_inputs = build_3d_inputs_from_item(new_item)
                current_item = new_item
                current_3d_inputs = new_3d_inputs
                num_atoms = current_3d_inputs["atomic_numbers"].shape[1]
                # Auto-detect training mode for the new sample
                multimodal_mode = detect_multimodal_mode(current_item)
                chat_history = []  # Clear context when switching samples
                print("✅ Switched sample and cleared context (multimodal mode).")
                print_item_brief(current_item, multimodal_mode, has_molecule)
            except Exception as e:
                print(f"❌ Switch failed: unable to build 3D inputs: {e}")
        else:
            current_item = new_item
            current_3d_inputs = None
            num_atoms = 0
            multimodal_mode = detect_multimodal_mode(current_item)
            chat_history = []
            print("✅ Switched sample and cleared context (text-only mode).")
            print_item_brief(current_item, multimodal_mode, has_molecule)
        continue

    # Command: info
    if user_in == ":info":
        print_item_brief(current_item, multimodal_mode, has_molecule)
        continue

    # Command: reset
    if user_in == ":reset":
        chat_history = []
        print("✅ Conversation context cleared.")
        continue

    # Command: switch to multimodal mode
    if user_in == ":multimodal":
        if has_molecule:
            multimodal_mode = True
            print("✅ Switched to multimodal mode (adds <image> tokens).")
        else:
            print("❌ Current sample has no molecule data; multimodal mode is unavailable.")
        continue

    # Command: switch to text-only mode
    if user_in == ":textonly":
        multimodal_mode = False
        print("✅ Switched to text-only mode (no <image> tokens).")
        continue

    # Command: auto-detect mode
    if user_in == ":auto":
        multimodal_mode = detect_multimodal_mode(current_item)
        mode_str = "multimodal" if multimodal_mode else "text-only"
        print(f"✅ Mode auto-set from training data: {mode_str}.")
        continue

    # Build user prompt based on the current mode
    user_prompt = make_user_prompt(user_in, num_atoms=num_atoms, multimodal=multimodal_mode)
    chat_history.append({"role": "user", "content": user_prompt})

    try:
        print("\nAssistant> ", end="", flush=True)
        assistant_out = generate_one_turn_streaming(
            chat_history, 
            current_3d_inputs if multimodal_mode else None,
            max_new_tokens=MAX_NEW_TOKENS
        )
        print("")  # Newline
    except Exception as e:
        # Roll back this turn to avoid polluting the context
        chat_history.pop()
        print(f"❌ Inference failed: {e}")
        import traceback
        traceback.print_exc()
        continue

    chat_history.append({"role": "assistant", "content": assistant_out})
