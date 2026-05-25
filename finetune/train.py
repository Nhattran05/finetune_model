import os
import sys
import json
import torch
import random
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    Trainer, 
    default_data_collator
)
from peft import get_peft_model

# Thêm thư mục gốc và src vào path để import các module nội bộ
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(project_root, "src"))
sys.path.insert(0, project_root)

from vieneu_utils.phonemize_text import phonemize_with_dict
from finetune.configs.lora_config import lora_config, training_config, get_training_args

def preprocess_sample(sample, tokenizer, max_len=2048):
    speech_gen_start = tokenizer.convert_tokens_to_ids('<|SPEECH_GENERATION_START|>')
    ignore_index = -100
    
    phones = sample["phones"]
    vq_codes = sample["codes"]
    
    codes_str = "".join([f"<|speech_{i}|>" for i in vq_codes])
    chat = f"""<|TEXT_PROMPT_START|>{phones}<|TEXT_PROMPT_END|><|SPEECH_GENERATION_START|>{codes_str}<|SPEECH_GENERATION_END|>"""
    
    ids = tokenizer.encode(chat)
    
    # Pad nếu ngắn
    if len(ids) < max_len:
        ids = ids + [tokenizer.pad_token_id] * (max_len - len(ids))
    elif len(ids) > max_len:
        ids = ids[:max_len]
    
    input_ids = torch.tensor(ids, dtype=torch.long)
    labels = torch.full_like(input_ids, ignore_index)
    
    speech_gen_start_idx = (input_ids == speech_gen_start).nonzero(as_tuple=True)[0]
    if len(speech_gen_start_idx) > 0:
        speech_gen_start_idx = speech_gen_start_idx[0]
        labels[speech_gen_start_idx:] = input_ids[speech_gen_start_idx:]
    
    attention_mask = (input_ids != tokenizer.pad_token_id).long()
    
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask
    }

class VieNeuDataset(Dataset):
    def __init__(self, metadata_path, tokenizer, max_len=2048):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_len = max_len
        
        if not os.path.exists(metadata_path):
             raise FileNotFoundError(f"Missing dataset file: {metadata_path}")
             
        with open(metadata_path, 'r', encoding='utf-8-sig') as f:
            for line in f:
                parts = line.strip().split('|')
                if len(parts) >= 3:
                    # filename|text|codes
                    self.samples.append({
                        "filename": parts[0],
                        "text": parts[1],
                        "codes": json.loads(parts[2])
                    })
        print(f"🦜 Đã tải {len(self.samples)} mẫu dữ liệu từ {metadata_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        text = sample["text"]
        
        try:
            phones = phonemize_with_dict(text)
        except Exception as e:
            print(f"⚠️ Lỗi khi xử lý text: {e}")
            phones = text 
            
        data_item = {
            "phones": phones,
            "codes": sample["codes"]
        }
        
        return preprocess_sample(data_item, self.tokenizer, self.max_len)

def run_training(custom_config=None):
    config = training_config.copy()
    if custom_config:
        config.update(custom_config)
        
    model_name = config['model']
    print(f"🦜 Đang tải model gốc: {model_name}")
    
    # Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    # Load Model
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        dtype=torch.bfloat16,
        device_map="auto"
    )
    
    # Load Dataset
    dataset_path = os.path.join("finetune", "dataset", "metadata_encoded.csv")
    if not os.path.exists(dataset_path):
        print(f"⚠️ Không tìm thấy {dataset_path}. Vui lòng chạy prepare data trước.")
        return

    full_dataset = VieNeuDataset(dataset_path, tokenizer)
    
    print(f"🦜 Total samples: {len(full_dataset)} (eval disabled, training only)")
    
    # Apply LoRA
    print("🦜 Đang áp dụng LoRA adapters...")
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Trainer Setup
    args = get_training_args(config)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=full_dataset,
        eval_dataset=None,
        data_collator=default_data_collator,
    )
    
    print("🦜 Bắt đầu quá trình huấn luyện! (Chúc may mắn)")
    trainer.train()
    
    # Save Final Model
    save_path = os.path.join(config['output_dir'], config['run_name'])
    print(f"🦜 Đang lưu model LoRA tại: {save_path}")
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    # Auto-generate voices.json
    auto_create_voices_json(config, save_path)

def auto_create_voices_json(config, save_path):
    print("🦜 Bắt đầu tạo file voices.json...")
    try:
        from finetune.create_voices_json import create_voices_json
        
        # Lấy file audio mẫu và text tương ứng
        ref_audio = config.get('ref_audio', None)
        ref_text = config.get('ref_text', None)
        
        if not ref_audio or not ref_text:
            print("   - Không chỉ định reference audio, tự động tìm mẫu phù hợp từ dataset...")
            metadata_path = os.path.join("finetune", "dataset", "metadata.csv")
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r', encoding='utf-8-sig') as f:
                    for line in f:
                        parts = line.strip().split('|')
                        if len(parts) >= 2:
                            ref_audio = os.path.join("finetune", "dataset", "raw_audio", parts[0])
                            ref_text = parts[1]
                            break
            else:
                print("   ⚠️ Không tìm thấy metadata.csv.")
        
        if ref_audio and ref_text:
            voice_name = config.get('voice_name', 'custom_voice')
            voice_description = config.get('voice_description', 'Giọng nói fine-tuned')
            voices_json_path = os.path.join(save_path, "voices.json")
            
            print(f"   - Mẫu audio tham chiếu: {ref_audio}")
            print(f"   - Nội dung text: {ref_text}")
            print(f"   - Tên giọng nói: {voice_name}")
            print(f"   - Đường dẫn lưu: {voices_json_path}")
            
            create_voices_json(
                audio_path=ref_audio,
                text=ref_text,
                voice_name=voice_name,
                output_path=voices_json_path,
                description=voice_description,
                append=False,
                set_default=True
            )
            print("✅ Đã tạo voices.json thành công và lưu cùng thư mục model!")
        else:
            print("   ⚠️ Không tìm thấy hoặc không xác định được reference audio hợp lệ.")
            
    except Exception as e:
        print(f"   ⚠️ Lỗi trong quá trình tự động tạo voices.json: {e}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune VieNeu-TTS using LoRA.")
    parser.add_argument("--model", type=str, default=None, help="Path or repo ID of base model.")
    parser.add_argument("--run_name", type=str, default=None, help="Name of this training run.")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save output checkpoints.")
    parser.add_argument("--batch_size", type=int, default=None, help="Training batch size per device.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None, help="Number of gradient accumulation steps.")
    parser.add_argument("--learning_rate", type=float, default=None, help="Learning rate.")
    parser.add_argument("--max_steps", type=int, default=None, help="Total number of training steps.")
    parser.add_argument("--logging_steps", type=int, default=None, help="Logging steps.")
    parser.add_argument("--save_steps", type=int, default=None, help="Save checkpoints steps.")
    
    # Custom voice generation arguments
    parser.add_argument("--ref_audio", type=str, default=None, help="Path to reference audio for voices.json.")
    parser.add_argument("--ref_text", type=str, default=None, help="Exact transcript of the reference audio.")
    parser.add_argument("--voice_name", type=str, default="custom_voice", help="Name for this voice preset in voices.json.")
    parser.add_argument("--voice_description", type=str, default="Giọng nói fine-tuned", help="Description for this voice preset.")
    
    # CPU testing arguments
    parser.add_argument("--no_bf16", action="store_true", help="Disable bfloat16 training (required for CPU training/testing).")
    
    args = parser.parse_args()
    
    custom_config = {}
    if args.model: custom_config['model'] = args.model
    if args.run_name: custom_config['run_name'] = args.run_name
    if args.output_dir: custom_config['output_dir'] = args.output_dir
    if args.batch_size: custom_config['per_device_train_batch_size'] = args.batch_size
    if args.gradient_accumulation_steps: custom_config['gradient_accumulation_steps'] = args.gradient_accumulation_steps
    if args.learning_rate: custom_config['learning_rate'] = args.learning_rate
    if args.max_steps: custom_config['max_steps'] = args.max_steps
    if args.logging_steps: custom_config['logging_steps'] = args.logging_steps
    if args.save_steps: custom_config['save_steps'] = args.save_steps
    if args.no_bf16: custom_config['bf16'] = False
    
    if args.ref_audio: custom_config['ref_audio'] = args.ref_audio
    if args.ref_text: custom_config['ref_text'] = args.ref_text
    if args.voice_name: custom_config['voice_name'] = args.voice_name
    if args.voice_description: custom_config['voice_description'] = args.voice_description
    
    run_training(custom_config)

