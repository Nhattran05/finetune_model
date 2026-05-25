import os
import re
import pyarrow.parquet as pq
from tqdm import tqdm

def prepare_dataset(parquet_path, output_dir):
    raw_audio_dir = os.path.join(output_dir, "raw_audio")
    metadata_path = os.path.join(output_dir, "metadata.csv")
    
    os.makedirs(raw_audio_dir, exist_ok=True)
    
    # Regex to identify Vietnamese diacritics. If none of these are present,
    # the sentence is classified as English and filtered out.
    vi_diacritics = re.compile(
        r'[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệđìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]', 
        re.IGNORECASE
    )
    
    print(f"Reading dataset from {parquet_path}...")
    pf = pq.ParquetFile(parquet_path)
    num_row_groups = pf.num_row_groups
    total_rows = pf.metadata.num_rows
    print(f"   - Total rows: {total_rows}")
    print(f"   - Row groups: {num_row_groups}")
    
    extracted_count = 0
    skipped_count = 0
    
    print("Extracting Vietnamese samples and writing files...")
    
    # Open metadata.csv for writing
    with open(metadata_path, 'w', encoding='utf-8-sig', newline='') as f:
        # Loop over row groups to avoid loading the entire dataset into memory at once
        for rg_idx in range(num_row_groups):
            # Read only 'text' and 'audio' columns
            rg_table = pf.read_row_group(rg_idx, columns=['text', 'audio'])
            rows = rg_table.to_pylist()
            
            for row in rows:
                text = row.get("text", "").strip()
                audio_data = row.get("audio", {})
                
                if not text or not audio_data:
                    continue
                
                # Check language (Vietnamese vs English)
                if not vi_diacritics.search(text):
                    skipped_count += 1
                    continue
                
                # Get audio filename and bytes
                original_path = audio_data.get("path", "")
                audio_bytes = audio_data.get("bytes", None)
                
                if not audio_bytes:
                    continue
                
                # Extract filename from path
                filename = os.path.basename(original_path)
                if not filename.endswith(".wav"):
                    filename = f"{filename}.wav"
                
                # Write audio file
                file_path = os.path.join(raw_audio_dir, filename)
                with open(file_path, 'wb') as audio_file:
                    audio_file.write(audio_bytes)
                
                # Write to metadata (format: filename|text)
                f.write(f"{filename}|{text}\n")
                extracted_count += 1
            
            print(f"Processed row group {rg_idx + 1}/{num_row_groups}... Extracted: {extracted_count}, Skipped: {skipped_count}")

    print("\nDataset preparation complete!")
    print(f"   - Extracted (Vietnamese): {extracted_count}")
    print(f"   - Skipped (English): {skipped_count}")
    print(f"   - Audio directory: {raw_audio_dir}")
    print(f"   - Metadata file: {metadata_path}")

if __name__ == "__main__":
    # Resolve paths relative to project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))
    
    parquet_file = os.path.join(project_root, "..", "vietnamese-voice", "data.parquet")
    output_dataset_dir = os.path.join(project_root, "finetune", "dataset")
    
    prepare_dataset(
        parquet_path=os.path.abspath(parquet_file),
        output_dir=os.path.abspath(output_dataset_dir)
    )
