import pandas as pd
import torch
import os
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    DataCollatorForSeq2Seq, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer
)
from datasets import Dataset

# ==========================================
# 1. CẤU HÌNH (CONFIG)
# ==========================================
DATA_PATH = "./data/data_summary.csv" 
MODEL_CHECKPOINT = "vinai/bartpho-syllable" # Sử dụng tokenizer bartpho-syllable [cite: 610, 632]
OUTPUT_DIR = "./output/bartpho_finetuned"

# Kiểm tra GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Đang sử dụng thiết bị: {device}")
if device == "cpu":
    print("CẢNH BÁO: Train trên CPU sẽ RẤT CHẬM.")

# ==========================================
# 2. CHUẨN BỊ DỮ LIỆU [cite: 622-633]
# ==========================================
def load_and_process_data(filepath):
    print("Đang đọc dữ liệu...")
    try:
        df = pd.read_csv(filepath)
 
        df = df.iloc[:100] 
        print(f"Đã load {len(df)} dòng dữ liệu để train.")

    
     
        df['Text'] = df['Text'].astype(str) + " </s>"  
        df['Summary'] = df['Summary'].astype(str)       
        
        return df
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file tại {filepath}")
        exit()

# Load dữ liệu
df = load_and_process_data(DATA_PATH)

# Chia tập train/val (80-20)
from sklearn.model_selection import train_test_split
train_df, eval_df = train_test_split(df, test_size=0.2, random_state=42)

# Chuyển sang định dạng HuggingFace Dataset
train_dataset = Dataset.from_pandas(train_df)
eval_dataset = Dataset.from_pandas(eval_df)

# ==========================================
# 3. TOKENIZER [cite: 632]
# ==========================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CHECKPOINT).to(device)

def preprocess_function(examples):
    inputs = examples["Text"]
    targets = examples["Summary"]
    
    # Tokenize input
    model_inputs = tokenizer(inputs, max_length=512, truncation=True)
    
    # Tokenize targets
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(targets, max_length=128, truncation=True)
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# Xử lý dữ liệu
print("Đang Tokenize dữ liệu...")
tokenized_train = train_dataset.map(preprocess_function, batched=True, remove_columns=train_dataset.column_names)
tokenized_eval = eval_dataset.map(preprocess_function, batched=True, remove_columns=eval_dataset.column_names)

# Gom nhóm dữ liệu [cite: 633]
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

# ==========================================
# 4. HUẤN LUYỆN (TRAINING) [cite: 634-645]
# ==========================================
training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    evaluation_strategy="epoch",
    
    
    learning_rate=1e-5,            
    per_device_train_batch_size=4,   
    per_device_eval_batch_size=4,
    weight_decay=0.01,
    save_total_limit=2,
    num_train_epochs=30,          
    fp16=torch.cuda.is_available(),
    
    logging_dir='./logs',
    logging_steps=10,
    predict_with_generate=True
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    data_collator=data_collator,
    tokenizer=tokenizer,
)

print("Bắt đầu huấn luyện...")
trainer.train()

# Lưu model sau khi train xong
print(f"Lưu model tại {OUTPUT_DIR}")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)