# Define your env settings here 
# e.g., nccl, network, proxy, etc.
export NCCL_P2P_DISABLE=1
export CUDA_VISIBLE_DEVICES=2,3,4,5

TASK="robotwin-example-debug"
DATASET_CONFIG_PATH="configs/datasets/robotwin.yaml"

export TOKENIZER_ID="/home/jiangjiahao/data/model/Qwen3-VL-4B-Instruct"
export VAE_ID="/home/jiangjiahao/data/model/RVQActionTokenizer"
export MODEL_ID="/home/jiangjiahao/data/model/Qwen3-VL-4B-Instruct"
export OUTPUT_DIR="/home/jiangjiahao/data/ckpt/QwenVLA/vqvla-sft-${TASK}"

if [ ! -d "$OUTPUT_DIR" ]; then
    mkdir "$OUTPUT_DIR"
    echo "Folder '$OUTPUT_DIR' created"
else
    echo "Folder '$OUTPUT_DIR' already exists"
fi

PYTHONPATH="/home/jiangjiahao/research/QwenVLA" accelerate launch pretrain/main.py \
    --deepspeed="scripts/zero1.json" \
    --tokenizer_name=$TOKENIZER_ID \
    --vae_name=$VAE_ID \
    --pretrained_model_name_or_path=$MODEL_ID \
    --output_dir=$OUTPUT_DIR \
    --train_batch_size=4 \
    --eval_batch_size=32 \
    --max_train_steps=10000 \
    --eval_strategy="no" \
    --logging_steps=25 \
    --checkpoints_total_limit=20 \
    --checkpointing_steps=3000 \
    --lr_scheduler="cosine" \
    --learning_rate=1e-5 \
    --mixed_precision="bf16" \
    --dataloader_num_workers=16 \
    --gradient_checkpointing \
    --log_level="info" \
    --report_to="wandb" \
    --lr_warmup_steps=500 \
    --dataset=$DATASET_CONFIG_PATH \
    --image_corruption \
    --use_default_collate_fn_for_eval