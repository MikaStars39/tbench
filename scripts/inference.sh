OUTPUT_DIR=outputs/20251124_110408

CUDA_VISIBLE_DEVICES=4,5,6,7 python infer.py \
    --model_paths "baidu/ERNIE-4.5-VL-28B-A3B-Thinking" \
    --dataset_path "AI4Math/MathVista" \
    --output_max_tokens 32768 \
    --temperature 0.6 \
    --top_p 0.95 \
    --num_samples 500 \
    --output_dir "${OUTPUT_DIR}" \
    --tensor_parallel_size 4 \
    --data_parallel_size 1

UDA_VISIBLE_DEVICES=4,5,6,7 python infer.py \
    --model_paths "baidu/ERNIE-4.5-VL-28B-A3B-Thinking" \
    --dataset_path "AI4Math/MathVista" \
    --output_max_tokens 32768 \
    --temperature 0.6 \
    --top_p 0.95 \
    --num_samples 500 \
    --output_dir "${OUTPUT_DIR}" \
    --tensor_parallel_size 4 \
    --data_parallel_size 1