# python main.py \
#     --model_path "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
#     --dataset_path "HuggingFaceH4/MATH-500" \
#     --output_max_tokens 32768 \
#     --temperature 0.6 \
#     --top_p 0.95 \
#     --num_samples None \
#     --output_file "outputs_dpsk_qwen_7b.json" \
#     --tensor_parallel_size 4 \
#     --data_parallel_size 1

# python main.py \
#     --model_path "Qwen/Qwen3-4B-Thinking-2507" \
#     --dataset_path "HuggingFaceH4/MATH-500" \
#     --output_max_tokens 32768 \
#     --temperature 0.6 \
#     --top_p 0.95 \
#     --num_samples None \
#     --output_file "outputs_qwen3_4B_thinking_2507.json" \
#     --tensor_parallel_size 4 \
#     --data_parallel_size 1

CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
    --model_path "Qwen/Qwen3-VL-8B-Thinking" \
    --dataset_path "AI4Math/MathVista" \
    --output_max_tokens 32768 \
    --temperature 0.0 \
    --top_p 0.95 \
    --num_samples 500 \
    --output_file "data/outputs_mathvista_qwen3vl_8b.json" \
    --tensor_parallel_size 4 \
    --data_parallel_size 1

CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
    --model_path "baidu/ERNIE-4.5-VL-28B-A3B-Thinking" \
    --dataset_path "AI4Math/MathVista" \
    --output_max_tokens 32768 \
    --temperature 0.6 \
    --top_p 0.95 \
    --num_samples 500 \
    --output_file "data/outputs_mathvista_ernie45vl_28b.json" \
    --tensor_parallel_size 4 \
    --data_parallel_size 1

CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
    --model_path "OpenGVLab/InternVL3_5-8B" \
    --dataset_path "AI4Math/MathVista" \
    --output_max_tokens 32768 \
    --temperature 0.6 \
    --top_p 0.95 \
    --num_samples 500 \
    --output_file "data/outputs_mathvista_internvl3_5_8b.json" \
    --tensor_parallel_size 4 \
    --data_parallel_size 1

CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
    --model_path "Fancy-MLLM/R1-Onevision-7B-RL" \
    --dataset_path "AI4Math/MathVista" \
    --output_max_tokens 32768 \
    --temperature 0.0 \
    --top_p 0.95 \
    --num_samples 500 \
    --output_file "data/outputs_mathvista_r1_onevision_7b_rl.json" \
    --tensor_parallel_size 4 \
    --data_parallel_size 1

CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
    --model_path "zai-org/GLM-4.1V-9B-Thinking" \
    --dataset_path "AI4Math/MathVista" \
    --output_max_tokens 32768 \
    --temperature 0.0 \
    --top_p 0.95 \
    --num_samples 500 \
    --output_file "data/outputs_mathvista_glm41v_9b.json" \
    --tensor_parallel_size 4 \
    --data_parallel_size 1

CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
    --model_path "Qwen/Qwen3-VL-30B-A3B-Thinking" \
    --dataset_path "AI4Math/MathVista" \
    --output_max_tokens 32768 \
    --temperature 0.0 \
    --top_p 0.95 \
    --num_samples 500 \
    --output_file "data/original/outputs_mathvista_qwen3vl_30b_a3b_thinking.json" \
    --tensor_parallel_size 4 \
    --data_parallel_size 1

# 分析你现有的三个模型
python cluster.py analyze_outputs \
    --output_files data/outputs_mathvista_qwen3vl_8b.json data/outputs_mathvista_ernie45vl_28b.json data/outputs_mathvista_internvl3_5_8b.json data/outputs_mathvista_glm41v_9b.json \
    --model_names qwen3vl_8b ernie45vl_28b internvl3_5_8b glm41v_9b \
    --output_image data/dendrogram_three_models.png \
    --output_json data/clustering_three_models.json

CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
    --model_path "Qwen/Qwen3-VL-30B-A3B-Thinking" \
    --dataset_path "AI4Math/MathVista" \
    --output_max_tokens 32768 \
    --temperature 0.0 \
    --top_p 0.95 \
    --num_samples 500 \
    --output_file "data/trunc/outputs_mathvista_qwen3vl_30b_a3b_thinking.json" \
    --tensor_parallel_size 4 \
    --data_parallel_size 1 \
    --reference_thinking_file "data/original/outputs_mathvista_qwen3vl_30b_a3b_thinking.json"

CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
    --model_path "Qwen/Qwen3-VL-8B-Thinking" \
    --dataset_path "AI4Math/MathVista" \
    --output_max_tokens 32768 \
    --temperature 0.0 \
    --top_p 0.95 \
    --num_samples 500 \
    --output_file "data/trunc/outputs_mathvista_qwen3vl_8b.json" \
    --tensor_parallel_size 4 \
    --data_parallel_size 1 \
    --reference_thinking_file "data/original/outputs_mathvista_qwen3vl_30b_a3b_thinking.json"

CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
    --model_path "baidu/ERNIE-4.5-VL-28B-A3B-Thinking" \
    --dataset_path "AI4Math/MathVista" \
    --output_max_tokens 32768 \
    --temperature 0.6 \
    --top_p 0.95 \
    --num_samples 500 \
    --output_file "data/trunc/outputs_mathvista_ernie45vl_28b.json" \
    --tensor_parallel_size 4 \
    --data_parallel_size 1 \
    --reference_thinking_file "data/original/outputs_mathvista_qwen3vl_30b_a3b_thinking.json"

CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
    --model_path "OpenGVLab/InternVL3_5-8B" \
    --dataset_path "AI4Math/MathVista" \
    --output_max_tokens 32768 \
    --temperature 0.6 \
    --top_p 0.95 \
    --num_samples 500 \
    --output_file "data/trunc/outputs_mathvista_internvl3_5_8b.json" \
    --tensor_parallel_size 4 \
    --data_parallel_size 1 \
    --reference_thinking_file "data/original/outputs_mathvista_qwen3vl_30b_a3b_thinking.json"

CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
    --model_path "zai-org/GLM-4.1V-9B-Thinking" \
    --dataset_path "AI4Math/MathVista" \
    --output_max_tokens 32768 \
    --temperature 0.0 \
    --top_p 0.95 \
    --num_samples 500 \
    --output_file "data/trunc/outputs_mathvista_glm41v_9b.json" \
    --tensor_parallel_size 4 \
    --data_parallel_size 1 \
    --reference_thinking_file "data/original/outputs_mathvista_qwen3vl_30b_a3b_thinking.json"