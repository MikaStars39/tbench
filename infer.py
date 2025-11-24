import json
import fire
from typing import List, Dict, Any, Optional
import os

from transformers import AutoProcessor, AutoTokenizer
from qwen_vl_utils import process_vision_info

os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

def get_build_prompt_fn(dataset_path: str, model_type: str = "qwen"):
    """
    Get the appropriate prompt building function based on dataset and model type.
    
    Args:
        dataset_path: Path to the dataset
        model_type: Type of model ('qwen', 'ernie', 'internvl', 'glm')
    
    Supported model types:
        - qwen: Qwen-VL series (Qwen2-VL, Qwen3-VL, etc.)
        - ernie: ERNIE-4.5-VL series
        - internvl: InternVL series (InternVL2, InternVL3, etc.)
        - glm: GLM-4.1-VL, GLM-4V series (zai-org models)
    """
    if "MATH-500" in dataset_path:
        # Prepare prompts
        def build_prompt(example: Dict[str, Any], processor: AutoProcessor, reference_thinking: Optional[str] = None) -> Dict[str, Any]:
            question = example["problem"]
            messages = [{"role": "user", "content": question}]
            # Handle both AutoProcessor and AutoTokenizer
            tokenizer = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            # Add reference thinking if provided
            if reference_thinking:
                prompt = prompt + "<think>\n" + reference_thinking + "\n"
            return {"prompt": prompt, "multi_modal_data": {}}
        return build_prompt
    
    elif "MathVista" in dataset_path:
        # Prepare prompts for MathVista (multimodal dataset)
        def build_prompt(example: Dict[str, Any], processor: AutoProcessor, reference_thinking: Optional[str] = None) -> Dict[str, Any]:
            question = example["question"]
            decoded_image = example["decoded_image"]
            
            if model_type == "ernie":
                # ERNIE-4.5-VL specific format
                placeholder = "Picture 1:<|IMAGE_START|><|image@placeholder|><|IMAGE_END|>"
                prompt = (
                    f"<|begin_of_sentence|>User: {question}{placeholder}\n"
                    "Assistant: <think>"
                )
                # Add reference thinking if provided
                if reference_thinking:
                    prompt = prompt + "\n" + reference_thinking + "\n"
                return {
                    'prompt': prompt,
                    'multi_modal_data': {'image': decoded_image}
                }
            
            elif model_type == "internvl":
                # InternVL specific format with R1 Thinking mode
                # Official R1_SYSTEM_PROMPT for detailed reasoning
                system_prompt = (
                    "You are an AI assistant that rigorously follows this response protocol:\n\n"
                    "1. First, conduct a detailed analysis of the question. Consider different "
                    "angles, potential solutions, and reason through the problem step-by-step. "
                    "Enclose this entire thinking process within <think> and </think> tags.\n"
                    "2. After the thinking section, provide a clear, concise, and direct answer to "
                    "the user's question. Separate the answer from the think section with a newline.\n\n"
                    "Ensure that the thinking process is thorough but remains focused on the "
                    "query. The final answer should be standalone and not reference the thinking "
                    "section."
                )
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"<image>\n{question}"}
                ]
                # Handle both AutoProcessor and AutoTokenizer
                tokenizer = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                # Add reference thinking if provided
                if reference_thinking:
                    prompt = prompt + "<think>\n" + reference_thinking + "\n"
                return {
                    'prompt': prompt,
                    'multi_modal_data': {'image': decoded_image}
                }
            
            elif model_type == "glm":
                # GLM-4.1-VL specific format
                # Uses special placeholder format: <|begin_of_image|><|image|><|end_of_image|>
                # GLM requires minimum image size (28x28), resize if needed
                from PIL import Image
                if isinstance(decoded_image, Image.Image):
                    width, height = decoded_image.size
                    min_size = 28
                    if width < min_size or height < min_size:
                        # Calculate new size maintaining aspect ratio
                        scale = max(min_size / width, min_size / height)
                        new_width = max(int(width * scale), min_size)
                        new_height = max(int(height * scale), min_size)
                        decoded_image = decoded_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
                
                placeholder = "<|begin_of_image|><|image|><|end_of_image|>"
                prompt = (
                    "[gMASK]<sop><|system|>\nYou are a helpful assistant.<|user|>\n"
                    f"{placeholder}"
                    f"{question}<|assistant|>assistant\n"
                )
                # Add reference thinking if provided
                if reference_thinking:
                    prompt = prompt + "<think>\n" + reference_thinking + "\n"
                return {
                    'prompt': prompt,
                    'multi_modal_data': {'image': decoded_image}
                }
            
            else:
                # Qwen-VL and other models using messages format
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "image": decoded_image,
                            },
                            {"type": "text", "text": question},
                        ],
                    }
                ]
                # Handle both AutoProcessor and AutoTokenizer
                tokenizer = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                
                # Add reference thinking if provided
                if reference_thinking:
                    prompt = prompt + "<think>\n" + reference_thinking + "\n"
                
                # Process vision info for vLLM (Qwen models)
                # Get image_processor - handle both cases
                image_processor = processor.image_processor if hasattr(processor, 'image_processor') else processor
                image_inputs, video_inputs, video_kwargs = process_vision_info(
                    messages,
                    image_patch_size=image_processor.patch_size,
                    return_video_kwargs=True,
                    return_video_metadata=True
                )
                
                mm_data = {}
                if image_inputs is not None:
                    mm_data['image'] = image_inputs
                if video_inputs is not None:
                    mm_data['video'] = video_inputs
                
                return {
                    'prompt': prompt,
                    'multi_modal_data': mm_data,
                    'mm_processor_kwargs': video_kwargs
                }
        return build_prompt        

def run_vllm_inference(
    model_paths: str,
    dataset_path: str = "HuggingFaceH4/MATH-500",
    output_max_tokens: int = 32768,
    temperature: float = 0.6,
    top_p: float = 0.95,
    num_samples: Optional[int] = None,
    output_dir: str = "outputs",
    tensor_parallel_size: int = 1,
    data_parallel_size: int = 1,
    reference_thinking_file: Optional[str] = None,
):
    """
    Run offline inference on multiple vision-language models using vLLM over a dataset that may contain images.

    Args:
        model_paths: List of paths or names of the vision-language models.
        dataset_path: Name or path of the dataset.
        output_max_tokens: Maximum generated tokens for each answer.
        temperature: Decoding temperature.
        top_p: Top-p nucleus sampling.
        num_samples: Sample N from the validation set (if None, do all).
        output_dir: Directory to save the outputs (one file per model).
        tensor_parallel_size: Tensor parallelism degree.
        data_parallel_size: Data parallelism degree.
        reference_thinking_file: Optional JSON file containing reference_thinking to prepend to generation.

    Supported models (auto-detected from model_paths):
        - Qwen-VL series: Qwen2-VL, Qwen3-VL, LLaVA-OneVision, etc.
        - ERNIE-4.5-VL series: ERNIE-4.5-VL-28B-A3B-PT, etc.
        - InternVL series: InternVL2, InternVL3, etc.
        - GLM series: GLM-4.1V, GLM-4V (zai-org models)
    """
    # Defer import to here for vLLM and datasets
    from vllm import LLM, SamplingParams
    from datasets import load_dataset

    # Load dataset
    dataset = load_dataset(dataset_path, split="test")
    if num_samples is not None:
        dataset = dataset.select(range(num_samples))

    # Load reference thinking if provided
    reference_thinkings = None
    if reference_thinking_file:
        with open(reference_thinking_file, "r", encoding="utf-8") as f:
            reference_data = json.load(f)
            # Extract reference_thinking from each item
            reference_thinkings = [item.get("reference_thinking", "") for item in reference_data]

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    print(f"Running inference for model: {model_paths}")

    # Auto-detect model type from model path
    if "ernie" in model_paths.lower():
        model_type = "ernie"
    elif "internvl" in model_paths.lower():
        model_type = "internvl"
    elif "glm" in model_paths.lower():
        model_type = "glm"
    elif "qwen" in model_paths.lower() or "onevision" in model_paths.lower():
        model_type = "qwen"
    else:
        raise ValueError(f"Unsupported model type: {model_paths}. Supported: ernie, internvl, glm, qwen")

    # Load processor/tokenizer
    # Some models (e.g., InternVL3.5) have issues with AutoProcessor, use tokenizer instead
    try:
        processor = AutoProcessor.from_pretrained(model_paths, trust_remote_code=True)
    except (AttributeError, ValueError) as e:
        print(f"Warning: Failed to load AutoProcessor ({e}), falling back to AutoTokenizer")
        processor = AutoTokenizer.from_pretrained(model_paths, trust_remote_code=True)

    # Get the appropriate build_prompt function based on dataset and model type
    build_prompt_fn = get_build_prompt_fn(dataset_path, model_type)

    # Prepare inputs
    if reference_thinkings:
        prompts = [
            build_prompt_fn(ex, processor, reference_thinking=reference_thinkings[i] if i < len(reference_thinkings) else None)
            for i, ex in enumerate(dataset)
        ]
    else:
        prompts = [build_prompt_fn(ex, processor) for ex in dataset]

    # Set up vLLM
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=output_max_tokens,
    )
    llm = LLM(
        model=model_paths,
        trust_remote_code=True,
        tensor_parallel_size=tensor_parallel_size,
        data_parallel_size=data_parallel_size
    )

    outputs = llm.generate(prompts, sampling_params)

    # Serialize outputs - save complete output (question + thinking + answer)
    json_list = []
    for out in outputs:
        text = out.outputs[0].text if out.outputs else ""
        # Combine prompt and generated text to get complete output
        response = out.prompt + text if out.prompt else text
        json_list.append({
            "request_id": getattr(out, "request_id", None),
            "response": response
        })
    # Generate output filename based on model name
    model_name = model_paths.split("/")[-1]  # Extract model name from path
    output_file = os.path.join(output_dir, f"{model_name}_outputs.json")

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(json_list, f, ensure_ascii=False, indent=2)

    print(f"Results saved to: {output_file}")

if __name__ == "__main__":
    fire.Fire(run_vllm_inference)