import json
import os

if __name__ == "__main__":
    files = [
        "data/original/outputs_mathvista_ernie45vl_28b.json",
        "data/original/outputs_mathvista_glm41v_9b.json",
        "data/original/outputs_mathvista_internvl3_5_8b.json",
        "data/original/outputs_mathvista_qwen3vl_8b.json",
        "data/original/outputs_mathvista_qwen3vl_30b_a3b_instruct.json",
        "data/original/outputs_mathvista_qwen3vl_30b_a3b_thinking.json"
    ]
    
    for file_path in files:
        if os.path.exists(file_path):
            with open(file_path, "r") as f:
                inputs = json.load(f)
            for i in range(len(inputs)):
                inputs[i]["response"] = inputs[i]["prompt"] + inputs[i]["text"]
                inputs[i].pop("prompt")
                inputs[i].pop("text")
            with open(file_path, "w") as f:
                json.dump(inputs, f, ensure_ascii=False, indent=2)