import json

def get_reference_thinking(
    file_path: str,
    p: float,
) -> str:

    with open(file_path, "r") as f:
        data = json.load(f)
    
    for i, item in enumerate(data):
        thinking = item["text"]
        
        newline_positions = []
        for t, char in enumerate(thinking):
            if char == '\n':
                newline_positions.append(t)
        
        if newline_positions:
            target_index = int(len(newline_positions) * p)
            target_index = min(target_index, len(newline_positions) - 1)
            
            cut_position = newline_positions[target_index]
            
            reference_thinking = thinking[:cut_position]
        else:
            reference_thinking = thinking
            
        data[i]["reference_thinking"] = reference_thinking.strip()
    
    with open(file_path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
