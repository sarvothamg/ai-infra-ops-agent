"""A real small public model; independent of the synthetic platform API."""
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def main():
    checkpoint = "HuggingFaceTB/SmolLM2-135M-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(checkpoint).to("cuda:0").eval()
    prompt = tokenizer.apply_chat_template([{"role":"user","content":"What is Kubernetes?"}], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=100)
    torch.cuda.synchronize()
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    assert response.strip(), "Empty model response"
    print("Model:", checkpoint, "GPU:", torch.cuda.get_device_name(0))
    print("AI Response:", response, "Inference seconds:", round(time.perf_counter()-start,2))
    print("REAL LLM INFERENCE: PASSED")

if __name__ == "__main__":
    main()
