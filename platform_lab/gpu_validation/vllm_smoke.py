"""Standalone vLLM inference with a public small model, not platform gateway."""
import time
from vllm import LLM, SamplingParams
import vllm

def main():
    print("vLLM Version:", vllm.__version__)
    llm = LLM(model="HuggingFaceTB/SmolLM2-135M-Instruct", dtype="float16", max_model_len=512, gpu_memory_utilization=0.5, enforce_eager=True)
    start = time.perf_counter()
    outputs = llm.generate(["Explain VMware virtualization in two sentences."], SamplingParams(max_tokens=80,temperature=0))
    response = outputs[0].outputs[0].text
    assert response.strip(), "Empty response"
    print("AI Response:", response)
    print("Inference Time:", round(time.perf_counter()-start,2))
    print("VLLM INFERENCE: PASSED")

if __name__ == "__main__":
    main()
