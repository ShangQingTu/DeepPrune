import json
import asyncio
import aiohttp
import aiofiles
from typing import List, Dict, Any
import time
from tqdm.asyncio import tqdm
import random

class VLLMProcessor:
    def __init__(self, base_url: str = "http://localhost:8210/v1", api_key: str = "token-abc123"):
        self.base_url = base_url
        self.api_key = api_key
        self.session = None
    
    async def __aenter__(self):
        connector = aiohttp.TCPConnector(limit=1000, limit_per_host=1000)
        timeout = aiohttp.ClientTimeout(total=60)
        self.session = aiohttp.ClientSession(
            connector=connector, 
            timeout=timeout,
            headers={"Authorization": f"Bearer {self.api_key}"}
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def get_completion(self, prompt: str, semaphore: asyncio.Semaphore) -> Dict[str, Any]:
        """Get completion from vLLM server with first token probabilities"""
        async with semaphore:
            system_prompt = "You are an expert assistant specializing in scientific problem verification. Below are the initial parts of two responses to the same question. Your task is to predict if the final answers of these two complete responses will be identical."
            
            payload = {
                "model": "/data0/tsq/lyx_use/SAE-Reasoning/reasoning_diversity_token/MODELS/Qwen3-4B-Instruct-2507-full_sft_25_problem_False",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 5,
                "temperature": 0.0,  # Use temperature 0 for consistent results
                "top_p": 1.0,
                "logprobs": True,
                "top_logprobs": 1,  # Get log probabilities for the top 1 token
                "stop": None
            }
            
            try:
                async with self.session.post(
                    f"{self.base_url}/chat/completions",
                    json=payload
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        return self.extract_first_token_info(result)
                    else:
                        error_text = await response.text()
                        return {"predicted_output": "", "prob": 0.0, "error": f"HTTP {response.status}: {error_text}"}
            
            except Exception as e:
                return {"predicted_output": "", "prob": 0.0, "error": str(e)}
    
    def extract_first_token_info(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Extract first token and its probability from the chat completion response"""
        try:
            choices = response.get("choices", [])
            if not choices:
                return {"predicted_output": "", "prob": 0.0, "error": "No choices in response"}
            
            choice = choices[0]
            message = choice.get("message", {})
            output = message.get("content", "")
            
            # Get logprobs information from chat completion format
            logprobs_info = choice.get("logprobs", {})
            if not logprobs_info:
                return {"predicted_output": output, "prob": 0.0, "error": "No logprobs in response"}
            
            # Get the first token's information from chat completion format
            content_logprobs = logprobs_info.get("content", [])
            
            if not content_logprobs or len(content_logprobs) == 0:
                return {"predicted_output": output, "prob": 0.0, "error": "No content logprobs available"}
            
            first_token_info = content_logprobs[0]
            first_token = first_token_info.get("token", "").lower().strip()
            first_token_logprob = first_token_info.get("logprob", None)
            
            if first_token_logprob is None:
                return {"predicted_output": output, "prob": 0.0, "error": "First token logprob is None"}
            
            # Convert log probability to probability
            prob = float(first_token_logprob)  # Keep as log probability for better numerical stability
            
            return {
                "predicted_output": output,
                "prob": prob,
                "first_token": first_token,
                "first_token_logprob": first_token_logprob
            }
            
        except Exception as e:
            return {"predicted_output": "", "prob": 0.0, "error": f"Error extracting token info: {str(e)}"}

async def process_jsonl_file(
    input_file: str, 
    output_file: str, 
    max_concurrent: int = 50,
    base_url: str = "http://localhost:8210/v1",
    api_key: str = "token-abc123",
    sample_ratio: float = 1.0
):
    """Process JSONL file with concurrent requests"""
    
    # Read all records from input file
    print(f"Reading records from {input_file}...")
    records = []
    async with aiofiles.open(input_file, 'r', encoding='utf-8') as f:
        async for line in f:
            line = line.strip()
            if line:
                try:
                    record = json.loads(line)
                    records.append(record)
                except json.JSONDecodeError as e:
                    print(f"Error parsing JSON line: {e}")
                    continue
    
    total_records = len(records)
    print(f"Loaded {len(records)} records")
    # Sample a subset if sample_ratio < 1.0
    if sample_ratio < 1.0:
        sample_size = max(1, int(total_records * sample_ratio))
        records = random.sample(records, sample_size)
        print(f"Sampling {sample_size} records ({sample_ratio * 100:.1f}%) for testing.")
    
    # Process records concurrently
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async with VLLMProcessor(base_url, api_key) as processor:
        print(f"Processing with {max_concurrent} concurrent requests...")
        
        # Create tasks for all records
        tasks = []
        for i, record in enumerate(records):
            task = asyncio.create_task(
                process_single_record(processor, record, semaphore, i)
            )
            tasks.append(task)
        
        # Execute all tasks with progress bar
        start_time = time.time()
        results = await tqdm.gather(*tasks, desc="Processing records")
        end_time = time.time()
        
        print(f"Completed {len(results)} requests in {end_time - start_time:.2f} seconds")
        print(f"Average time per request: {(end_time - start_time) / len(results):.3f} seconds")
    
    # Write results to output file
    print(f"Writing results to {output_file}...")
    async with aiofiles.open(output_file, 'w', encoding='utf-8') as f:
        for result in results:
            await f.write(json.dumps(result, ensure_ascii=False) + '\n')
    
    print("Processing complete!")
    
    # Print some statistics
    successful = sum(1 for r in results if "error" not in r)
    failed = len(results) - successful
    print(f"Successful: {successful}, Failed: {failed}")

async def process_single_record(
    processor: VLLMProcessor, 
    record: Dict[str, Any], 
    semaphore: asyncio.Semaphore,
    index: int
) -> Dict[str, Any]:
    """Process a single record"""
    try:
        # prompt = record.get("prompt", "")
        # get "prompt" field or "input" field
        prompt = record.get("prompt", "") or record.get("input", "")
        if not prompt:
            return {**record, "predicted_output": "", "prob": 0.0, "error": "No prompt found"}
        
        # Get completion from vLLM
        result = await processor.get_completion(prompt, semaphore)
        
        # Add the new fields to the original record
        enhanced_record = {**record}
        enhanced_record.update(result)
        
        return enhanced_record
        
    except Exception as e:
        return {**record, "predicted_output": "", "prob": 0.0, "error": f"Processing error: {str(e)}"}

# Example usage
async def main():
    stratergy = "reasoning_tokens"
    top_k = 25
    # input_file = f"/data0/tsq/lyx_use/SAE-Reasoning/ParaThink/process_data/{stratergy}_top{top_k}.jsonl"  # Replace with your input file path
    input_file = f'/data0/tsq/lyx_use/SAE-Reasoning/reasoning_diversity_token/datasets/{top_k}_{stratergy}_problem_False/test.jsonl'
    output_file = f"/data0/tsq/lyx_use/SAE-Reasoning/ParaThink/test_result/{stratergy}_top{top_k}_output.jsonl"  # Replace with your desired output file path
    sample_ratio = 1
    # Adjust these parameters based on your setup
    max_concurrent = 512  # Number of concurrent requests
    base_url = "http://localhost:8210/v1"  # Your vLLM server URL
    api_key = "token-abc123"  # Your API key
    
    await process_jsonl_file(
        input_file=input_file,
        output_file=output_file,
        max_concurrent=max_concurrent,
        base_url=base_url,
        api_key=api_key,
       sample_ratio=sample_ratio
    )

if __name__ == "__main__":
    # Run the async main function
    asyncio.run(main())