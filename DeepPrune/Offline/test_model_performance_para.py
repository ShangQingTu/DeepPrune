import json
import asyncio
import aiohttp
import aiofiles
from typing import List, Dict, Any
import time
from tqdm.asyncio import tqdm
import random
import os
from collections import deque

class LoadBalancedVLLMProcessor:
    def __init__(self, server_urls: List[str], api_key: str = "token-abc123"):
        """Initialize with multiple vLLM server endpoints for load balancing"""
        self.server_urls = server_urls
        self.api_key = api_key
        self.session = None
        # Track server load for intelligent routing
        self.server_queue_sizes = {url: 0 for url in server_urls}
        self.server_locks = {url: asyncio.Lock() for url in server_urls}
    
    async def __aenter__(self):
        # Increase connection limits for better concurrency
        connector = aiohttp.TCPConnector(
            limit=2000,  # Increased from 1000
            limit_per_host=500,  # Increased from 1000, but per host to distribute
            ttl_dns_cache=300
        )
        timeout = aiohttp.ClientTimeout(total=600, connect=10)
        self.session = aiohttp.ClientSession(
            connector=connector, 
            timeout=timeout,
            headers={"Authorization": f"Bearer {self.api_key}"}
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    def get_least_loaded_server(self) -> str:
        """Get the server with the smallest queue"""
        return min(self.server_queue_sizes.keys(), key=lambda k: self.server_queue_sizes[k])
    
    async def get_completion(self, prompt: str, semaphore: asyncio.Semaphore, model: str) -> Dict[str, Any]:
        """Get completion from vLLM server with load balancing and retry logic"""
        async with semaphore:
            system_prompt = "You are an expert assistant specializing in scientific problem verification. Below are the initial parts of two responses to the same question. Your task is to predict if the final answers of these two complete responses will be identical."
            
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 3,
                "temperature": 0.0,
                "top_p": 1.0,
                "logprobs": True,
                "top_logprobs": 1,
                "stop": None
            }
            
            max_retries = 3
            for attempt in range(max_retries):
                # Select least loaded server
                server_url = self.get_least_loaded_server()
                
                # Increment queue size
                async with self.server_locks[server_url]:
                    self.server_queue_sizes[server_url] += 1
                
                try:
                    async with self.session.post(
                        f"{server_url}/chat/completions",
                        json=payload
                    ) as response:
                        if response.status == 200:
                            result = await response.json()
                            return self.extract_first_token_info(result)
                        else:
                            error_text = await response.text()
                            if attempt == max_retries - 1:
                                return {"predicted_output": "", "prob": 0.0, "error": f"HTTP {response.status}: {error_text}"}
                            # Retry with exponential backoff
                            await asyncio.sleep(0.5 * (2 ** attempt))
                
                except Exception as e:
                    if attempt == max_retries - 1:
                        return {"predicted_output": "", "prob": 0.0, "error": str(e)}
                    await asyncio.sleep(0.5 * (2 ** attempt))
                
                finally:
                    # Decrement queue size
                    async with self.server_locks[server_url]:
                        self.server_queue_sizes[server_url] -= 1
    
    def extract_first_token_info(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Extract first token and its probability from the chat completion response"""
        try:
            choices = response.get("choices", [])
            if not choices:
                return {"predicted_output": "", "prob": 0.0, "error": "No choices in response"}
            
            choice = choices[0]
            message = choice.get("message", {})
            output = message.get("content", "")
            
            logprobs_info = choice.get("logprobs", {})
            if not logprobs_info:
                return {"predicted_output": output, "prob": 0.0, "error": "No logprobs in response"}
            
            content_logprobs = logprobs_info.get("content", [])
            
            if not content_logprobs or len(content_logprobs) == 0:
                return {"predicted_output": output, "prob": 0.0, "error": "No content logprobs available"}
            
            first_token_info = content_logprobs[0]
            first_token = first_token_info.get("token", "").lower().strip()
            first_token_logprob = first_token_info.get("logprob", None)
            
            if first_token_logprob is None:
                return {"predicted_output": output, "prob": 0.0, "error": "First token logprob is None"}
            
            prob = float(first_token_logprob)
            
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
    model: str,
    max_concurrent: int = 200,  # Increased default
    server_urls: List[str] = None,
    api_key: str = "token-abc123",
    sample_ratio: float = 1.0,
    batch_size: int = 1000  # Process in batches for better memory management
):
    """Process JSONL file with concurrent requests and load balancing"""
    
    if server_urls is None:
        server_urls = [f"http://localhost:{8210 + i}/v1" for i in range(4)]
    
    print(f"Using {len(server_urls)} vLLM servers: {server_urls}")
    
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
    print(f"Loaded {total_records} records")
    
    # Sample a subset if sample_ratio < 1.0
    if sample_ratio < 1.0:
        sample_size = max(1, int(total_records * sample_ratio))
        records = random.sample(records, sample_size)
        print(f"Sampling {sample_size} records ({sample_ratio * 100:.1f}%) for testing.")
    
    # Process records concurrently with load balancing
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async with LoadBalancedVLLMProcessor(server_urls, api_key) as processor:
        print(f"Processing with {max_concurrent} concurrent requests across {len(server_urls)} servers...")
        print(f"Theoretical max throughput: {max_concurrent} concurrent requests")
        
        all_results = []
        start_time = time.time()
        
        # Process in batches to manage memory
        for batch_start in range(0, len(records), batch_size):
            batch_end = min(batch_start + batch_size, len(records))
            batch = records[batch_start:batch_end]
            
            print(f"\nProcessing batch {batch_start//batch_size + 1}/{(len(records) + batch_size - 1)//batch_size} "
                  f"(records {batch_start} to {batch_end})")
            
            # Create tasks for batch
            tasks = []
            for i, record in enumerate(batch):
                task = asyncio.create_task(
                    process_single_record(processor, record, semaphore, batch_start + i, model)
                )
                tasks.append(task)
            
            # Execute batch with progress bar
            batch_results = await tqdm.gather(*tasks, desc=f"Batch {batch_start//batch_size + 1}")
            all_results.extend(batch_results)
            
            # Print batch statistics
            batch_time = time.time() - start_time
            avg_time = batch_time / len(all_results)
            throughput = len(all_results) / batch_time
            print(f"Batch complete. Overall: {len(all_results)} requests in {batch_time:.2f}s")
            print(f"Average: {avg_time:.3f}s/request, Throughput: {throughput:.2f} requests/s")
        
        end_time = time.time()
        total_time = end_time - start_time
        
        print(f"\n{'='*60}")
        print(f"FINAL STATISTICS:")
        print(f"Total requests: {len(all_results)}")
        print(f"Total time: {total_time:.2f} seconds")
        print(f"Average time per request: {total_time / len(all_results):.3f} seconds")
        print(f"Overall throughput: {len(all_results) / total_time:.2f} requests/second")
        print(f"{'='*60}\n")
    
    # Write results to output file
    print(f"Writing results to {output_file}...")
    async with aiofiles.open(output_file, 'w', encoding='utf-8') as f:
        for result in all_results:
            await f.write(json.dumps(result, ensure_ascii=False) + '\n')
    
    print("Processing complete!")
    
    # Print error statistics
    successful = sum(1 for r in all_results if "error" not in r)
    failed = len(all_results) - successful
    print(f"Successful: {successful}, Failed: {failed}")
    if failed > 0:
        print(f"Success rate: {(successful/len(all_results)*100):.2f}%")

async def process_single_record(
    processor: LoadBalancedVLLMProcessor, 
    record: Dict[str, Any], 
    semaphore: asyncio.Semaphore,
    index: int,
    model: str
) -> Dict[str, Any]:
    """Process a single record"""
    try:
        prompt = record.get("prompt", "") or record.get("input", "")
        if not prompt:
            return {**record, "predicted_output": "", "prob": 0.0, "error": "No prompt found"}
        
        result = await processor.get_completion(prompt, semaphore, model)
        
        enhanced_record = {**record}
        enhanced_record.update(result)
        
        return enhanced_record
        
    except Exception as e:
        return {**record, "predicted_output": "", "prob": 0.0, "error": f"Processing error: {str(e)}"}

async def main():
    strategy = "reasoning_tokens"
    top_k = 15
    model_names = ["glm-4.5-air", "Qwen3-4B-Thinking-2507", "QwQ-32B", "gpt-oss-20b", "DeepSeek-R1-0528-Qwen3-8B", "Qwen3-32B"]
    trick = "oversampling_focal_loss"
    local_model_name = "MODELS/Qwen3-4B-Instruct-2507-full_sft_25"
    
    # Define all 4 server URLs (matching your 4 GPUs)
    server_urls = [
        "http://localhost:8210/v1",
        "http://localhost:8211/v1",
        "http://localhost:8212/v1",
        "http://localhost:8213/v1"
    ]
    
    for model_name in model_names:
        print(f"\n{'='*60}")
        print(f"Processing model: {model_name}")
        print(f"{'='*60}")

        input_file = f'datasets/{model_name}/test.jsonl'
        output_path = f"test_result/{model_name}"
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        output_file = f"test_result/{model_name}/{strategy}_top{top_k}_{trick}_output.jsonl"

        sample_ratio = 1.0
        
        # Optimized parameters for 4 A100 GPUs
        # With 4 servers, you can handle more concurrent requests
        max_concurrent = 200  # 50 requests per GPU server
        api_key = "token-abc123"
        
        await process_jsonl_file(
            input_file=input_file,
            output_file=output_file,
            model=local_model_name,
            max_concurrent=max_concurrent,
            server_urls=server_urls,
            api_key=api_key,
            sample_ratio=sample_ratio,
            batch_size=1000  # Process 1000 records at a time
        )

if __name__ == "__main__":
    asyncio.run(main())