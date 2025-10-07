import asyncio
import aiohttp
from typing import List, Tuple, Optional
import time
from tqdm.asyncio import tqdm
import random
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

class VLLMProcessor:
    def __init__(self, base_url: str = "http://localhost:8210/v1", api_key: str = "token-abc123"):
        self.base_url = base_url
        self.api_key = api_key
        self.session = None
    
    async def __aenter__(self):
        connector = aiohttp.TCPConnector(limit=1000, limit_per_host=1000)
        timeout = aiohttp.ClientTimeout(total=600)
        self.session = aiohttp.ClientSession(
            connector=connector, 
            timeout=timeout,
            headers={"Authorization": f"Bearer {self.api_key}"}
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def get_completion(self, prompt: str, semaphore: asyncio.Semaphore, model: str) -> dict:
        """Get completion from vLLM server with first token probabilities"""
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
                        return {"first_token": "", "log_prob": 0.0, "error": f"HTTP {response.status}: {error_text}"}
            
            except Exception as e:
                return {"first_token": "", "log_prob": 0.0, "error": str(e)}
    
    def extract_first_token_info(self, response: dict) -> dict:
        """Extract first token and its probability from the chat completion response"""
        try:
            choices = response.get("choices", [])
            if not choices:
                return {"first_token": "", "log_prob": 0.0, "error": "No choices in response"}
            
            choice = choices[0]
            message = choice.get("message", {})
            
            # Get logprobs information from chat completion format
            logprobs_info = choice.get("logprobs", {})
            if not logprobs_info:
                return {"first_token": "", "log_prob": 0.0, "error": "No logprobs in response"}
            
            # Get the first token's information from chat completion format
            content_logprobs = logprobs_info.get("content", [])
            
            if not content_logprobs or len(content_logprobs) == 0:
                return {"first_token": "", "log_prob": 0.0, "error": "No content logprobs available"}
            
            first_token_info = content_logprobs[0]
            first_token = first_token_info.get("token", "").lower().strip()
            first_token_logprob = first_token_info.get("logprob", None)
            
            if first_token_logprob is None:
                return {"first_token": "", "log_prob": 0.0, "error": "First token logprob is None"}
            
            return {
                "first_token": first_token,
                "log_prob": float(first_token_logprob)
            }
            
        except Exception as e:
            return {"first_token": "", "log_prob": 0.0, "error": f"Error extracting token info: {str(e)}"}

async def process_strings_with_vllm(
    data: List[str],
    model: str,
    max_concurrent: int = 50,
    base_url: str = "http://localhost:8210/v1",
    api_key: str = "token-abc123",
    sample_ratio: float = 1.0,
    show_progress: bool = True
) -> Tuple[List[str], List[float]]:
    if sample_ratio < 1.0:
        sample_size = max(1, int(len(data) * sample_ratio))
        data = random.sample(data, sample_size)
        print(f"Sampling {sample_size} records ({sample_ratio * 100:.1f}%) for processing.")
    
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async with VLLMProcessor(base_url, api_key) as processor:
        # print(f"Processing {len(data)} strings with {max_concurrent} concurrent requests...")
        
        tasks = []
        for i, text in enumerate(data):
            task = asyncio.create_task(
                process_single_string(processor, text, semaphore, model)
            )   
            tasks.append(task)
        
        start_time = time.time()
        
        if show_progress:
            results = await tqdm.gather(*tasks, desc="Processing strings")
        else:
            results = await asyncio.gather(*tasks)
            
        end_time = time.time()
        
        # print(f"Completed {len(results)} requests in {end_time - start_time:.2f} seconds")
        # print(f"Average time per request: {(end_time - start_time) / len(results):.3f} seconds")
    
    first_tokens = []
    log_probs = []
    
    for result in results:
        if "error" in result and result["error"]:
            first_tokens.append("")
            log_probs.append(0.0)
            print(f"Error processing: {result['error']}")
        else:
            first_tokens.append(result["first_token"])
            log_probs.append(result["log_prob"])
    
    successful = sum(1 for r in results if "error" not in r or not r["error"])
    failed = len(results) - successful
    # print(f"Processing complete! Successful: {successful}, Failed: {failed}")
    
    return first_tokens, log_probs

async def process_single_string(
    processor: VLLMProcessor, 
    text: str, 
    semaphore: asyncio.Semaphore,
    model: str
) -> dict:
    """处理单个字符串"""
    try:
        if not text:
            return {"first_token": "", "log_prob": 0.0, "error": "Empty input string"}
        
        result = await processor.get_completion(text, semaphore, model)
        return result
        
    except Exception as e:
        return {"first_token": "", "log_prob": 0.0, "error": f"Processing error: {str(e)}"}


def process_strings_sync(
    data: List[str],
    model: str,
    max_concurrent: int = 50,
    base_url: str = "http://localhost:8210/v1",
    api_key: str = "token-abc123",
    sample_ratio: float = 1.0,
    show_progress: bool = True
) -> Tuple[List[str], List[float]]:
    """
    Synchronous wrapper function for processing strings through vLLM server to extract first tokens and their log probabilities.
    
    This function processes a list of input strings by sending them to a vLLM inference server and returns
    the first generated token along with its logarithmic probability for each input string. The function
    handles concurrent requests, sampling, and error handling internally.
    
    Args:
        data: List of input strings/prompts to be processed by the language model
        model: Name of the language model to use for inference (must be available on the vLLM server)
        max_concurrent: Maximum number of concurrent requests to the vLLM server (default: 50)
        base_url: Base URL of the vLLM server API endpoint (default: "http://localhost:8210/v1")
        api_key: API key for authentication with the vLLM server (default: "token-abc123")
        sample_ratio: Fraction of the input data to process, between 0.0 and 1.0 (default: 1.0 = process all)
                     Useful for testing or when working with large datasets
        show_progress: Whether to display a progress bar during processing (default: True)
    
    Returns:
        Tuple containing two lists:
        - List[str]: First generated tokens for each input string (lowercase, stripped)
        - List[float]: Logarithmic probabilities of the first tokens
    
    Raises:
        ConnectionError: If unable to connect to the vLLM server
        RuntimeError: If there are issues with the async event loop or processing
        ValueError: If input parameters are invalid (e.g., empty data list, invalid sample_ratio)
    
    Note:
        - For failed requests, the function returns empty strings and 0.0 probabilities
        - The function uses asyncio.run() internally, so it should not be called from within
          an existing async context
        - Processing time and success/failure statistics are printed to stdout
        - Input strings are wrapped in a specialized prompt for scientific problem verification
    
    Example:
        >>> data = ["What is photosynthesis?", "Explain quantum mechanics"]
        >>> tokens, probs = process_strings_sync(data, "qwen-7b", max_concurrent=10)
        >>> print(f"First tokens: {tokens}")
        >>> print(f"Log probabilities: {probs}")
    """
    return asyncio.run(
        process_strings_with_vllm(
            data=data,
            model=model,
            max_concurrent=max_concurrent,
            base_url=base_url,
            api_key=api_key,
            sample_ratio=sample_ratio,
            show_progress=show_progress
        )
    )
    
    

def cluster_with_representatives(similarity_matrix, represent_num, max_k=20):
    """
    Perform clustering based on a similarity matrix and return representative elements for each cluster.

    Args:
        similarity_matrix : np.ndarray
            A square (n_samples, n_samples) similarity matrix where higher values indicate greater similarity.
        represent_num : int
            Number of representative elements to return per cluster.
        max_k : int, optional
            Maximum number of clusters to consider when determining the optimal number of clusters (default: 20).

    Returns:
        clusters : list of list
            Each sublist contains the original indices of samples belonging to one cluster.
        representatives : list of list
            Each sublist contains the original indices of the top `represent_num` most representative samples in the corresponding cluster.
        cluster_num : int
            The actual number of clusters formed.
    """
    # Input validation: ensure the similarity matrix is square
    if similarity_matrix.shape[0] != similarity_matrix.shape[1]:
        raise ValueError("Similarity matrix must be square")
    
    n_samples = similarity_matrix.shape[0]
    # Adjust represent_num if it exceeds the total number of samples
    if represent_num > n_samples:
        represent_num = n_samples
    
    # Handle edge case: if all similarity values are identical, each sample forms its own cluster
    max_sim = np.max(similarity_matrix)
    min_sim = np.min(similarity_matrix)
    if max_sim == min_sim:
        clusters = [[i] for i in range(n_samples)]
        representatives = [[i] for i in range(n_samples)]
        return clusters, representatives, n_samples
    
    # Convert similarity to dissimilarity (distance): higher distance means less similar
    dissimilarity_matrix = max_sim - similarity_matrix
    
    # Enforce zero distance for self-comparisons (diagonal elements)
    np.fill_diagonal(dissimilarity_matrix, 0)
    
    # Ensure the distance matrix is symmetric (required for clustering algorithms)
    dissimilarity_matrix = (dissimilarity_matrix + dissimilarity_matrix.T) / 2
    
    # Convert the square distance matrix into a condensed distance vector for hierarchical clustering
    dist_vector = squareform(dissimilarity_matrix)
    
    # Perform hierarchical clustering using average linkage
    linkage_matrix = linkage(dist_vector, method='average')
    
    # Determine the optimal number of clusters
    if n_samples <= 2:
        # Trivial case: each sample is its own cluster
        optimal_k = n_samples
    else:
        # Define the range of possible cluster counts
        k_min = 2
        k_max = min(max_k, n_samples - 1)
        
        if k_max <= k_min:
            # Fallback when range is too narrow
            optimal_k = k_min if k_min <= n_samples else n_samples
        else:
            # Evaluate clustering quality using silhouette score for different k values
            silhouette_scores = []
            valid_ks = []
            
            for k in range(k_min, k_max + 1):
                try:
                    # Obtain cluster labels for k clusters
                    cluster_labels = fcluster(linkage_matrix, k, criterion='maxclust')
                    
                    # Count samples per cluster
                    unique_labels, counts = np.unique(cluster_labels, return_counts=True)
                    
                    # Silhouette score requires at least two samples per cluster
                    if len(unique_labels) == k and np.all(counts >= 2):
                        score = silhouette_score(dissimilarity_matrix, cluster_labels, metric='precomputed')
                        silhouette_scores.append(score)
                        valid_ks.append(k)
                    else:
                        # Penalize configurations with singleton clusters
                        silhouette_scores.append(-1)
                        valid_ks.append(k)
                except Exception:
                    # In case of any error (e.g., invalid clustering), assign a low score
                    silhouette_scores.append(-1)
                    valid_ks.append(k)
            
            # Select the k with the highest silhouette score, if valid
            if len(silhouette_scores) > 0 and max(silhouette_scores) > -1:
                optimal_k = valid_ks[np.argmax(silhouette_scores)]
            else:
                # Fallback: use a reasonable default if silhouette analysis fails
                optimal_k = min(5, n_samples)
    
    # Generate final cluster assignments using the optimal number of clusters
    final_labels = fcluster(linkage_matrix, optimal_k, criterion='maxclust')
    
    # Organize samples into clusters based on their labels
    clusters = []
    unique_labels = np.unique(final_labels)
    for label in unique_labels:
        cluster_indices = np.where(final_labels == label)[0].tolist()
        clusters.append(cluster_indices)
    
    # Identify representative elements for each cluster
    representatives = []
    for cluster in clusters:
        if len(cluster) == 0:
            continue
            
        if len(cluster) <= represent_num:
            # If cluster is small enough, include all members as representatives
            representatives.append(cluster.copy())
        else:
            # Compute average similarity of each member to all others in the same cluster
            cluster_similarities = []
            cluster_array = np.array(cluster)
            
            for idx in cluster:
                # Calculate mean similarity between current sample and all members of the cluster
                similarities_to_others = similarity_matrix[idx, cluster_array]
                avg_similarity = np.mean(similarities_to_others)
                cluster_similarities.append((idx, avg_similarity))
            
            # Sort by average similarity in descending order and select top `represent_num` samples
            cluster_similarities.sort(key=lambda x: x[1], reverse=True)
            top_representatives = [idx for idx, _ in cluster_similarities[:represent_num]]
            representatives.append(top_representatives)
    
    cluster_num = len(clusters)
    
    return clusters, representatives, cluster_num