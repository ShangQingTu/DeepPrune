import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import json
from transformers import AutoTokenizer
from DeepPrune.similar_util import *
from DeepPrune.model_generate_util import process_strings_with_vllm,process_strings_sync
import asyncio
import aiohttp
from typing import List, Tuple, Optional
import time
import random
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import partial
from datetime import datetime

# define needed parameters
cluster_data_num = 32 # if the number of answers exceed this number, then stop generating
tokenizer_path = "local_tokenizer"
judge_model_path = "MODELS/Qwen3-4B-Instruct-2507-full_sft_25_oversampling_focal_loss"
thresholds =  [0.5] #[0.25, 0.37, 0.5, 0.75]  # List of thresholds to test
comparison_ans_num = 10 # compare with the first few answers in the cluster to decide whether to add the new answer into the cluster
replace = False # whether replace the sorted answer
sup_cluster_num = 16 # if the number of clusters exceed this number, then increase the threshold by 0.03, down to 0.9
sample_num_when_single_cluster = 64  # when the largest cluster size is 1, randomly sample this number of answers to vote for the final answer


def process_single_file(file, test_data_file_path, sort_data_file_path, tokenizer, judge_model_path, 
                       threshold, comparison_ans_num, cluster_data_num, sup_cluster_num, replace,
                       sample_num_when_single_cluster):
    """
    Process a single JSON file and return statistics
    """
    clusters = []
    now_threshold = threshold
    file_all_tokens = 0
    file_optimized_tokens = 0
    file_is_correct = 0

    only_greedy_clustering_tokens = 0
    only_greedy_clustering_is_correct = 0
    
    if not file.endswith('.json'):
        return None
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] Starting file: {file} with threshold: {threshold:.2f}")
    file_path = os.path.join(test_data_file_path, file)
    
    with open(file_path, 'r') as f:
        data = json.load(f)
        for ans in data["answer"]:
            file_all_tokens += len(tokenizer.tokenize(ans))

        if replace or not os.path.exists(os.path.join(sort_data_file_path, file)):
            sorted_data = sort_data(data=data, tokenizer=tokenizer, stratergy="reasoning_tokens", k=25, 
                                   get_complete_sentence=True, contain_problem=False)
            with open(os.path.join(sort_data_file_path, file), 'w') as f_out:
                json.dump(data, f_out, indent=4)
        else:
            with open(os.path.join(sort_data_file_path, file), 'r') as f_in:
                sorted_data = json.load(f_in)
        
        # Greedy clustering
        for i in range(len(sorted_data["truncated_answers"])):
            if i == 0:
                clusters.append([i])
            else:
                is_clustered = False
                for j in range(len(clusters)):
                    ans_num_in_cluster = len(clusters[j])
                    if ans_num_in_cluster >= comparison_ans_num:
                        compare_indices = clusters[j][:comparison_ans_num]
                    else:
                        compare_indices = clusters[j]
                    
                    prompts = []
                    comparisons = []
                    for idx in compare_indices:
                        ans1 = sorted_data["truncated_answers"][idx]
                        ans2 = sorted_data["truncated_answers"][i]
                        prompt = f"### Answer 1:\n{ans1}\n\n### Answer 2:\n{ans2} Only answer with 'identical' or 'not identical'."
                        prompts.append(prompt)
                        comparisons.append(idx)
                    
                    first_tokens, log_probs = process_strings_sync(
                        data=prompts,
                        model=judge_model_path,
                        max_concurrent=128,
                        show_progress=False
                    )
                    
                    decisions = []
                    probs = []

                    for k in range(len(first_tokens)):
                        token = first_tokens[k]
                        prob = np.exp(log_probs[k])
                        # here we define the prob is the probability of "not identical"
                        if 'not' in token:
                            pass
                        elif 'ide' in token:
                            prob = 1 - prob
                        else:
                            continue
                        probs.append(prob)
                        decisions.append(prob <= now_threshold) # if prob <= threshold, then "identical", else "not identical"
                        
                    
                    # majority voting
                    if sum(decisions) > len(decisions) / 2:
                        clusters[j].append(i)
                        is_clustered = True
                        break
                    
                if not is_clustered:
                    clusters.append([i])
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    if len(clusters) > sup_cluster_num:
                        # now_threshold += 0.03
                        # if now_threshold > 0.9:
                        #     now_threshold = 0.9

                        now_threshold -= 0.03
                        if now_threshold < 0.1:
                            now_threshold = 0.1

                        print(f"  [{timestamp}] [{file}] Number of clusters exceeded {sup_cluster_num}, increasing threshold to {now_threshold:.2f}")
                    if len(clusters) >= cluster_data_num:
                        break
                else:
                    continue
        
        # Calculate statistics
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"  [{timestamp}] [{file}] Total answers: {len(data['answer'])}, Clusters formed: {len(clusters)}")
        
        # get the key of all clusters

        largest_cluster = max(clusters, key=len)
        print(f"  [{timestamp}] [{file}] Largest cluster size: {len(largest_cluster)}")

        # go over all the elements in the clusters and observe whether the correct answer is in the clusters
        for cluster_element in clusters:
            only_greedy_clustering_tokens += sorted_data["original_token_counts"][cluster_element[0]]
            is_correct_greedy = grade_answer_verl(sorted_data["answer"][cluster_element[0]], data["true_answer"])
            if is_correct_greedy:
                only_greedy_clustering_is_correct = 1
                break
        
        for i in range(len(sorted_data["answer"])):
            for cluster in clusters:
                if i == cluster[0]:
                    break
            file_optimized_tokens += sorted_data["truncated_token_counts"][i]


        
        if len(largest_cluster) == 1:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"  [{timestamp}] [{file}] Largest cluster size is 1, using random sampling with sample_num = {sample_num_when_single_cluster}")
            
            all_indices = list(range(len(sorted_data["answer"])))
            sampled_indices = random.sample(all_indices, min(sample_num_when_single_cluster, len(all_indices)))
            
            for i in range(len(sorted_data["answer"])):
                if i in sampled_indices:
                    file_optimized_tokens += sorted_data["original_token_counts"][i]
                else:
                    file_optimized_tokens += sorted_data["truncated_token_counts"][i]
            
            exacted_answer_dict = {}
            for idx in sampled_indices:
                exacted_answer = sorted_data["extracted_answers"][idx]
                complete_ans = sorted_data["answer"][idx]
                if exacted_answer_dict == {}:
                    exacted_answer_dict[exacted_answer] = 1
                else:
                    is_all_different = True
                    for key in exacted_answer_dict.keys():
                        is_same = grade_answer_verl(complete_ans, key)
                        if is_same:
                            exacted_answer_dict[key] += 1
                            is_all_different = False
                            break
                    if is_all_different:
                        exacted_answer_dict[exacted_answer] = 1

            if exacted_answer_dict: 
                final_answer = max(exacted_answer_dict, key=exacted_answer_dict.get)
            else:
                final_answer = sorted_data["extracted_answers"][sampled_indices[0]] if sampled_indices else ""
                
        else:
            indices_in_largest = set(largest_cluster)
            for i in range(len(sorted_data["answer"])):
                if i not in indices_in_largest:
                    file_optimized_tokens += sorted_data["truncated_token_counts"][i]
            
            complete_ans_num = min(len(largest_cluster), comparison_ans_num)
            for i in range(len(largest_cluster)):
                idx = largest_cluster[i]
                if i < complete_ans_num:
                    file_optimized_tokens += sorted_data["original_token_counts"][idx]
                else:
                    file_optimized_tokens += sorted_data["truncated_token_counts"][idx]
            
            # Generate final answer
            exacted_answer_dict = {}
            for i in range(complete_ans_num):
                idx = largest_cluster[i]
                exacted_answer = sorted_data["extracted_answers"][idx]
                complete_ans = sorted_data["answer"][idx]
                if exacted_answer_dict == {}:
                    exacted_answer_dict[exacted_answer] = 1
                else:
                    is_all_different = True
                    for key in exacted_answer_dict.keys():
                        is_same = grade_answer_verl(complete_ans, key)
                        if is_same:
                            exacted_answer_dict[key] += 1
                            is_all_different = False
                            break
                    if is_all_different:
                        exacted_answer_dict[exacted_answer] = 1

            final_answer = max(exacted_answer_dict, key=exacted_answer_dict.get)

        is_correct =  grade_answer_mathd(final_answer, data["true_answer"]) or grade_answer_sympy(final_answer, data["true_answer"])
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"  [{timestamp}] [{file}] Final answer: {final_answer}, True answer: {data['true_answer']}, Is correct: {is_correct}")
        print(f"  [{timestamp}] [{file}] Extracted answer counts: {exacted_answer_dict}")
        print(f"  [{timestamp}] [{file}] COMPLETED")
        print("-"*50)
        
        file_is_correct = int(is_correct)
    
    return {
        'file': file,
        'all_tokens': file_all_tokens,
        'optimized_tokens': file_optimized_tokens,
        'is_correct': file_is_correct,
        'threshold': threshold,
        'only_greedy_clustering_tokens': only_greedy_clustering_tokens,
        'only_greedy_clustering_is_correct': only_greedy_clustering_is_correct
    }


# load test data
test_data_path = 'online_test_data'
sort_data_path = 'sorted_data'

# Create results summary file
results_summary = []

for test_model_folder in os.listdir(test_data_path):
    test_model_data_path = os.path.join(test_data_path, test_model_folder)
    if not os.path.exists(os.path.join(sort_data_path, test_model_folder)) or replace:
        os.makedirs(os.path.join(sort_data_path, test_model_folder), exist_ok=True)

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(tokenizer_path, test_model_folder), trust_remote_code=True)
    
    for test_datasets in os.listdir(test_model_data_path):

         
        test_data_file_path = os.path.join(test_model_data_path, test_datasets)
        
        if not os.path.exists(os.path.join(sort_data_path, test_model_folder, test_datasets)) or replace:
            os.makedirs(os.path.join(sort_data_path, test_model_folder, test_datasets), exist_ok=True)
        sort_data_file_path = os.path.join(sort_data_path, test_model_folder, test_datasets)

        # Get all JSON files
        json_files = [f for f in os.listdir(test_data_file_path) if f.endswith('.json')]
        total_files = len(json_files)
        
        # Loop through each threshold value
        for threshold in thresholds:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"\n{'='*80}")
            print(f"[{timestamp}] Processing Model: {test_model_folder}, Dataset: {test_datasets}")
            print(f"[{timestamp}] Threshold: {threshold:.2f}")
            print(f"[{timestamp}] Total files to process: {total_files}")
            print(f"{'='*80}\n")
            
            # Parallel processing using ThreadPoolExecutor
            all_token_counts = 0
            optimized_token_counts = 0
            is_correct_counts = 0
            completed_files = 0
            greedy_clustering_token_counts = 0
            greedy_clustering_correct_counts = 0
            
            # Create partial function with fixed parameters
            process_func = partial(
                process_single_file,
                test_data_file_path=test_data_file_path,
                sort_data_file_path=sort_data_file_path,
                tokenizer=tokenizer,
                judge_model_path=judge_model_path,
                threshold=threshold,
                comparison_ans_num=comparison_ans_num,
                cluster_data_num=cluster_data_num,
                sup_cluster_num=sup_cluster_num,
                replace=replace,
                sample_num_when_single_cluster=sample_num_when_single_cluster
            )
            
            # Use ThreadPoolExecutor for parallel processing
            max_workers = min(4, len(json_files))
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit all tasks
                future_to_file = {executor.submit(process_func, file): file for file in json_files}
                
                # Process results as they complete
                for future in as_completed(future_to_file):
                    try:
                        result = future.result()
                        if result:
                            completed_files += 1
                            all_token_counts += result['all_tokens']
                            optimized_token_counts += result['optimized_tokens']
                            is_correct_counts += result['is_correct']
                            greedy_clustering_token_counts += result['only_greedy_clustering_tokens']
                            greedy_clustering_correct_counts += result['only_greedy_clustering_is_correct']
                            
                            # Print progress update
                            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            progress_pct = (completed_files / total_files) * 100
                            print(f"\n[{timestamp}] PROGRESS (Threshold={threshold:.2f}): {completed_files}/{total_files} files completed ({progress_pct:.1f}%)")
                            print(f"[{timestamp}] Current Accuracy: {is_correct_counts}/{completed_files} ({is_correct_counts/completed_files*100:.2f}%)")
                            print(f"[{timestamp}] Token Reduction so far: {1 - optimized_token_counts / all_token_counts:.4f}\n")
                            print(f"[{timestamp}] Greedy Clustering Only - Current Accuracy: {greedy_clustering_correct_counts}/{completed_files} ({greedy_clustering_correct_counts/completed_files*100:.2f}%)")
                            print(f"[{timestamp}] Greedy Clustering Only - Token Reduction so far: {1 - greedy_clustering_token_counts / all_token_counts:.4f}\n")
                            print("-"*50)
                    except Exception as e:
                        file = future_to_file[future]
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        print(f"[{timestamp}] ERROR processing {file}: {str(e)}")
            
            # Calculate final statistics for this threshold
            accuracy = is_correct_counts / len(json_files)
            token_reduction = 1 - optimized_token_counts / all_token_counts
            
            # Store results
            results_summary.append({
                'model': test_model_folder,
                'dataset': test_datasets,
                'threshold': threshold,
                'accuracy': accuracy,
                'correct_count': is_correct_counts,
                'total_files': len(json_files),
                'original_tokens': all_token_counts,
                'optimized_tokens': optimized_token_counts,
                'token_reduction': token_reduction,
                'greedy_clustering_tokens': greedy_clustering_token_counts,
                'greedy_clustering_correct': greedy_clustering_correct_counts
            })
            
            # Print final statistics for this threshold
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"\n{'='*80}")
            print(f"[{timestamp}] FINAL RESULTS - Model: {test_model_folder}, Dataset: {test_datasets}, Threshold: {threshold:.2f}")
            print(f"[{timestamp}] Original token counts: {all_token_counts}")
            print(f"[{timestamp}] Optimized token counts: {optimized_token_counts}")
            print(f"[{timestamp}] pass@1 Accuracy: {accuracy:.4f} ({is_correct_counts}/{len(json_files)})")
            print(f"[{timestamp}] Token reduction: {token_reduction:.4f}")
            print(f"[{timestamp}] Greedy Clustering Only - Token counts: {greedy_clustering_token_counts}")
            print(f"[{timestamp}] Greedy Clustering Only - Accuracy: {greedy_clustering_correct_counts}/{len(json_files)} ({greedy_clustering_correct_counts/len(json_files):.4f})")
            print(f"{'='*80}\n")
        
        # Print summary comparison for all thresholds for this dataset
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n{'#'*80}")
        print(f"[{timestamp}] THRESHOLD COMPARISON SUMMARY")
        print(f"[{timestamp}] Model: {test_model_folder}, Dataset: {test_datasets}")
        print(f"{'#'*80}")
        print(f"{'Threshold':<12} {'Accuracy':<12} {'Token Reduction':<18} {'Correct/Total':<15}")
        print(f"{'-'*80}")
        
        dataset_results = [r for r in results_summary if r['model'] == test_model_folder and r['dataset'] == test_datasets]
        for result in dataset_results:
            print(f"{result['threshold']:<12.2f} {result['accuracy']:<12.4f} {result['token_reduction']:<18.4f} {result['correct_count']}/{result['total_files']}")
        print(f"{'#'*80}\n")

# Save results summary to CSV
if results_summary:
    df_results = pd.DataFrame(results_summary)
    output_csv = os.path.join(sort_data_path, 'threshold_comparison_results.csv')
    df_results.to_csv(output_csv, index=False)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{timestamp}] Results summary saved to: {output_csv}")
    
    # Print overall summary
    print(f"\n{'='*80}")
    print(f"[{timestamp}] OVERALL SUMMARY")
    print(f"{'='*80}")
    print(df_results.to_string(index=False))
    print(f"{'='*80}\n")