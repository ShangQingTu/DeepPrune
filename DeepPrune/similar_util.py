"""
Answer checker API that uses sympy to simplify expressions and check for equality.

Call grade_answer(given_answer: str, ground_truth: str).
"""

import re
import json
import sympy
from pylatexenc import latex2text
from sympy.parsing import sympy_parser
from collections import Counter
from itertools import combinations
from typing import List, Optional
import numpy as np
import math
# Dan Hendrycks' code
def mathd_normalize_answer(answer: str | None) -> str | None:
    if answer is None:
        return None
    answer = answer.strip()
    try:
        # Remove enclosing `\text{}`.
        m = re.search("^\\\\text\{(?P<text>.+?)\}$", answer)
        if m is not None:
            answer = m.group("text").strip()
        return _strip_string(answer)
    except Exception:
        return answer


def _strip_string(string):
    def _fix_fracs(string):
        substrs = string.split("\\frac")
        new_str = substrs[0]
        if len(substrs) > 1:
            substrs = substrs[1:]
            for substr in substrs:
                new_str += "\\frac"
                if substr[0] == "{":
                    new_str += substr
                else:
                    try:
                        assert len(substr) >= 2
                    except Exception:
                        return string
                    a = substr[0]
                    b = substr[1]
                    if b != "{":
                        if len(substr) > 2:
                            post_substr = substr[2:]
                            new_str += "{" + a + "}{" + b + "}" + post_substr
                        else:
                            new_str += "{" + a + "}{" + b + "}"
                    else:
                        if len(substr) > 2:
                            post_substr = substr[2:]
                            new_str += "{" + a + "}" + b + post_substr
                        else:
                            new_str += "{" + a + "}" + b
        string = new_str
        return string

    def _fix_a_slash_b(string):
        if len(string.split("/")) != 2:
            return string
        a = string.split("/")[0]
        b = string.split("/")[1]
        try:
            a = int(a)
            b = int(b)
            assert string == "{}/{}".format(a, b)
            new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
            return new_string
        except Exception:
            return string

    def _remove_right_units(string):
        # "\\text{ " only ever occurs (at least in the val set) when describing units
        if "\\text{ " in string:
            splits = string.split("\\text{ ")
            assert len(splits) == 2
            return splits[0]
        else:
            return string

    def _fix_sqrt(string):
        if "\\sqrt" not in string:
            return string
        splits = string.split("\\sqrt")
        new_string = splits[0]
        for split in splits[1:]:
            if split[0] != "{":
                a = split[0]
                new_substr = "\\sqrt{" + a + "}" + split[1:]
            else:
                new_substr = "\\sqrt" + split
            new_string += new_substr
        return new_string

    # linebreaks
    string = string.replace("\n", "")
    # print(string)

    # remove inverse spaces
    string = string.replace("\\!", "")
    # print(string)

    # replace \\ with \
    string = string.replace("\\\\", "\\")
    # print(string)

    # replace tfrac and dfrac with frac
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    # print(string)

    # remove \left and \right
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    # print(string)

    # Remove circ (degrees)
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")

    # remove dollar signs
    string = string.replace("\\$", "")

    # remove units (on the right)
    string = _remove_right_units(string)

    # remove percentage
    string = string.replace("\\%", "")
    string = string.replace("\%", "")

    # " 0." equivalent to " ." and "{0." equivalent to "{." Alternatively, add "0" if "." is the start of the string
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    # if empty, return empty string
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string

    # to consider: get rid of e.g. "k = " or "q = " at beginning
    if len(string.split("=")) == 2:
        if len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]

    # fix sqrt3 --> sqrt{3}
    string = _fix_sqrt(string)

    # remove spaces
    string = string.replace(" ", "")

    # \frac1b or \frac12 --> \frac{1}{b} and \frac{1}{2}, etc. Even works with \frac1{72} (but not \frac{72}1). Also does a/b --> \\frac{a}{b}
    string = _fix_fracs(string)

    # manually change 0.5 --> \frac{1}{2}
    if string == "0.5":
        string = "\\frac{1}{2}"

    # NOTE: X/Y changed to \frac{X}{Y} in dataset, but in simple cases fix in case the model output is X/Y
    string = _fix_a_slash_b(string)

    return string


# sympy might hang -- we don't care about trying to be lenient in these cases
BAD_SUBSTRINGS = ["^{", "^("]
BAD_REGEXES = ["\^[0-9]+\^", "\^[0-9][0-9]+"]
TUPLE_CHARS = "()[]"


def _sympy_parse(expr: str):
    """Parses an expression with sympy."""
    py_expr = expr.replace("^", "**")
    return sympy_parser.parse_expr(
        py_expr,
        transformations=(sympy_parser.standard_transformations + (sympy_parser.implicit_multiplication_application,)),
    )


def _parse_latex(expr: str) -> str:
    """Attempts to parse latex to an expression sympy can read."""
    expr = expr.replace("\\tfrac", "\\frac")
    expr = expr.replace("\\dfrac", "\\frac")
    expr = expr.replace("\\frac", " \\frac")  # Play nice with mixed numbers.
    expr = latex2text.LatexNodes2Text().latex_to_text(expr)

    # Replace the specific characters that this parser uses.
    expr = expr.replace("√", "sqrt")
    expr = expr.replace("π", "pi")
    expr = expr.replace("∞", "inf")
    expr = expr.replace("∪", "U")
    expr = expr.replace("·", "*")
    expr = expr.replace("×", "*")

    return expr.strip()


def _is_float(num: str) -> bool:
    try:
        float(num)
        return True
    except ValueError:
        return False


def _is_int(x: float) -> bool:
    try:
        return abs(x - int(round(x))) <= 1e-7
    except Exception:
        return False


def _is_frac(expr: str) -> bool:
    return bool(re.search(r"^-?[0-9]+.?/0*[1-9][0-9]*.?$", expr))


def _str_is_int(x: str) -> bool:
    try:
        x = _strip_properly_formatted_commas(x)
        x = float(x)
        return abs(x - int(round(x))) <= 1e-7
    except Exception:
        return False


def _str_to_int(x: str) -> bool:
    x = x.replace(",", "")
    x = float(x)
    return int(x)


def _inject_implicit_mixed_number(step: str):
    """
    Automatically make a mixed number evalable
    e.g. 7 3/4 => 7+3/4
    """
    p1 = re.compile("([0-9]) +([0-9])")
    step = p1.sub("\\1+\\2", step)  ## implicit mults
    return step


def _strip_properly_formatted_commas(expr: str):
    # We want to be careful because we don't want to strip tuple commas
    p1 = re.compile("(\d)(,)(\d\d\d)($|\D)")
    while True:
        next_expr = p1.sub("\\1\\3\\4", expr)
        if next_expr == expr:
            break
        expr = next_expr
    return next_expr


def _normalize(expr: str) -> str:
    """Normalize answer expressions."""
    if expr is None:
        return None

    # Remove enclosing `\text{}`.
    m = re.search("^\\\\text\{(?P<text>.+?)\}$", expr)
    if m is not None:
        expr = m.group("text")

    expr = expr.replace("\\%", "%")
    expr = expr.replace("\\$", "$")
    expr = expr.replace("$", "")
    expr = expr.replace("%", "")
    expr = expr.replace(" or ", " , ")
    expr = expr.replace(" and ", " , ")

    expr = expr.replace("million", "*10^6")
    expr = expr.replace("billion", "*10^9")
    expr = expr.replace("trillion", "*10^12")

    for unit in [
        "degree",
        "cm",
        "centimeter",
        "meter",
        "mile",
        "second",
        "minute",
        "hour",
        "day",
        "week",
        "month",
        "year",
        "foot",
        "feet",
        "inch",
        "yard",
    ]:
        expr = re.sub(f"{unit}(es)?(s)? *(\^[0-9]+)?", "", expr)
    expr = re.sub("\^ *\\\\circ", "", expr)

    if len(expr) > 0 and expr[0] == "{" and expr[-1] == "}":
        expr = expr[1:-1]

    expr = re.sub(",\\\\! *", "", expr)
    if _is_float(expr) and _is_int(float(expr)):
        expr = str(int(round(float(expr))))
    if "\\" in expr:
        try:
            expr = _parse_latex(expr)
        except Exception:
            pass

    # edge case with mixed numbers and negative signs
    expr = re.sub("- *", "-", expr)

    expr = _inject_implicit_mixed_number(expr)
    expr = expr.replace(" ", "")

    # if we somehow still have latex braces here, just drop them
    expr = expr.replace("{", "")
    expr = expr.replace("}", "")

    # don't be case sensitive for text answers
    expr = expr.lower()

    if _str_is_int(expr):
        expr = str(_str_to_int(expr))

    return expr


def count_unknown_letters_in_expr(expr: str):
    expr = expr.replace("sqrt", "")
    expr = expr.replace("frac", "")
    letters_in_expr = set([x for x in expr if x.isalpha()])
    return len(letters_in_expr)


def should_allow_eval(expr: str):
    # we don't want to try parsing unknown text or functions of more than two variables
    if count_unknown_letters_in_expr(expr) > 2:
        return False

    for bad_string in BAD_SUBSTRINGS:
        if bad_string in expr:
            return False

    for bad_regex in BAD_REGEXES:
        if re.search(bad_regex, expr) is not None:
            return False

    return True


def are_equal_under_sympy(ground_truth_normalized: str, given_normalized: str):
    are_equal = False
    try:
        expr = f"({ground_truth_normalized})-({given_normalized})"
        if should_allow_eval(expr):
            sympy_diff = _sympy_parse(expr)
            simplified = sympy.simplify(sympy_diff)
            if simplified == 0:
                are_equal = True
    except Exception:
        pass
    return are_equal


def split_tuple(expr: str):
    """
    Split the elements in a tuple/interval, while handling well-formatted commas in large numbers
    """
    expr = _strip_properly_formatted_commas(expr)
    if len(expr) == 0:
        return []
    if len(expr) > 2 and expr[0] in TUPLE_CHARS and expr[-1] in TUPLE_CHARS and all([ch not in expr[1:-1] for ch in TUPLE_CHARS]):
        elems = [elem.strip() for elem in expr[1:-1].split(",")]
    else:
        elems = [expr]
    return elems


def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        retval = None
    else:
        retval = string[idx : right_brace_idx + 1]

    return retval


def remove_boxed(s):
    left = "\\boxed{"
    try:
        assert s[: len(left)] == left
        assert s[-1] == "}"
        return s[len(left) : -1]
    except Exception:
        return None


def extract_boxed_answer(solution: str) -> str:
    """Extract the answer from inside a LaTeX \\boxed{} command"""
    solution = last_boxed_only_string(solution)
    solution = remove_boxed(solution)
    return solution


def grade_answer_sympy(given_answer: str, ground_truth: str) -> bool:
    ground_truth_normalized = _normalize(ground_truth)
    given_normalized = _normalize(given_answer)

    if ground_truth_normalized is None:
        return False

    if ground_truth_normalized == given_normalized:
        return True

    if len(given_normalized) == 0:
        return False

    ground_truth_elems = split_tuple(ground_truth_normalized)
    given_elems = split_tuple(given_normalized)

    if len(ground_truth_elems) > 1 and (ground_truth_normalized[0] != given_normalized[0] or ground_truth_normalized[-1] != given_normalized[-1]):
        is_correct = False
    elif len(ground_truth_elems) != len(given_elems):
        is_correct = False
    else:
        for ground_truth_elem, given_elem in zip(ground_truth_elems, given_elems, strict=False):
            if _is_frac(ground_truth_elem) and _is_frac(given_elem):
                # if fractions aren't reduced, then shouldn't be marked as correct
                # so, we don't want to allow sympy.simplify in this case
                is_correct = ground_truth_elem == given_elem
            elif _str_is_int(ground_truth_elem) != _str_is_int(given_elem):
                # if the ground truth answer is an integer, we require the given answer to be a strict match (no sympy.simplify)
                is_correct = False
            else:
                is_correct = are_equal_under_sympy(ground_truth_elem, given_elem)
            if not is_correct:
                break

    return is_correct


def grade_answer_mathd(given_answer: str, ground_truth: str) -> bool:
    ground_truth_normalized_mathd = mathd_normalize_answer(ground_truth)
    given_answer_normalized_mathd = mathd_normalize_answer(given_answer)

    # be at least as lenient as mathd
    if ground_truth_normalized_mathd == given_answer_normalized_mathd:
        return True
    return False


def extract_answer(passage: str) -> str:
    if "\\boxed" in passage:
        return extract_boxed_answer(passage)
    return None


def grade_answer_verl(solution_str, ground_truth):
    if not ground_truth:
        return False
    if "\\boxed" in ground_truth:
        ground_truth = extract_answer(ground_truth)
    given_answer = None
    if "\\boxed" in solution_str:
        given_answer = extract_answer(solution_str)
    if given_answer is None:
        return False
    return grade_answer_mathd(given_answer, ground_truth) or grade_answer_sympy(given_answer, ground_truth)

def pass_at_k(all_count: int, correct_ans_count: int, k: int) -> float:
    """
    Calculate pass@k metric - the probability that at least one correct answer
    is found when sampling k attempts from all attempts.
    
    Args:
        all_count: Total number of answer attempts
        correct_ans_count: Number of correct answers
        k: Number of attempts to sample
    
    Returns:
        pass@k probability as float between 0 and 1
    """
    # Handle edge cases where calculation is straightforward
    if correct_ans_count == 0:
        return 0.0
    if k >= all_count:
        return 1.0 if correct_ans_count > 0 else 0.0
    if k == 0:
        return 0.0
    
    # Calculate probability that all k sampled attempts are incorrect
    incorrect_count = all_count - correct_ans_count
    
    # Use combinations to compute probability
    if k > incorrect_count:
        return 1.0
    
    # P(pass@k) = 1 - P(all k attempts are incorrect)
    prob_all_incorrect = math.comb(incorrect_count, k) / math.comb(all_count, k)
    return 1.0 - prob_all_incorrect

def majority_voting(answers: List[str]):
    """
    Perform majority voting on a list of answers.
    
    Args:
        answers (list): A list of answer strings. It must be completed answer which have '\\boxed' in it.
    Returns:
        **ans_dict** (dict): A dictionary where keys are unique answers and values are their respective counts.

        **final_voting_answer** (str or None): The answer with the highest count. If there is a tie, one of the top answers is returned. If the input list is empty, returns None.
        
        **final_voting_answer_num** (int): The count of the voting answer. If the input list is empty, returns 0.
    """
    if not answers:
        return None
    
    ans_dict = {}
    for ans in answers:
        extracted_ans = extract_answer(ans)
        is_clustered = False
        if ans_dict == {}:
            ans_dict[extracted_ans] = 1
        else:
            for key in ans_dict.keys():
                if grade_answer_verl(solution_str= ans, ground_truth= key):
                    ans_dict[key] += 1
                    is_clustered = True
                    break
            if not is_clustered:
                ans_dict[extracted_ans] = 1
    final_voting_answer = max(ans_dict, key=ans_dict.get)
    final_voting_answer_num = ans_dict[final_voting_answer]

    return ans_dict, final_voting_answer, final_voting_answer_num

def compare_string_lists(list1, list2):
    """
    Compare two string lists for differences and commonalities, considering element frequencies.
    
    Parameters:
    list1 (list): First list of strings
    list2 (list): Second list of strings
    
    Returns:
    dict: Dictionary containing:
        - 'common_elements': Common elements with their counts in both lists (dict: {element: (count_in_list1, count_in_list2)})
        - 'only_in_origin': Elements unique to the answer from original method(such as pipline) with their counts (dict: {element: count})
        - 'only_in_ours': Elements unique to the answer from our method(which is realized token by token and our goal is to realize the similar effect to the original method) with their counts (dict: {element: count})
        - 'total_common_count': Total count of common elements (sum of minimum occurrences for shared elements)
        - 'total_diff_count': Total count of differing elements (sum of unique elements in both lists)
    """
    # Count element frequencies in each list
    count1 = Counter(list1)
    count2 = Counter(list2)
    
    # Get all unique elements (union of both lists)
    all_elements = set(count1.keys()) | set(count2.keys())
    
    # Initialize result dictionary
    result = {
        'common_elements': {},
        'only_in_origin': {},
        'only_in_ours': {},
        'total_common_count': 0,
        'total_diff_count': 0
    }
    
    # Classify elements by occurrence in both lists
    for elem in all_elements:
        cnt1 = count1.get(elem, 0)
        cnt2 = count2.get(elem, 0)
        
        if cnt1 > 0 and cnt2 > 0:
            # Element exists in both lists (common element)
            min_count = min(cnt1, cnt2)  # Minimum occurrence count for common elements
            result['total_common_count'] += min_count
            result['common_elements'][elem] = (cnt1, cnt2)
        elif cnt1 > 0:
            # Element exists only in original method
            result['only_in_origin'][elem] = cnt1
            result['total_diff_count'] += cnt1
        else:  # cnt2 > 0
            # Element exists only in our method
            result['only_in_ours'][elem] = cnt2
            result['total_diff_count'] += cnt2
    
    return result

def find_same_answer(
    data_path, 
    strategy="token", 
    top_k=100, 
    get_complete_sentence=False,
    reasoning_tokens=None
):
    """
    Label all data with the same answer as the original method's answer. If the answer is different, label it as different.
    
    Args:
        data_path (str): Loaded data path, it is a json file.
        strategy (str): "token", "sentence", or "reasoning_tokens", the strategy to truncate the answer.
        top_k (int): 
            - When strategy is "token", consider the top_k tokens.
            - When strategy is "sentence", consider the top_k sentences.
            - When strategy is "reasoning_tokens", stop after encountering top_k reasoning tokens.
            - If top_k is 0, use the full answer.
        get_complete_sentence (bool): Whether to get the complete sentence when strategy is "token".
        reasoning_tokens (list or None): List of reasoning trigger words for "reasoning_tokens" strategy.
                                          If None, uses a default list.

    Returns:
        list: A list of dictionaries containing the data and their labels.
    """
    # Default reasoning tokens if not provided
    if reasoning_tokens is None:
        reasoning_tokens = [
            "therefore", "thus", "so", "hence", "then", "accordingly", "consequently",
            "alternatively", "hmm", "wait", "perhaps", "let me", "however", "but", 
            "another", "first", "finally", "moreover", "furthermore", "in conclusion"
        ]

    def truncate_tokens(text, k, complete_sentence):
        tokens = text.split()
        if len(tokens) <= k:
            return text
        truncated = ' '.join(tokens[:k])
        if complete_sentence:
            # Find the next sentence ending after the k-th token
            match = re.search(r'[.!?]', text[len(truncated):])
            if match:
                end_index = len(truncated) + match.start() + 1
                return text[:end_index]
        return truncated

    def truncate_sentences(text, k):
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) <= k:
            return text
        return ' '.join(sentences[:k])
    
    def truncate_reasoning_tokens(text, k, reasoning_tokens):
        # Split text into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        reasoning_count = 0
        result_sentences = []
        
        for sentence in sentences:
            sentence_tokens_count = 0
            for token in reasoning_tokens:
                pattern = r'\b' + re.escape(token) + r'\b'
                matches = re.findall(pattern, sentence, re.IGNORECASE)
                sentence_tokens_count += len(matches)
            
            result_sentences.append(sentence)
            reasoning_count += sentence_tokens_count
            
            if reasoning_count >= k:
                break
        
        return ' '.join(result_sentences)

    results = []
    with open(data_path, "r") as f:
        data = json.load(f)
        sample_indices = []
        for i in range(len(data["answer"])):
            if extract_answer(data["answer"][i]) is not None:
                sample_indices.append(i)
        sample_indices.sort()  # Ensure consistent order

        for i, j in combinations(sample_indices, 2):
            sample1 = data["answer"][i]
            sample2 = data["answer"][j]
            is_same = grade_answer_verl(sample1, sample2)

            # Apply truncation based on strategy
            if top_k != 0:
                if strategy == "token":
                    truncated1 = truncate_tokens(sample1, top_k, get_complete_sentence)
                    truncated2 = truncate_tokens(sample2, top_k, get_complete_sentence)
                elif strategy == "sentence":
                    truncated1 = truncate_sentences(sample1, top_k)
                    truncated2 = truncate_sentences(sample2, top_k)
                elif strategy == "reasoning_tokens":
                    truncated1 = truncate_reasoning_tokens(sample1, top_k, reasoning_tokens)
                    truncated2 = truncate_reasoning_tokens(sample2, top_k, reasoning_tokens)
                else:
                    raise ValueError("Invalid strategy. Choose 'token', 'sentence', or 'reasoning_tokens'.")
            else:
                # No truncation
                truncated1 = sample1
                truncated2 = sample2

            results.append({
                "problem": data["problem"],
                "answer1": truncated1,
                "answer2": truncated2,
                "label": int(is_same)
            })
    return results

import re
from collections import Counter

def prepare_dataset(data, k, strategy="tokens", get_complete_sentence=True, 
                   contain_promblem=False, reasoning_tokens=None, 
                   oversampling=False, oversampling_scale=2):
    """
    Prepares the dataset for Llama Factory fine-tuning with flexible truncation strategies.

    Args:
        data (list): A list of dictionaries, where each dictionary has
                     'answer1', 'answer2', and 'label' keys.
        k (int): The number of initial tokens/sentences to use from each answer.
        strategy (str): "tokens", "sentences", or "reasoning_tokens", the truncation strategy.
        get_complete_sentence (bool): Whether to get complete sentences when using token truncation.
        contain_promblem (bool): Whether to include the problem statement in the input.
        reasoning_tokens (list): List of reasoning tokens to look for when using "reasoning_tokens" strategy.
        oversampling (bool): Whether to perform oversampling for minority class.
        oversampling_scale (int): The scale factor for oversampling minority class.

    Returns:
        list: A list of dictionaries in the Alpaca format.
    """
    
    # Default reasoning tokens if not provided
    if reasoning_tokens is None:
        reasoning_tokens = ["therefore", "thus", "so", "hence", "then", "accordingly", "consequently","alternatively", "hmm", "wait", "perhaps", "let me", "however", "but", "another", "first"]
    
    # Perform oversampling if requested
    if oversampling:
        # Count labels
        label_counts = Counter(entry["label"] for entry in data)
        print(f"Before oversampling - Label distribution: {dict(label_counts)}")
        
        # Find minority and majority classes
        minority_label, minority_count = min(label_counts.items(), key=lambda x: x[1])
        majority_label, majority_count = max(label_counts.items(), key=lambda x: x[1])
        
        # Calculate target count for minority class
        target_count = int(minority_count * oversampling_scale)
        
        # Extract minority class samples
        minority_samples = [entry for entry in data if entry["label"] == minority_label]
        
        # Oversample minority class
        oversampled_minority = []
        for i in range(target_count - minority_count):
            oversampled_minority.append(minority_samples[i % minority_count])
        
        # Combine original data with oversampled data
        data = data + oversampled_minority
        
        # Print post-oversampling distribution
        new_label_counts = Counter(entry["label"] for entry in data)
        print(f"After oversampling - Label distribution: {dict(new_label_counts)}")
    
    def truncate_tokens(text, k, complete_sentence):
        tokens = text.split()
        if len(tokens) <= k:
            return text
        truncated = ' '.join(tokens[:k])
        if complete_sentence:
            # Find the next sentence ending after the k-th token
            match = re.search(r'[.!?]', text[len(truncated):])
            if match:
                end_index = len(truncated) + match.start() + 1
                return text[:end_index]
        return truncated

    def truncate_sentences(text, k):
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) <= k:
            return text
        return ' '.join(sentences[:k])
    
    def truncate_reasoning_tokens(text, k, reasoning_tokens):
        # Split text into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Count reasoning tokens across sentences
        reasoning_count = 0
        result_sentences = []
        
        for sentence in sentences:
            # Count reasoning tokens in this sentence (case-insensitive)
            sentence_tokens_count = 0
            for token in reasoning_tokens:
                # Use regex to find whole words only (avoid partial matches)
                pattern = r'\b' + re.escape(token) + r'\b'
                matches = re.findall(pattern, sentence, re.IGNORECASE)
                sentence_tokens_count += len(matches)
            
            # Add current sentence to result
            result_sentences.append(sentence)
            
            # Update total reasoning count
            reasoning_count += sentence_tokens_count
            
            # Stop if we've found at least k reasoning tokens
            if reasoning_count >= k:
                break
        
        return ' '.join(result_sentences)

    formatted_data = []
    for entry in data:
        # Apply truncation based on strategy
        if k != 0:
            if strategy == "tokens":
                answer1_snippet = truncate_tokens(entry["answer1"], k, get_complete_sentence)
                answer2_snippet = truncate_tokens(entry["answer2"], k, get_complete_sentence)
            elif strategy == "sentences":
                answer1_snippet = truncate_sentences(entry["answer1"], k)
                answer2_snippet = truncate_sentences(entry["answer2"], k)
            elif strategy == "reasoning_tokens":
                answer1_snippet = truncate_reasoning_tokens(entry["answer1"], k, reasoning_tokens)
                answer2_snippet = truncate_reasoning_tokens(entry["answer2"], k, reasoning_tokens)
            else:
                raise ValueError("Invalid strategy. Choose 'tokens', 'sentences', or 'reasoning_tokens'.")
        else:
            # No truncation
            answer1_snippet = entry["answer1"]
            answer2_snippet = entry["answer2"]
        
        label = "identical" if entry["label"] == 1 else "not identical"
        if not contain_promblem:
            formatted_entry = {
                "instruction": "You are an expert assistant specializing in scientific problem verification. Below are the initial parts of two responses to the same question. Your task is to predict if the final answers of these two complete responses will be identical.",
                "input": f"### Answer 1:\n{answer1_snippet}\n\n### Answer 2:\n{answer2_snippet} Only answer with 'identical' or 'not identical'.",
                "output": label
            }
        else:
            formatted_entry = {
                "instruction": "You are an expert assistant specializing in scientific problem verification. Analyze the provided problem and the initial parts of two responses to this problem. Your task is to predict if the final answers of these two complete responses will be identical.",
                "input": f"### Problem:\n{entry['problem']}\n\n### Answer 1:\n{answer1_snippet}\n\n### Answer 2:\n{answer2_snippet} Only answer with 'identical' or 'not identical'.",
                "output": label
            }
        formatted_data.append(formatted_entry)
    return formatted_data

import re
import json
from itertools import combinations

def sort_data(data, tokenizer, k, stratergy="tokens", get_complete_sentence=True, 
             contain_problem=False, reasoning_tokens=None):
    """
    Process data: truncate answers, sort them, and add related information
    
    Args:
        data (dict): JSON format data containing an "answer" field
        tokenizer (transformers.PreTrainedTokenizer): Tokenizer for caculating token lengths
        k (int): Truncation parameter
        strategy (str): Truncation strategy ("tokens", "sentences", or "reasoning_tokens")
        get_complete_sentence (bool): Whether to keep complete sentences when truncating
        contain_problem (bool): Whether the problem statement is included
        reasoning_tokens (list): List of reasoning tokens for "reasoning_tokens" strategy
        
    Returns:
        dict: Processed data with additional fields and sorted answer field
    """
    # Set default reasoning tokens if not provided
    if reasoning_tokens is None:
        reasoning_tokens = ["therefore", "thus", "so", "hence", "then", "accordingly", "consequently",
                           "alternatively", "hmm", "wait", "perhaps", "let me", "however", "but", "another", "first"]
    
    # Extract answers from the answer list
    extracted_answers = [extract_answer(ans) for ans in data["answer"]]
    
    # remove entries where extracted answer is None
    filtered_data = []
    filtered_extracted_answers = []
    for ans, ext_ans in zip(data["answer"], extracted_answers):
        if ext_ans is not None:
            filtered_data.append(ans)
            filtered_extracted_answers.append(ext_ans)
    data["answer"] = filtered_data
    extracted_answers = filtered_extracted_answers
    print(f"Number of answers after filtering: {len(data['answer'])}")
    
    # Define truncation functions that return both truncated text and token counts
    def truncate_tokens(text, k, complete_sentence, tokenizer):
        tokens = text.split()
        original_token_count = len(tokenizer.tokenize(text))
        if len(tokens) <= k:
            return text, original_token_count, original_token_count
        truncated = ' '.join(tokens[:k])
        truncated_token_count = k
        if complete_sentence:
            # Find the first sentence ending after the k-th token
            match = re.search(r'[.!?]', text[len(truncated):])
            if match:
                end_index = len(truncated) + match.start() + 1
                truncated_text = text[:end_index]
                truncated_token_count = len(tokenizer.tokenize(truncated_text))
                return truncated_text, original_token_count, truncated_token_count
        return truncated, original_token_count, truncated_token_count

    def truncate_sentences(text, k, tokenizer):
        sentences = re.split(r'(?<=[.!?])\s+', text)
        original_token_count = len(tokenizer.tokenize(text))
        if len(sentences) <= k:
            return text, original_token_count, original_token_count
        truncated = ' '.join(sentences[:k])
        truncated_token_count = len(tokenizer.tokenize(truncated))
        return truncated, original_token_count, truncated_token_count
    
    def truncate_reasoning_tokens(text, k, reasoning_tokens, tokenizer):
        # Split text into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        original_token_count = len(tokenizer.tokenize(text))
        
        # Count reasoning tokens across sentences
        reasoning_count = 0
        result_sentences = []
        
        for sentence in sentences:
            # Count reasoning tokens in this sentence (case-insensitive)
            sentence_tokens_count = 0
            for token in reasoning_tokens:
                pattern = r'\b' + re.escape(token) + r'\b'
                matches = re.findall(pattern, sentence, re.IGNORECASE)
                sentence_tokens_count += len(matches)
            
            # Add current sentence to result
            result_sentences.append(sentence)
            
            # Update total reasoning count
            reasoning_count += sentence_tokens_count
            
            # Stop if we've found at least k reasoning tokens
            if reasoning_count >= k:
                break
        
        truncated = ' '.join(result_sentences)
        truncated_token_count = len(tokenizer.tokenize(truncated))
        return truncated, original_token_count, truncated_token_count

    # Process each answer
    truncated_answers = []
    original_token_counts = []
    truncated_token_counts = []
    
    for answer in data["answer"]:
        if k != 0:
            if stratergy == "tokens":
                truncated, orig_count, trunc_count = truncate_tokens(
                    answer, k, get_complete_sentence,tokenizer)
            elif stratergy == "sentences":
                truncated, orig_count, trunc_count = truncate_sentences(answer, k, tokenizer)
            elif stratergy == "reasoning_tokens":
                truncated, orig_count, trunc_count = truncate_reasoning_tokens(
                    answer, k, reasoning_tokens, tokenizer)
            else:
                raise ValueError("Invalid strategy. Choose 'tokens', 'sentences', or 'reasoning_tokens'.")
        else:
            # No truncation
            orig_count = len(tokenizer.tokenize(answer))
            truncated = answer
            trunc_count = orig_count
        
        truncated_answers.append(truncated)
        original_token_counts.append(orig_count)
        truncated_token_counts.append(trunc_count)
    
    # Create a list of tuples with all information for sorting
    answer_info = list(zip(
        truncated_answers, 
        extracted_answers, 
        original_token_counts, 
        truncated_token_counts, 
        data["answer"]
    ))
    
    # Sort by truncated token count (ascending order)
    answer_info.sort(key=lambda x: x[3])
    
    # Unpack the sorted results
    sorted_truncated, sorted_extracted, sorted_orig_counts, sorted_trunc_counts, sorted_original = zip(*answer_info)
    
    # Update the data dictionary with new fields
    # Replace the original answer field with sorted original answers
    data["answer"] = list(sorted_original)
    data["truncated_answers"] = list(sorted_truncated)
    data["extracted_answers"] = list(sorted_extracted)
    data["original_token_counts"] = list(sorted_orig_counts)
    data["truncated_token_counts"] = list(sorted_trunc_counts)
    
    return data


def truncate_answer(
    answers: List[str],
    strategy: str = "tokens",
    top_k: int = 0,
    get_complete_sentence: bool = True,
    reasoning_tokens: Optional[List[str]] = None
) -> List[str]:
    """
    Truncates a list of answer strings according to the specified strategy.

    Args:
        answers (List[str]): A list of answer strings to truncate.
        strategy (str): Truncation strategy. One of "tokens", "sentences", or "reasoning_tokens".
        top_k (int): Number of tokens/sentences/reasoning tokens to keep. If 0, no truncation is applied.
        get_complete_sentence (bool): If True and strategy is "tokens", ensures truncation ends at a sentence boundary.
        reasoning_tokens (Optional[List[str]]): List of reasoning keywords for "reasoning_tokens" strategy.
            Defaults to common reasoning words if not provided.

    Returns:
        List[str]: A list of truncated answer strings.
    """
    if top_k == 0:
        return answers[:]

    # Set default reasoning tokens if not provided
    if reasoning_tokens is None:
        reasoning_tokens = [
            "therefore", "thus", "so", "hence", "then", "accordingly", "consequently",
            "alternatively", "hmm", "wait", "perhaps", "let me", "however", "but",
            "another", "first"
        ]

    def _truncate_tokens(text: str, k: int, complete_sentence: bool) -> str:
        tokens = text.split()
        if len(tokens) <= k:
            return text
        truncated = ' '.join(tokens[:k])
        if complete_sentence:
            # Look for the next sentence-ending punctuation after the truncated part
            remainder = text[len(truncated):]
            match = re.search(r'[.!?]', remainder)
            if match:
                end_index = len(truncated) + match.start() + 1
                return text[:end_index]
        return truncated

    def _truncate_sentences(text: str, k: int) -> str:
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) <= k:
            return text
        return ' '.join(sentences[:k])

    def _truncate_reasoning_tokens(text: str, k: int, tokens_list: List[str]) -> str:
        sentences = re.split(r'(?<=[.!?])\s+', text)
        reasoning_count = 0
        result_sentences = []

        for sentence in sentences:
            sentence_token_count = 0
            for token in tokens_list:
                pattern = r'\b' + re.escape(token) + r'\b'
                matches = re.findall(pattern, sentence, re.IGNORECASE)
                sentence_token_count += len(matches)

            result_sentences.append(sentence)
            reasoning_count += sentence_token_count

            if reasoning_count >= k:
                break

        return ' '.join(result_sentences)

    # Apply truncation to each answer
    truncated_answers = []
    for ans in answers:
        if strategy == "tokens":
            truncated = _truncate_tokens(ans, top_k, get_complete_sentence)
        elif strategy == "sentences":
            truncated = _truncate_sentences(ans, top_k)
        elif strategy == "reasoning_tokens":
            truncated = _truncate_reasoning_tokens(ans, top_k, reasoning_tokens)
        else:
            raise ValueError("Invalid strategy. Choose 'tokens', 'sentences', or 'reasoning_tokens'.")
        truncated_answers.append(truncated)

    return truncated_answers


def label_same_answer(answers: List[str])-> np.ndarray:
    """
    Labels pairs of answers as having the same final answer or not.

    Args:
        answers (List[str]): A list of answer strings. Each string is a sequence of tokens.

    Returns:
        np.ndarray: A 2D boolean array where the entry at (i, j) is True if the i-th and j-th answers are the same, and False otherwise.
    """
    n = len(answers)
    labels = np.zeros((n, n), dtype=bool)

    for i, j in combinations(range(n), 2):
        is_same = grade_answer_verl(answers[i], answers[j])
        labels[i, j] = is_same
        labels[j, i] = is_same

    # Each answer is the same as itself
    np.fill_diagonal(labels, True)

    return labels