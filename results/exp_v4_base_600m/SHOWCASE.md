# Holonomy-LM Diverse Real-Case I/O Showcase Report

## 0. Overall Multi-Task Scorecard

| Model Run | Arch | Params | `d_ff` | Mean Ref PPL (12 cases, ↓) | Keyword Accuracy (All) | Long-Ctx (>2K OOD) Hits |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `sft_base_deltanet_hybrid` | `deltanet_hybrid` | 134,571,360 | 2496 | **29.05** | 4/25 (16.0%) | 0/4 |
| `sft_base_holonomy_full` | `holonomy_full` | 135,312,622 | 2432 | **30.56** | 6/25 (24.0%) | 0/4 |
| `sft_base_llama_rope` | `llama_rope` | 135,973,632 | 2496 | **48.91** | 5/25 (20.0%) | 0/4 |

---

## 1. Code Generation & Debugging

### Case `code_palindrome` — Python Function: Palindrome Checker

- **Instruction**: Write a Python function `is_palindrome(text)` that checks whether a string reads the same forwards and backwards, ignoring spaces and capitalization. Include a short example.
- **Expected Keywords**: `['def is_palindrome', 'return']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 41 | **3.15** | 2/2 | — | def is_palindrome(text): ⏎     return text == text[::-1] |
| `holonomy_full` | 41 | **3.76** | 2/2 | 1.72 | def is_palindrome(text): ⏎     '''This function checks if a string reads the same backwards or backwards, ignore spaces and capitalization.''' ⏎     return text == text[::-1] |
| `llama_rope` | 41 | **2.97** | 2/2 | — | def is_palindrome(text): ⏎     return text == text[::-1] |

### Case `code_bugfix` — Python Debugging: Off-by-One Loop

- **Instruction**: Find and fix the bug in the following Python function, and explain why it fails.
- **Input**:
```text
def sum_list(nums):
    total = 0
    for i in range(1, len(nums)):
        total += nums[i]
    return total
```
- **Expected Keywords**: `['0', 'range(len']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 79 | **40.62** | 1/2 | — | def sum_list(nums): ⏎     total = 0 ⏎     for num in nums: ⏎         total += num ⏎     return total |
| `holonomy_full` | 79 | **32.29** | 1/2 | 1.72 | def sum_list(nums): ⏎     total = 0 ⏎     for num in nums: ⏎         total += num ⏎     return total |
| `llama_rope` | 79 | **27.97** | 1/2 | — | def sum_list(nums): ⏎     total = 0 ⏎     for num in nums: ⏎         total += num ⏎     return total |

### Case `code_trace` — Python Variable State Execution Trace

- **Instruction**: Trace the following Python code step by step and give the exact final printed values of x and y.
- **Input**:
```text
x = 5
y = 12
x, y = y, x + y
x = x * 2
print(x, y)
```
- **Expected Keywords**: `['24', '17']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 60 | **28.83** | 0/2 | — | The given code uses a for loop to iterate over the range of 0-10 and prints the result. The print() function takes in an integer array as input and returns the value of y. If the input is not 0, then the print() function will return the value of y. |
| `holonomy_full` | 60 | **23.66** | 0/2 | 1.56 | x = 5 ⏎ y = 12 ⏎ print(x, y) |
| `llama_rope` | 60 | **20.50** | 0/2 | — | x = 5 ⏎ y = 12 ⏎ x = 12 ⏎ x = y * 2 ⏎ print(x, y) |

---

## 2. Multi-Step Math & Logic

### Case `math_bakery` — Multi-Step Arithmetic Word Problem

- **Instruction**: Solve step by step:
A bakery makes 24 croissants per hour. It bakes for 3 hours, sells 50 croissants, and packs the remaining croissants into boxes of 2. How many boxes are filled?
- **Expected Keywords**: `['11']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 52 | **36.29** | 0/1 | — | The total number of croissants is 24/3=<<24/3=8>>8. ⏎ So, there are 8*2=<<8*2=16>>16 croissants in the bakery. ⏎ #### 16 |
| `holonomy_full` | 52 | **33.55** | 0/1 | 1.49 | The bakery makes 24/2 = <<24/2=12>>12 croissants per hour. ⏎ So, it bakes for 12 x 2.5 = <<12*2.5=36>>36 croissants per hour. ⏎ Therefore, it bakes 36 + 36 = <<36+36=72>>72 boxes of croissants. ⏎ #### 72 |
| `llama_rope` | 52 | **38.81** | 0/1 | — | The bakery makes 24 x 3 = <<24*3=72>>72 croissants per hour. ⏎ So, 72 / 1.5 = <<72/1.5=36>>36 croissants are stored in boxes. ⏎ Therefore, 36 - 36 = <<36-36=6>>6 boxes are filled. ⏎ #### 6 |

### Case `logic_order` — Transitive Relational Deduction

- **Instruction**: Alice is taller than Bob. Bob is taller than Carol. David is taller than Alice. Who is the shortest and who is the tallest? Show the full ranking from shortest to tallest.
- **Expected Keywords**: `['Carol', 'David']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 41 | **138.18** | 0/2 | — | Bob is taller than Bob, so he is taller than Bob. He is taller than Bob, so he is taller than Bob. |
| `holonomy_full` | 41 | **118.54** | 0/2 | 1.65 | Bob is taller than Bob, which means he is taller than Bob. This means that he is taller than Bob. |
| `llama_rope` | 41 | **210.28** | 1/2 | — | Bob, a tall, tall, and who is the tallest is a tall, tall, and tall person. He is taller than John. He is taller than John, which means that he is taller than John. David is taller than John, which means that he is taller than John. |

### Case `logic_syllogism` — Deductive Syllogism

- **Instruction**: All servers in Cluster B run Linux. Every Linux machine in the lab uses SSH keys for login. Server-9 is in Cluster B. Does Server-9 use SSH keys? Explain concisely.
- **Expected Keywords**: `['Yes', 'Linux']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 44 | **7.39** | 0/2 | — | The server-9 server-9 server uses a connection to the server, which is the server's main server. The server-9 server-9 server uses a connection from the server to the server, which is the server's primary server. This server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-... |
| `holonomy_full` | 44 | **8.97** | 1/2 | 1.67 | To run a server-9 server on a Linux server, you need to follow these steps: ⏎  ⏎ 1. Open the command line and type "username" to open your server. ⏎ 2. In the command line, enter your username and password for each server in the cluster. ⏎ 3. In the command line, enter your password and password for each server in the cluster. ⏎ 4. In the command line, enter... |
| `llama_rope` | 44 | **8.99** | 0/2 | — | Each server in the lab has a specific role to play, and there are many different ways that you can use it. Some of the most common ways include: ⏎  ⏎ 1. **User-Agent**: This is the primary server that needs to be used by your server. It uses a combination of public and private keys to access the database, which is usually a local machine. ⏎  ⏎ 2. **User-Agen... |

---

## 3. Long-Context (>2K OOD) State Tracking

### Case `long_code_state` — 2.4K-Token Python Module Dynamic Variable Tracking

- **Instruction**: Read the entire Python module carefully. Tracking all swaps and reassignments, what are the final values of PRIMARY_PORT and BACKUP_PORT?
- **Input**:
```text
# Production Telemetry & Routing Service Module
import math
import time
from typing import Dict, List, Optional

PRIMARY_PORT = 8000
BACKUP_PORT = 9000
RETRY_LIMIT = 3

def compute_moving_average_1(values: List[float], window: int = 3) -> List[float]:
    """Compute sliding movin
... [total 8585 chars]
```
- **Expected Keywords**: `['8443', '9443']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 3535 | **91.32** | 0/2 | — | def compute_moving_average_22(values: List[float], window: int = 3): ⏎     """Compute the number of elements in a list""" ⏎     def compute_moving_average_22(self, values, window): ⏎         """Computes the number of elements in a list""" ⏎         return sum(values) / len(values) |
| `holonomy_full` | 3535 | **92.17** | 0/2 | 1.82 | import os ⏎ import re ⏎ import random ⏎  ⏎ def compute_swap_average_22(): ⏎     """Compute the total number of times a given number is equal to the sum of its digits.""" ⏎     for _ in range(10): ⏎         num = random.randint(0, len(n) - 1) ⏎         if num == num: ⏎             return True ⏎         else: ⏎             return False ⏎  ⏎     for i in range( |
| `llama_rope` | 3535 | **1343.54** | 0/2 | — | # |

### Case `long_prose_update` — 2.5K-Token Engineering Log Dynamic Fact Tracking

- **Instruction**: Based on the full chronological log above, who is the CURRENT Lead Engineer of Project Atlas and what is its CURRENT primary deployment region?
- **Input**:
```text
PROJECT ATLAS — CHRONOLOGICAL ENGINEERING LOG
Week 1: Project Atlas launched with Dr. Maya Patel appointed as Lead Engineer. Initial production cluster was provisioned in region us-east with 32 compute nodes.

Week 2: Conducted security audit of internal RPC certificates and rota
... [total 9274 chars]
```
- **Expected Keywords**: `['Kenji Sato', 'eu-central']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 1726 | **84.00** | 0/2 | — | This is a comprehensive review of the current state of the industry in terms of the technology and the latest advancements in hardware and software development. The review will be updated to include new features and updates that will help us understand the latest trends in hardware, software, and software development. It will also provide an update on the la... |
| `holonomy_full` | 1726 | **131.17** | 0/2 | 1.65 | week 47: Conducted security audit of internal RPC certificates and rotated service tokens. Discussions with the community about the importance of implementing measures to reduce memory copies during the critical periods. ⏎  ⏎ week 48: Conducted security audit of internal\"> |
| `llama_rope` | 1726 | **754.83** | 0/2 | — | weekdays in: The first-3: Initialize data collection month and maintenance round-6 months of 6 months from 4 weeks to reduce-contamazing check-on-9. ⏎  ⏎ weekendpoints, and test cases. During testing, and beyond the project. ⏎ weekendurance Tested with external validation. In- No changes in- The first- Initialize and test data collection month: The first- In... |

---

## 4. Instruction Following & Formatting

### Case `inst_bullets` — 3-Bullet Technical Summary

- **Instruction**: Summarize the following paragraph into exactly 3 short bullet points.
- **Input**:
```text
Modern electric grids must balance power supply and demand every second. Solar and wind generation reduce carbon emissions dramatically, yet their output varies with weather. Grid-scale lithium batteries and pumped hydro storage absorb excess daytime energy and release it during evening peaks.
```
- **Expected Keywords**: `['-', 'grid']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 70 | **22.68** | 1/2 | — | 1. The use of solar and wind power reduces the need for electricity to meet the needs of the grid. ⏎ 2. The use of renewable energy sources such as solar, wind, and geothermal power reduce the demand for electricity. ⏎ 3. The use of renewable energy sources such as solar and wind power reduce the need for electricity to meet the needs of the grid. |
| `holonomy_full` | 70 | **21.18** | 2/2 | 1.72 | 1. The modern grid-scale battery is a complex and expensive system that requires significant investment in infrastructure and infrastructure. ⏎ 2. The grid-scale battery must be able to handle the high demand for electricity, with the potential for long-term growth and economic growth. ⏎ 3. The grid-scale battery must meet the needs of the grid and its users... |
| `llama_rope` | 70 | **23.89** | 1/2 | — | 1. The grid is not in a state of constant growth or decline, so the grid must balance power supply and demand for long term use. ⏎ 2. The grid is not in a state of constant growth or decline, so the grid is not in a state of constant growth or decline. ⏎ 3. The grid is not in a state of constant growth or decline, so it is not in a state of constant growth o... |

### Case `inst_json` — Structured JSON Extraction

- **Instruction**: Extract the person's name, role, and city from the text and output ONLY a valid JSON object with keys `name`, `role`, and `city`.
- **Input**:
```text
Elena Rostova works as a Robotics Engineer based in Zurich.
```
- **Expected Keywords**: `['Elena Rostova', 'Robotics Engineer', 'Zurich', '{']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 55 | **8.81** | 0/4 | — | The data stored in the data is:  ⏎ - Elena - (9 years old) ⏎ - 0.5 year old + 1.0 years old ⏎ - 0.5 year old = 0.5 years ⏎ - 0.5 year old = 0.5 years ⏎ - 0.5 year old = 0.5 years ⏎ - 0.5 year old = 0.5 years ⏎ - 0.5 year old = 0.5 years |
| `holonomy_full` | 55 | **8.70** | 0/4 | 1.35 | I'm sorry, but I am an AI language model and do not have the capability to generate human-like text. Can you please provide me with your name and city? |
| `llama_rope` | 55 | **11.18** | 0/4 | — | The person is responsible for designing and developing robots that can perform tasks such as building robots, building robots, or performing tasks such as building robots. |

---

## 5. Technical & Scientific Q&A

### Case `qa_ds` — Algorithms: Hash Table vs Binary Search Tree

- **Instruction**: Compare a hash table and a balanced binary search tree in terms of average lookup time complexity and key ordering.
- **Expected Keywords**: `['O(1)', 'O(log']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 25 | **20.62** | 0/2 | — | A balanced binary search tree is a type of binary search tree that uses a combination of the above-defined algorithms to find the most relevant elements in a list. The goal of a balanced binary search tree is to find the most relevant elements in a list, while the goal is to find the most relevant elements in a list that are not in the same order as the prev... |
| `holonomy_full` | 25 | **26.88** | 0/2 | 1.80 | A balanced binary search tree is a type of binary search algorithm that uses the hash function to find the most frequent words in a list or query, while a balanced binary search tree does not use the same algorithm as a balanced binary search tree. The goal of a balanced binary search tree is to provide a high-quality and accurate result for each word in the... |
| `llama_rope` | 25 | **28.08** | 0/2 | — | A hash table is a type of data structure that stores the value of an item in a list, while a balanced binary search tree is a type of data structure that stores the value of an item in a list. The hash table is used to store the value of an item in a list, while a balanced binary search tree is used to store the value of an item in a list. ⏎  ⏎ A balanced bi... |

### Case `qa_network` — Systems: TCP Three-Way Handshake

- **Instruction**: Explain the three steps of the TCP three-way handshake clearly and concisely.
- **Expected Keywords**: `['SYN', 'ACK']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 21 | **83.67** | 0/2 | — | The TCP 3-way handshake is a common way for two parties to communicate with one another, using a single, unifying communication method. The first step involves using the third party's communication method, which involves using the third party's communication method, which involves using the third party's communication method, and then using the fourth party'... |
| `holonomy_full` | 21 | **108.36** | 0/2 | 1.45 | The TCP 3-way handshake is a common way to communicate with other systems, but it's important to note that this is just one example of how the two protocols work together. ⏎  ⏎ 1. The first step in the TCP/IP process is to establish a connection between the two parties. This means that if you want to send messages or messages to another party, you need to ha... |
| `llama_rope` | 21 | **197.22** | 0/2 | — | The three-way handshake is a common phrase used to describe the three-way handshake, which means that it is easy for people to make decisions or make decisions without being explicitly stated. The three-way handshake is often used in business and personal life, where it is used as a way of making decisions or making decisions without being explicitly stated. |

---

## 6. Unsupervised Contradiction / Paradox Curvature Radar (Holonomy Exclusive)

### `paradox_timeline` — Temporal Contradiction Radar (Natural Language)

| Model | Clean $\kappa$ | Paradox $\kappa$ | Curvature $\Delta\%$ | Think (Clean → Paradox) | Paradox Judgment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | — | — | — | — | The passage contains a logical contradiction because it does not contain a logical contradiction between the two statements. The sentence "Dr. Lin" is an example of a logical fallacy in which the speaker uses the word "not" to describe the  |
| `holonomy_full` | 0.30049 | 0.30539 | **+1.6%** | 2.06 → 2.26 | The passage contains a logical contradiction because it is a logical contradiction. The statement "Dr. Lin'S hotel was not yet ready for the trip" is an error in the language used to describe the passage, and it does not provide any specifi |
| `llama_rope` | — | — | — | — | The passage does not contain a logical fallacy. The passage is a logical fallacy because it uses a logical fallacy to make the statement that the speaker was not actually in Tokyo and that they were not in Tokyo at all. In this case, the sp |

### `paradox_code` — Structural Coherence Radar (Python Code)

| Model | Clean $\kappa$ | Paradox $\kappa$ | Curvature $\Delta\%$ | Think (Clean → Paradox) | Paradox Judgment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | — | — | — | — | if (1 < n and (k < 0) <= k: int) -> int: ⏎     print("The given list is not a valid Python function.") ⏎ else: ⏎     print("The given list is not a valid Python function.") |
| `holonomy_full` | 0.10854 | 0.11075 | **+2.0%** | 1.84 → 1.84 | return result |
| `llama_rope` | — | — | — | — | The code is not valid because it is impossible to compute a function without the input and the output. The function can be written as follows: ⏎  ⏎ ```python ⏎ n = int(input('Enter a number: ')) ⏎  ⏎ def compute_factorial(n): ⏎     result = |

---

## 7. Zero-CoT Test-Time Latent Compute Scaling (K = 1 vs 3 vs 6)

| Model | Case | K=1 Ref PPL (steps) | K=3 Ref PPL (steps) | K=6 Ref PPL (steps) | K=6 Output Preview |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `holonomy_full` | `code_trace` | 23.86 (0.65) | 23.66 (1.56) | **23.42** (2.88) | x = 5 ⏎ y = 12 ⏎ print(x, y) |
| `holonomy_full` | `math_bakery` | 33.02 (0.59) | 33.55 (1.49) | **34.29** (2.80) | The bakery makes 24/2 = <<24/2=12>>12 croissants per hour. ⏎ So, it bakes for 12 x 2.5 = <<12*2.5=36>>36 croissants per hour. ⏎ Thus, the bakery makes 24 + 36 = <<24+36=72>>72 boxes of croissants. ⏎ #### 72 |
| `holonomy_full` | `logic_order` | 116.55 (0.64) | 118.54 (1.65) | **121.36** (3.13) | Bob is taller than Bob because he is taller than Bob. |
