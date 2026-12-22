# Holonomy-LM Diverse Real-Case I/O Showcase Report

## 0. Overall Multi-Task Scorecard

| Model Run | Arch | Params | `d_ff` | Mean Ref PPL (12 cases, ↓) | Keyword Accuracy (All) | Long-Ctx (>2K OOD) Hits |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `sft_base_deltanet_hybrid` | `deltanet_hybrid` | 134,571,360 | 2496 | **29.05** | 4/25 (16.0%) | 0/4 |
| `sft_base_holonomy_full` | `holonomy_full` | 135,298,780 | 2432 | **27.92** | 4/25 (16.0%) | 0/4 |
| `sft_base_llama_rope` | `llama_rope` | 135,973,632 | 2496 | **48.91** | 5/25 (20.0%) | 0/4 |

---

## 1. Code Generation & Debugging

### Case `code_palindrome` — Python Function: Palindrome Checker

- **Instruction**: Write a Python function `is_palindrome(text)` that checks whether a string reads the same forwards and backwards, ignoring spaces and capitalization. Include a short example.
- **Expected Keywords**: `['def is_palindrome', 'return']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 41 | **3.15** | 2/2 | — | def is_palindrome(text): ⏎     return text == text[::-1] |
| `holonomy_full` | 41 | **3.24** | 2/2 | 1.77 | def is_palindrome(text): ⏎     return text == text[::-1] |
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
| `holonomy_full` | 79 | **45.64** | 0/2 | 1.90 | The function to fix the sum of list values is called "sum_list" and it returns the sum of all elements in the list. The function takes two arguments: a list and an integer, and returns the sum of all elements in the list. If there are no elements in the list, then the result is not in the array but in the array. |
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
| `holonomy_full` | 60 | **19.92** | 0/2 | 1.93 | x = 5 ⏎ y = 12 ⏎ z = 12 ⏎  ⏎ # Calculate the total number of values in x and y ⏎ x = 5 ⏎ y = 12 ⏎  ⏎ # Print out the final value of y and y ⏎ for i in range(1, 11): ⏎     print(x, end=' ') |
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
| `holonomy_full` | 52 | **57.30** | 0/1 | 1.86 | The bakery has a total of 24+50 = <<24+50=100>>100 croissants ⏎ Each box contains 1/2 x 100 = <<1/2*100=25>>25 croissants. ⏎ So, there are 100 - 25 = <<100-25=75>>75 boxes filled. ⏎ #### 75 |
| `llama_rope` | 52 | **38.81** | 0/1 | — | The bakery makes 24 x 3 = <<24*3=72>>72 croissants per hour. ⏎ So, 72 / 1.5 = <<72/1.5=36>>36 croissants are stored in boxes. ⏎ Therefore, 36 - 36 = <<36-36=6>>6 boxes are filled. ⏎ #### 6 |

### Case `logic_order` — Transitive Relational Deduction

- **Instruction**: Alice is taller than Bob. Bob is taller than Carol. David is taller than Alice. Who is the shortest and who is the tallest? Show the full ranking from shortest to tallest.
- **Expected Keywords**: `['Carol', 'David']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 41 | **138.18** | 0/2 | — | Bob is taller than Bob, so he is taller than Bob. He is taller than Bob, so he is taller than Bob. |
| `holonomy_full` | 41 | **95.65** | 0/2 | 1.92 | Bob is taller than Bob, with a height of 2 meters. ⏎ The shortest and who is the shortest are the shortest and the who is the tallest. ⏎ The difference between Bob's and Bob's is 1.5 meters. ⏎ #### 5 |
| `llama_rope` | 41 | **210.28** | 1/2 | — | Bob, a tall, tall, and who is the tallest is a tall, tall, and tall person. He is taller than John. He is taller than John, which means that he is taller than John. David is taller than John, which means that he is taller than John. |

### Case `logic_syllogism` — Deductive Syllogism

- **Instruction**: All servers in Cluster B run Linux. Every Linux machine in the lab uses SSH keys for login. Server-9 is in Cluster B. Does Server-9 use SSH keys? Explain concisely.
- **Expected Keywords**: `['Yes', 'Linux']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 44 | **7.39** | 0/2 | — | The server-9 server-9 server uses a connection to the server, which is the server's main server. The server-9 server-9 server uses a connection from the server to the server, which is the server's primary server. This server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-9 server-... |
| `holonomy_full` | 44 | **6.98** | 0/2 | 1.95 | To create a server-based server, you need to have a strong password and a strong password that allows you to access your data from any location on the network. Here are some steps you can follow: ⏎  ⏎ 1. Open the server: Once you have the password, open it and click on "Add Your Password" or "Add Your Password". You will be prompted to enter your password. ⏎... |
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
| `holonomy_full` | 3535 | **43.64** | 0/2 | 1.72 | def compute_moving_average_22(values: List[int], window=False): ⏎     """Compute the average of all three values in a list. ⏎  ⏎     Args: ⏎         values (list, value): The dictionary with keys as keys and their respective values as values. ⏎  ⏎     Returns: ⏎         float: The average of all three values. ⏎  ⏎     """ ⏎     total = 0 ⏎     for value in v... |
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
| `holonomy_full` | 1726 | **76.11** | 0/2 | 1.66 |  |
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
| `holonomy_full` | 70 | **20.25** | 2/2 | 1.92 | 1. The grid-scale battery is a renewable resource that can be used for both electricity and wind power. ⏎ 2. The grid-scale battery is a renewable resource that can be used for both electricity and wind power, but its output varies with weather conditions. ⏎ 3. The grid-scale battery is a renewable resource that can be used for both electricity and wind ener... |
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
| `holonomy_full` | 55 | **10.13** | 0/4 | 1.87 | The person's name is "Elena", which means "the first robot to be trained on a robot." |
| `llama_rope` | 55 | **11.18** | 0/4 | — | The person is responsible for designing and developing robots that can perform tasks such as building robots, building robots, or performing tasks such as building robots. |

---

## 5. Technical & Scientific Q&A

### Case `qa_ds` — Algorithms: Hash Table vs Binary Search Tree

- **Instruction**: Compare a hash table and a balanced binary search tree in terms of average lookup time complexity and key ordering.
- **Expected Keywords**: `['O(1)', 'O(log']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 25 | **20.62** | 0/2 | — | A balanced binary search tree is a type of binary search tree that uses a combination of the above-defined algorithms to find the most relevant elements in a list. The goal of a balanced binary search tree is to find the most relevant elements in a list, while the goal is to find the most relevant elements in a list that are not in the same order as the prev... |
| `holonomy_full` | 25 | **30.71** | 0/2 | 1.97 | A balanced binary search tree can be compared to a binary search tree, where the goal is to find all the values in a list or array that are not in the same order. This allows for easy comparison between different elements in a table, as well as the overall performance of the algorithm. ⏎  ⏎ In terms of average lookup time complexity, a balanced binary search... |
| `llama_rope` | 25 | **28.08** | 0/2 | — | A hash table is a type of data structure that stores the value of an item in a list, while a balanced binary search tree is a type of data structure that stores the value of an item in a list. The hash table is used to store the value of an item in a list, while a balanced binary search tree is used to store the value of an item in a list. ⏎  ⏎ A balanced bi... |

### Case `qa_network` — Systems: TCP Three-Way Handshake

- **Instruction**: Explain the three steps of the TCP three-way handshake clearly and concisely.
- **Expected Keywords**: `['SYN', 'ACK']`

| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | 21 | **83.67** | 0/2 | — | The TCP 3-way handshake is a common way for two parties to communicate with one another, using a single, unifying communication method. The first step involves using the third party's communication method, which involves using the third party's communication method, which involves using the third party's communication method, and then using the fourth party'... |
| `holonomy_full` | 21 | **95.13** | 0/2 | 1.82 | The four main steps of the TCP three-way handshake are: ⏎  ⏎ 1. **Bread and ham**: The two most common ways to use the three-way handshake are by using the command "bread" and the command "bread". This is done by using the command "bread" and the command "bread".  ⏎  ⏎ 2. **Cable**: The four main ways to use the three-way handshake are: ⏎  ⏎ 1. **Bread and h... |
| `llama_rope` | 21 | **197.22** | 0/2 | — | The three-way handshake is a common phrase used to describe the three-way handshake, which means that it is easy for people to make decisions or make decisions without being explicitly stated. The three-way handshake is often used in business and personal life, where it is used as a way of making decisions or making decisions without being explicitly stated. |

---

## 6. Unsupervised Contradiction / Paradox Curvature Radar (Holonomy Exclusive)

### `paradox_timeline` — Temporal Contradiction Radar (Natural Language)

| Model | Clean $\kappa$ | Paradox $\kappa$ | Curvature $\Delta\%$ | Think (Clean → Paradox) | Paradox Judgment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | — | — | — | — | The passage contains a logical contradiction because it does not contain a logical contradiction between the two statements. The sentence "Dr. Lin" is an example of a logical fallacy in which the speaker uses the word "not" to describe the  |
| `holonomy_full` | 0.07421 | 0.07717 | **+4.0%** | 1.85 → 2.02 | The passage contains a logical contradiction because it is an argument that has been made by many people for several years and is based on the idea of a logical connection between two things, "Dr. Lin's flight to Japan" and "Japan's first f |
| `llama_rope` | — | — | — | — | The passage does not contain a logical fallacy. The passage is a logical fallacy because it uses a logical fallacy to make the statement that the speaker was not actually in Tokyo and that they were not in Tokyo at all. In this case, the sp |

### `paradox_code` — Structural Coherence Radar (Python Code)

| Model | Clean $\kappa$ | Paradox $\kappa$ | Curvature $\Delta\%$ | Think (Clean → Paradox) | Paradox Judgment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `deltanet_hybrid` | — | — | — | — | if (1 < n and (k < 0) <= k: int) -> int: ⏎     print("The given list is not a valid Python function.") ⏎ else: ⏎     print("The given list is not a valid Python function.") |
| `holonomy_full` | 0.06449 | 0.05126 | **-20.5%** | 1.78 → 1.68 | The function `compute_factorial(5)` is used to calculate the sum of all the numbers from 0 to n. The function takes in a list of integers and returns the sum of all the numbers from 0 to n. It then calculates the sum of all the numbers from |
| `llama_rope` | — | — | — | — | The code is not valid because it is impossible to compute a function without the input and the output. The function can be written as follows: ⏎  ⏎ ```python ⏎ n = int(input('Enter a number: ')) ⏎  ⏎ def compute_factorial(n): ⏎     result = |

---

## 7. Zero-CoT Test-Time Latent Compute Scaling (K = 1 vs 3 vs 6)

| Model | Case | K=1 Ref PPL (steps) | K=3 Ref PPL (steps) | K=6 Ref PPL (steps) | K=6 Output Preview |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `holonomy_full` | `code_trace` | 19.97 (1.00) | 19.92 (1.93) | **20.08** (2.41) | x = 5 ⏎ y = 12 ⏎ z = 12 ⏎  ⏎ # Calculate the total number of values in x and y ⏎ x = 5 ⏎ y = 12 ⏎  ⏎ # Print out the final value of y ⏎ print(x, y) |
| `holonomy_full` | `math_bakery` | 56.62 (1.00) | 57.30 (1.86) | **57.10** (2.19) | The bakery has a total of 24+50 = <<24+50=100>>100 croissants ⏎ Each box contains 1/2 x 100 = <<1/2*100=25>>25 croissants. ⏎ So, there are 100 - 25 = <<100-25=75>>75 boxes filled. ⏎ #### 75 |
| `holonomy_full` | `logic_order` | 95.71 (1.00) | 95.65 (1.92) | **95.02** (2.32) | Bob is taller than Bob, with a height of 2 meters. ⏎ The shortest and who is the shortest are the shortest and the who is the tallest. ⏎ The difference between Bob's and Bob's is 1.5 meters. ⏎ #### 5 |
